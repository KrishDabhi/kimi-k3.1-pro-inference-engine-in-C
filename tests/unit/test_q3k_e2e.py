#!/usr/bin/env python3
"""test_q3k_e2e.py - the Q3_K trunk (3.4375 bits/weight), end to end through bin/k3.

    python3 tests/unit/test_q3k_e2e.py <bin/k3> <work_dir>

Same method as test_quant_e2e.py, on a tiny Kimi K3.1 whose trunk matmul input widths
are multiples of 256 (make_tiny_checkpoint.py --q3k-dims), so quant_trunk.py --type q3_k
writes Q3_K for every matmul weight except the KDA f_b_proj (64 wide), which it writes as
Q8_0. That exercises both halves of the width rule (quant_trunk.py / k3_wdt_eff):

  (a) float activations (K3_QACT_F32=1) vs a weights-only PyTorch emulation, < 1e-3:
      block layout, 6-bit scales, hmask bit order, the per-layer tag, the Q8_0 fallback
      and the kv_b row decoder, at float precision;
  (b) the production int8-activation kernels: same argmax as their emulation.

The emulation dequantises with a numpy port of ggml dequantize_row_q3_K written from the
format description (independent of the engine's C), and quantises each matmul input to
int8 per 32 exactly as the kernels do (kv_b excepted: the absorbed MLA reads it by rows).
"""
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import make_tiny_checkpoint as MT  # noqa: E402
import quant_trunk as QT  # noqa: E402
from test_quant_e2e import IDS, act_q, dequant  # noqa: E402


def q3k_dequant(blob, shape):
    """bytes of a [rows, cols] Q3_K matrix -> float32 [rows, cols], ggml dequantize_row_q3_K."""
    r, c = shape
    b = blob.reshape(-1, 110)
    hm, qs, sc8 = b[:, :32], b[:, 32:96], b[:, 96:108].astype(np.int32)
    d = b[:, 108:110].copy().view(np.float16).astype(np.float32)[:, 0]
    sc = np.empty((b.shape[0], 16), dtype=np.int32)
    for j in range(16):
        lo = (sc8[:, j] & 0xF) if j < 8 else (sc8[:, j - 8] >> 4)
        hi = (sc8[:, 8 + j % 4] >> (2 * (j // 4))) & 3
        sc[:, j] = (lo | (hi << 4)) - 32
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for cc in range(8):
        h, j = cc // 4, cc % 4
        low = (qs[:, 32 * h:32 * h + 32].astype(np.int32) >> (2 * j)) & 3
        hb = (hm.astype(np.int32) >> (4 * h + j)) & 1
        w = (low - np.where(hb == 1, 0, 4)).astype(np.float32)
        for half in range(2):
            dl = (d * sc[:, 8 * h + 2 * j + half].astype(np.float32)).astype(np.float32)
            out[:, 32 * cc + 16 * half:32 * cc + 16 * half + 16] = dl[:, None] * w[:, 16 * half:16 * half + 16]
    return out.reshape(r, c)


@torch.no_grad()
def reference(kind, act=True):
    _, m = MT.build(1234, True, False, True, q3k_dims=True)
    quantised = set()
    for name, p in m.named_parameters():
        w = p.detach().float().numpy()
        eng = MT.engine_name(name)
        if MT.is_expert(name):
            pk, sc = MT.mxfp4_quant(w)
            p.copy_(torch.from_numpy(MT.mxfp4_dequant(pk, sc)))
        elif MT.is_reqn(eng, name):
            wb = MT.bf16_roundtrip(w)
            if kind and QT.is_matmul(eng):
                f = wb.astype(np.float32)
                if wb.shape[1] % 256 == 0:
                    wb = q3k_dequant(QT.q3_k(f), wb.shape)
                else:                                    # the Q8_0 fallback
                    wb = dequant(QT.q8_0(f), "q8_0", wb.shape)
                if not name.endswith("kv_b_proj.weight"):
                    quantised.add(name[: -len(".weight")])
            p.copy_(torch.from_numpy(wb))
    if kind and act:
        for name, mod in m.named_modules():
            if name in quantised:
                mod.forward = (lambda f: (lambda x: f(act_q(x))))(mod.forward)
    return m.forward(torch.tensor([IDS]))[0][0, -1].float().numpy()


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env=dict(os.environ, **(env or {})))
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise SystemExit("FAILED: %s" % " ".join(cmd))
    return r.stdout


def main():
    k3, work = sys.argv[1], sys.argv[2]
    ck = os.path.join(work, "ck")
    py = sys.executable
    run([py, os.path.join(TOOLS, "make_tiny_checkpoint.py"), ck, "--k31", "--q3k-dims", "--gentle",
         "--prompt-ids", ",".join(map(str, IDS))])
    run([py, os.path.join(TOOLS, "pack_trunk.py"), ck, os.path.join(work, "bf16"), "13"])
    tdir = os.path.join(work, "q3_k")
    out = run([py, os.path.join(TOOLS, "quant_trunk.py"), os.path.join(work, "bf16"), tdir,
               "--type", "q3_k"])
    import json
    man = json.load(open(os.path.join(tdir, "trunk.json")))
    tags = {}
    for lay in man["layers"]:
        for n, t in lay["tensors"].items():
            if t["dtype"] in ("Q3_K", "Q8_0"):
                tags.setdefault(t["dtype"], set()).add(n.split(".")[-2])
    n3 = len(tags.get("Q3_K", ())); n8 = sorted(tags.get("Q8_0", ()))
    good = n3 > 0 and n8 == ["f_b_proj"]
    print("  quant_trunk q3_k: %d matrix kinds Q3_K, Q8_0 fallback only for %s  %s"
          % (n3, n8, "PASS" if good else "FAIL"))
    ok = good
    args = ["--trunk", tdir, "--trunk-gb", "0.2", "--cache-gb", "0.01",
            "--ids", ",".join(map(str, IDS)), "--gen", "1"]
    lpf = tdir + ".f32act.logits"
    run([k3, ck] + args + ["--dump-logits", lpf], env={"K3_QACT_F32": "1"})
    cf = np.fromfile(lpf, "<f4")
    rw = reference("q3_k", act=False)
    dw = float(np.abs(cf - rw).max())
    good = dw < 1e-3 and int(cf.argmax()) == int(rw.argmax())
    ok &= good
    print("  q3_k trunk, float activations: max |C - weights-only emulation| = %.2e  %s"
          % (dw, "PASS" if good else "FAIL"))
    lp = tdir + ".logits"
    run([k3, ck] + args + ["--dump-logits", lp])
    c = np.fromfile(lp, "<f4")
    ra = reference("q3_k")
    da = float(np.abs(c - ra).max())
    good = int(c.argmax()) == int(ra.argmax())
    ok &= good
    print("  q3_k trunk, int8 activations : max |C - emulation| = %.2e, argmax C %d ref %d  %s"
          % (da, c.argmax(), ra.argmax(), "PASS" if good else "FAIL"))
    rb = reference(None)
    print("  info: q3_k vs unquantised: max |dlogit| %.3e, corr %.6f"
          % (np.abs(c - rb).max(), np.corrcoef(c, rb)[0, 1]))
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
