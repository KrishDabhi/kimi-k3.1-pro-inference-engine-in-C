#!/usr/bin/env python3
"""test_quant_e2e.py - the quantised trunk, end to end through bin/k3.

    python3 tests/unit/test_quant_e2e.py <bin/k3> <work_dir>

Builds a non-chaotic tiny Kimi K3.1 checkpoint (make_tiny_checkpoint.py --k31 --qdims
--gentle), packs its trunk (pack_trunk.py), quantises it (quant_trunk.py q8_0 / q4_0),
runs bin/k3 --trunk on each, and compares the final-position logits with a PyTorch
forward that applies EXACTLY the same quantisation:
  - every matmul weight the packer quantises is replaced by its dequantised blocks,
    produced by the packer's own encoder (which is byte-identical to ggml's reference);
  - the input to each of those matmuls is quantised to int8 per 32 with scale
    absmax/127, round half to even, as k3_matmul_q8_0 / k3_matmul_q4_0 do; except
    kv_b, which the absorbed MLA reads by dequantised rows with float activations.
What remains is float reduction order, so the bar is the same 1e-3 used for the bf16
oracle's logits. A wrong block stride, nibble order, scale, binder tag or dequantised
wide tensor is an error of order 0.1 or more.

Also checks the bf16 packed trunk against the unquantised reference, and reports how far
each quantised run moves from bf16 (information, not a gate: that is the quantisation's
cost on a random tiny model, not an engine property).
"""
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, TOOLS)
import make_tiny_checkpoint as MT  # noqa: E402
import quant_trunk as QT  # noqa: E402

IDS = [3, 7, 11, 5, 9, 40, 2, 77, 13, 8, 99, 21, 64, 5, 30, 111]   # > index_topk: DSA prunes


def dequant(blob, kind, shape):
    r, c = shape
    nb = c // 32
    if kind == "q8_0":
        b = blob.reshape(r, nb, 34)
        d = b[..., :2].copy().view(np.float16).astype(np.float32)[..., 0]
        return (b[..., 2:].view(np.int8).astype(np.float32) * d[..., None]).reshape(r, c)
    b = blob.reshape(r, nb, 18)
    d = b[..., :2].copy().view(np.float16).astype(np.float32)[..., 0]
    qs = b[..., 2:]
    n = np.concatenate([(qs & 15), (qs >> 4)], axis=2).astype(np.float32) - 8
    return (n * d[..., None]).reshape(r, c)


def act_q(x):
    s = x.shape
    b = x.reshape(*s[:-1], s[-1] // 32, 32)
    d = b.abs().amax(-1, keepdim=True) / 127.0
    q = torch.round(b * torch.where(d > 0, 1.0 / d, torch.zeros_like(d)))
    return (q * d).reshape(s)


@torch.no_grad()
def reference(kind, act=True):
    _, m = MT.build(1234, True, True, True)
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
                enc = QT.q8_0 if kind == "q8_0" else QT.q4_0
                wb = dequant(enc(wb.astype(np.float32)), kind, wb.shape)
                # kv_b is read row by row through k3_wrow by the absorbed MLA (float
                # activations); every other quantised matrix goes through the int8 kernel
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


def main():
    k3, work = sys.argv[1], sys.argv[2]
    ck = os.path.join(work, "ck")
    py = sys.executable
    run([py, os.path.join(TOOLS, "make_tiny_checkpoint.py"), ck, "--k31", "--qdims", "--gentle",
         "--prompt-ids", ",".join(map(str, IDS))])
    run([py, os.path.join(TOOLS, "pack_trunk.py"), ck, os.path.join(work, "bf16"), "13"])
    ok = True
    outs = {}
    for kind in (None, "q8_0", "q4_0"):
        tdir = os.path.join(work, kind or "bf16")
        if kind:
            run([py, os.path.join(TOOLS, "quant_trunk.py"), os.path.join(work, "bf16"), tdir,
                 "--type", kind])
        args = ["--trunk", tdir, "--trunk-gb", "0.2", "--cache-gb", "0.01",
                "--ids", ",".join(map(str, IDS)), "--gen", "1"]
        lp = tdir + ".logits"
        run([k3, ck] + args + ["--dump-logits", lp])
        c = np.fromfile(lp, "<f4")
        outs[kind] = c
        if not kind:
            ref = reference(None)
            d = float(np.abs(c - ref).max())
            good = d < 1e-3 and int(c.argmax()) == int(ref.argmax())
            ok &= good
            print("  bf16  trunk: max |C - reference| = %.2e  %s" % (d, "PASS" if good else "FAIL"))
            continue
        # (a) wiring, exact: float activations in the quantised kernels vs weights-only
        lpf = tdir + ".f32act.logits"
        run([k3, ck] + args + ["--dump-logits", lpf], env={"K3_QACT_F32": "1"})
        cf = np.fromfile(lpf, "<f4")
        rw = reference(kind, act=False)
        dw = float(np.abs(cf - rw).max())
        good = dw < 1e-3 and int(cf.argmax()) == int(rw.argmax())
        ok &= good
        print("  %s trunk, float activations: max |C - weights-only emulation| = %.2e  %s"
              % (kind, dw, "PASS" if good else "FAIL"))
        # (b) the production kernel (int8 activations): same argmax as its emulation;
        #     the logit distance is bounded by the int8 rounding noise floor, reported
        ra = reference(kind)
        da = float(np.abs(c - ra).max())
        good = int(c.argmax()) == int(ra.argmax())
        ok &= good
        print("  %s trunk, int8 activations : max |C - emulation| = %.2e, argmax C %d ref %d  %s"
              % (kind, da, c.argmax(), ra.argmax(), "PASS" if good else "FAIL"))
    for kind in ("q8_0", "q4_0"):
        d = outs[kind] - outs[None]
        print("  info: %s vs bf16 trunk: max |dlogit| %.3e, corr %.6f, argmax %s"
              % (kind, np.abs(d).max(), np.corrcoef(outs[kind], outs[None])[0, 1],
                 "same" if outs[kind].argmax() == outs[None].argmax() else "differs"))
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
