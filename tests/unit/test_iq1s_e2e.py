#!/usr/bin/env python3
"""test_iq1s_e2e.py - 1.56-bit experts + Q8_0 trunk, end to end through bin/k3.

    python3 tests/unit/test_iq1s_e2e.py <bin/k3> <work_dir>

This is the 16 GB layout: IQ1_S routed experts (from a llama.cpp-style GGUF, converted by
tools/iq1s_experts.py) and a Q8_0 packed trunk (tools/quant_trunk.py), on a tiny Kimi
K3.1 (DSA) model whose expert widths are multiples of 256.

The expert weights ARE the IQ1_S bytes: random blocks (any 50-byte pattern is a valid
IQ1_S block) with a controlled fp16 scale, written into a GGUF exactly as llama.cpp lays
out ffn_{gate,up,down}_exps. The PyTorch reference uses their dequantised values
(iq1s_experts.iq1s_dequant, bit-identical to ggml dequantize_row_iq1_s).

Gates:
  (a) float activations (K3_QACT_F32=1) vs weights-only emulation, < 1e-3: proves the
      GGUF reader, the slab slicing, the w1/w2/w3 mapping, the expert format tag, the
      loader, the cache and the kernels, at float precision;
  (b) the production int8-activation path: same argmax as its emulation.
"""
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import iq1s_experts as IX  # noqa: E402
import make_tiny_checkpoint as MT  # noqa: E402
import quant_trunk as QT  # noqa: E402
from test_quant_e2e import IDS, act_q, dequant  # noqa: E402


def write_gguf(path, tensors):
    """Minimal GGUF v3: no metadata, tensors = [(name, ne tuple, ggml_type, bytes)]."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)
    infos, off, blobs = b"", 0, []
    for name, ne, typ, data in tensors:
        infos += s(name) + struct.pack("<I", len(ne)) + struct.pack("<%dQ" % len(ne), *ne)
        infos += struct.pack("<IQ", typ, off)
        pad = (-len(data)) % 32
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    hdr = head + infos
    hdr += b"\0" * ((-len(hdr)) % 32)
    with open(path, "wb") as f:
        f.write(hdr)
        for b in blobs:
            f.write(b)


def random_iq1s(rng, rows, cols):
    nb = rows * cols // 256
    b = rng.integers(0, 256, (nb, 50), dtype=np.uint8)
    d = rng.uniform(0.004, 0.02, nb).astype(np.float16)
    b[:, :2] = d.view(np.uint8).reshape(nb, 2)
    return b.tobytes()


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
        raise SystemExit("FAILED: %s" % " ".join(cmd))


@torch.no_grad()
def reference(experts, trunk_kind, act):
    cfg, m = MT.build(1234, True, True, True, True)
    qset = set()
    for name, p in m.named_parameters():
        w = p.detach().float().numpy()
        eng = MT.engine_name(name)
        if MT.is_expert(name):                 # layers.L.mlp.experts.E.wK.weight
            parts = name.split(".")
            L, E, wid = int(parts[1]), int(parts[4]), parts[5]
            p.copy_(torch.from_numpy(experts[(L, E, wid)].reshape(w.shape)))
        elif MT.is_reqn(eng, name):
            wb = MT.bf16_roundtrip(w)
            if trunk_kind and QT.is_matmul(eng):
                wb = dequant(QT.q8_0(wb.astype(np.float32)), trunk_kind, wb.shape)
                if not name.endswith("kv_b_proj.weight"):
                    qset.add(name[: -len(".weight")])
            p.copy_(torch.from_numpy(wb))
    if act:
        for name, mod in m.named_modules():
            if name in qset or (".mlp.experts." in name and name.count(".") == 5):
                mod.forward = (lambda f: (lambda x: f(act_q(x))))(mod.forward)
    return m.forward(torch.tensor([IDS]))[0][0, -1].float().numpy()


def main():
    k3, work = sys.argv[1], sys.argv[2]
    py = sys.executable
    ck = os.path.join(work, "ck")
    run([py, os.path.join(TOOLS, "make_tiny_checkpoint.py"), ck, "--k31", "--gentle", "--qdims",
         "--iq1s-dims", "--prompt-ids", ",".join(map(str, IDS))])
    cfg = json.load(open(os.path.join(ck, "config.json")))
    lat, inter, ne = cfg["routed_expert_hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"]

    # --- IQ1_S experts in llama.cpp's GGUF layout ---
    rng = np.random.default_rng(99)
    tensors, experts = [], {}
    for L in range(cfg["first_k_dense_replace"], cfg["num_hidden_layers"]):
        for wid, gname, rows, cols in (("w1", "ffn_gate_exps", inter, lat),
                                       ("w3", "ffn_up_exps", inter, lat),
                                       ("w2", "ffn_down_exps", lat, inter)):
            slabs = [random_iq1s(rng, rows, cols) for _ in range(ne)]
            for e, sb in enumerate(slabs):
                experts[(L, e, wid)] = IX.iq1s_dequant(sb, rows * cols)
            tensors.append(("blk.%d.%s.weight" % (L, gname), (cols, rows, ne), 19, b"".join(slabs)))
    gg = os.path.join(work, "experts-00001-of-00001.gguf")
    write_gguf(gg, tensors)
    model = os.path.join(work, "model_iq1s")
    run([py, os.path.join(TOOLS, "iq1s_experts.py"), "--gguf", gg, "--hf", ck, "--out", model])

    # --- trunk: bf16 packed, and Q8_0 ---
    run([py, os.path.join(TOOLS, "pack_trunk.py"), ck, os.path.join(work, "bf16"), "13"])
    run([py, os.path.join(TOOLS, "quant_trunk.py"), os.path.join(work, "bf16"),
         os.path.join(work, "q8_0"), "--type", "q8_0"])

    ok = True
    for tk in (None, "q8_0"):
        tdir = os.path.join(work, tk or "bf16")
        args = [k3, model, "--trunk", tdir, "--trunk-gb", "0.2", "--cache-gb", "0.05",
                "--ids", ",".join(map(str, IDS)), "--gen", "1"]
        lf = os.path.join(work, "%s.f32.logits" % (tk or "bf16"))
        run(args + ["--dump-logits", lf], env={"K3_QACT_F32": "1"})
        cf, rf = np.fromfile(lf, "<f4"), reference(experts, tk, False)
        d = float(np.abs(cf - rf).max())
        g = d < 1e-3 and cf.argmax() == rf.argmax()
        ok &= g
        print("  IQ1_S experts + %-4s trunk, float activations: max |C - emulation| %.2e  %s"
              % (tk or "bf16", d, "PASS" if g else "FAIL"))
        li = os.path.join(work, "%s.i8.logits" % (tk or "bf16"))
        run(args + ["--dump-logits", li])
        ci, ri = np.fromfile(li, "<f4"), reference(experts, tk, True)
        g = ci.argmax() == ri.argmax()
        ok &= g
        print("  IQ1_S experts + %-4s trunk, int8 activations : max |C - emulation| %.2e, "
              "argmax C %d ref %d  %s" % (tk or "bf16", float(np.abs(ci - ri).max()),
                                          ci.argmax(), ri.argmax(), "PASS" if g else "FAIL"))
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
