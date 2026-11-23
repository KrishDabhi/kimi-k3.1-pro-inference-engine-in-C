#!/usr/bin/env python3
"""test_16gb_e2e.py - the 16 GB / 2-bit-floor layout, end to end through bin/k3.

    python3 tests/unit/test_16gb_e2e.py <bin/k3> <work_dir>

Everything the 16 GB preset runs, at once, on a tiny Kimi K3.1 (DSA) whose widths are
multiples of 256 (make_tiny_checkpoint.py --q3k-dims):

  routed experts  IQ2_XXS, from a llama.cpp-layout GGUF (ggml type 16) through
                  tools/iq1s_experts.py; random blocks (any 66-byte pattern is valid)
  lm_head         Q8_0 (iq1s_experts.py --lm-head q8_0), streamed in chunks
  trunk           Q3_K (quant_trunk.py --type q3_k), f_b_proj Q8_0, streamed
  mode            --ultra-low-memory (what --preset 16gb selects)
  expert cap      --experts N (run only the N highest-weight of the top-k)

Gates:
  (a) float activations (K3_QACT_F32=1) vs a weights-only PyTorch emulation, < 1e-3:
      GGUF reader, IQ2_XXS slab slicing and tag, loader, cache, kernels, Q8_0 lm_head
      stream, Q3_K trunk, at float precision;
  (b) production int8 activations: same argmax as their emulation;
  (c) --experts 1 (tiny model: top-2) vs an emulation that drops the lower-weight expert
      and keeps the other's weight unchanged, float activations, < 1e-3; and it must
      differ from the uncapped run (the cap is live);
  (d) --experts 2 == topk: bit-identical logits to no cap.
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import iq1s_experts as IX  # noqa: E402
import k3_ref as R  # noqa: E402
import make_tiny_checkpoint as MT  # noqa: E402
import quant_trunk as QT  # noqa: E402
from test_iq1s_e2e import write_gguf  # noqa: E402
from test_q3k_e2e import q3k_dequant  # noqa: E402
from test_quant_e2e import IDS, act_q, dequant  # noqa: E402


def random_iq2xxs(rng, rows, cols):
    nb = rows * cols // 256
    b = rng.integers(0, 256, (nb, 66), dtype=np.uint8)
    d = rng.uniform(0.0005, 0.002, nb).astype(np.float16)
    b[:, :2] = d.view(np.uint8).reshape(nb, 2)
    return b.tobytes()


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
        raise SystemExit("FAILED: %s" % " ".join(cmd))
    return r.stdout


@torch.no_grad()
def reference(experts, act, cap=0):
    _, m = MT.build(1234, True, False, True, q3k_dims=True)
    qset = set()
    for name, p in m.named_parameters():
        w = p.detach().float().numpy()
        eng = MT.engine_name(name)
        if MT.is_expert(name):
            parts = name.split(".")
            L, E, wid = int(parts[1]), int(parts[4]), parts[5]
            p.copy_(torch.from_numpy(experts[(L, E, wid)].reshape(w.shape)))
        elif name == "lm_head.weight" or eng == "language_model.lm_head.weight":
            wb = MT.bf16_roundtrip(w)
            p.copy_(torch.from_numpy(dequant(QT.q8_0(wb.astype(np.float32)), "q8_0", wb.shape)))
            qset.add(name[: -len(".weight")])
        elif MT.is_reqn(eng, name):
            wb = MT.bf16_roundtrip(w).astype(np.float32)
            if QT.is_matmul(eng):
                if wb.shape[1] % 256 == 0:
                    wb = q3k_dequant(QT.q3_k(wb), wb.shape)
                else:
                    wb = dequant(QT.q8_0(wb), "q8_0", wb.shape)
                if not name.endswith("kv_b_proj.weight"):
                    qset.add(name[: -len(".weight")])
            p.copy_(torch.from_numpy(wb))
    if cap:
        for mod in m.modules():
            if isinstance(mod, R.LatentMoE):
                orig = mod.route

                def capped(x, orig=orig):
                    idx, w = orig(x)
                    rank = torch.argsort(torch.argsort(-w, dim=-1, stable=True), dim=-1)
                    return idx, torch.where(rank < cap, w, torch.zeros_like(w))
                mod.route = capped
    if act:
        for name, mod in m.named_modules():
            if name in qset or (".mlp.experts." in name and name.count(".") == 5):
                mod.forward = (lambda f: (lambda x: f(act_q(x))))(mod.forward)
    return m.forward(torch.tensor([IDS]))[0][0, -1].float().numpy()


def main():
    k3, work = sys.argv[1], sys.argv[2]
    py = sys.executable
    ck = os.path.join(work, "ck")
    run([py, os.path.join(TOOLS, "make_tiny_checkpoint.py"), ck, "--k31", "--gentle",
         "--q3k-dims", "--prompt-ids", ",".join(map(str, IDS))])
    cfg = json.load(open(os.path.join(ck, "config.json")))
    lat, inter, ne = cfg["routed_expert_hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"]
    assert lat % 256 == 0 and inter % 256 == 0

    rng = np.random.default_rng(77)
    tensors, experts = [], {}
    for L in range(cfg["first_k_dense_replace"], cfg["num_hidden_layers"]):
        for wid, gname, rows, cols in (("w1", "ffn_gate_exps", inter, lat),
                                       ("w3", "ffn_up_exps", inter, lat),
                                       ("w2", "ffn_down_exps", lat, inter)):
            slabs = [random_iq2xxs(rng, rows, cols) for _ in range(ne)]
            for e, sb in enumerate(slabs):
                experts[(L, e, wid)] = IX.iq2xxs_dequant(sb, rows * cols)
            tensors.append(("blk.%d.%s.weight" % (L, gname), (cols, rows, ne), 16, b"".join(slabs)))
    gg = os.path.join(work, "experts-00001-of-00001.gguf")
    write_gguf(gg, tensors)
    model = os.path.join(work, "model_16gb")
    run([py, os.path.join(TOOLS, "iq1s_experts.py"), "--gguf", gg, "--hf", ck, "--out", model,
         "--lm-head", "q8_0"])
    run([py, os.path.join(TOOLS, "pack_trunk.py"), ck, os.path.join(work, "bf16"), "13"])
    tdir = os.path.join(work, "q3_k")
    run([py, os.path.join(TOOLS, "quant_trunk.py"), os.path.join(work, "bf16"), tdir,
         "--type", "q3_k"])

    base = [k3, model, "--trunk", tdir, "--ultra-low-memory", "--trunk-gb", "0.2",
            "--cache-gb", "0.05", "--ids", ",".join(map(str, IDS)), "--gen", "1"]

    def logits(tag, extra=(), env=None):
        lf = os.path.join(work, tag + ".logits")
        run(base + list(extra) + ["--dump-logits", lf], env=env)
        return np.fromfile(lf, "<f4")

    ok = True
    cf, rf = logits("f32", env={"K3_QACT_F32": "1"}), reference(experts, False)
    d = float(np.abs(cf - rf).max())
    g = d < 1e-3 and cf.argmax() == rf.argmax()
    ok &= g
    print("  IQ2_XXS experts + Q3_K trunk + Q8_0 lm_head, float activations: "
          "max |C - emulation| %.2e  %s" % (d, "PASS" if g else "FAIL"))
    ci, ri = logits("i8"), reference(experts, True)
    g = ci.argmax() == ri.argmax()
    ok &= g
    print("  same, int8 activations: max |C - emulation| %.2e, argmax C %d ref %d  %s"
          % (float(np.abs(ci - ri).max()), ci.argmax(), ri.argmax(), "PASS" if g else "FAIL"))
    c1 = logits("cap1", ["--experts", "1"], env={"K3_QACT_F32": "1"})
    r1 = reference(experts, False, cap=1)
    d1 = float(np.abs(c1 - r1).max())
    live = float(np.abs(c1 - cf).max()) > 1e-3
    g = d1 < 1e-3 and live
    ok &= g
    print("  --experts 1 (of top-%d), float activations: max |C - capped emulation| %.2e, "
          "differs from uncapped %s  %s" % (cfg["num_experts_per_token"], d1, live,
                                            "PASS" if g else "FAIL"))
    c2 = logits("cap2", ["--experts", str(cfg["num_experts_per_token"])])
    g = np.array_equal(c2, ci)
    ok &= g
    print("  --experts %d (== top-k): bit-identical to no cap  %s"
          % (cfg["num_experts_per_token"], "PASS" if g else "FAIL"))
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
