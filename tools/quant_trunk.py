#!/usr/bin/env python3
"""quant_trunk.py - block-quantise a packed bf16 trunk to Q8_0, Q4_0 or Q3_K for 16 GB machines.

    python3 tools/quant_trunk.py <bf16_trunk_dir> <out_dir> --type q8_0|q4_0|q3_k

WHY
    On a 16 GB machine almost the whole trunk is streamed from SSD on every token, so
    its bytes per weight ARE the decode speed. K3.1 Pro's trunk (all non-routed-expert
    weights) is 111 GB as bf16 per token read; Q8_0 is 59 GB, Q4_0 is 31 GB, Q3_K is 23 GB.

WHAT IS QUANTISED
    Only the matrices the engine reads through k3_mmw (k3_bind.c reqn): attention
    projections, the DSA indexer wq_b, KDA projections, the dense MLP, the latent MoE
    down/up projections and the shared experts. Kept at their source precision: the
    router gate and its bias (expert selection is a discrete decision), norms, AttnRes
    projections, conv kernels, A_log, dt_bias, the indexer wk / weights_proj / k_norm.

FORMAT
    ggml's block layouts, bit-for-bit what ggml's reference quantisers emit
    (ggml/src/ggml-quants.c quantize_row_q8_0_ref / quantize_row_q4_0_ref):
      Q8_0  per 32: fp16 d = amax/127, int8 q = roundf(x/d)                 34 B
      Q4_0  per 32: fp16 d = max/-8 (max = signed value of largest |x|),
            nibble = min(15, (int8)(x/d + 8.5)); qs[j] = n[j] | n[j+16] << 4  18 B
      Q3_K  per 256: hmask[32] qs[64] scales[12] fp16 d                      110 B
            (3.4375 bits/weight) quantize_row_q3_K_ref, run as C: tools/k3q3k.c is
            built into tools/libk3q3k.so on first use and called through ctypes.
            Q3_K needs 256-wide rows. With --type q3_k a matmul weight whose row width
            is not a multiple of 256 is written as Q8_0 instead (K3.1: only the KDA
            f_b_proj, 128 wide). The engine applies the same width rule (k3_wdt_eff).
    The manifest keeps the run layout of pack_trunk.py, so k3_trunk.c reads it
    unchanged; k3_bind.c tags each layer K3_WQ8_0 / K3_WQ4_0 from the dtype string.

    Every quantised matrix must have a row width divisible by 32 (true of every K3 / K3.1
    trunk matrix). A layer whose matmul weights cannot all be quantised is an error:
    the engine tags weights per layer and refuses a mixed layer.
"""
import argparse
import json
import os
import sys

import numpy as np

ALIGN = 4096
ROWS_PER_CHUNK = 2048

# k3_bind.c reqn() leaves, i.e. the matrices read through k3_mmw.
MATMUL_LEAVES = (
    "self_attn.q_a_proj.weight", "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight", "self_attn.g_proj.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.f_a_proj.weight", "self_attn.f_b_proj.weight", "self_attn.b_proj.weight",
    "self_attn.indexer.wq_b.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    "block_sparse_moe.routed_expert_down_proj.weight",
    "block_sparse_moe.routed_expert_up_proj.weight",
    "block_sparse_moe.shared_experts.gate_proj.weight",
    "block_sparse_moe.shared_experts.up_proj.weight",
    "block_sparse_moe.shared_experts.down_proj.weight",
)


def is_matmul(name):
    return any(name.endswith("." + leaf) for leaf in MATMUL_LEAVES)


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def q8_0(x):
    """[rows, cols] f32 -> [rows * cols/32 * 34] uint8, ggml quantize_row_q8_0_ref."""
    r, c = x.shape
    b = x.reshape(r, c // 32, 32)
    amax = np.abs(b).max(axis=2)
    d = (amax / np.float32(127)).astype(np.float32)
    idv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
    v = b * idv[..., None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)   # roundf
    out = np.empty((r, c // 32, 34), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(r, c // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.reshape(-1)


def q4_0(x):
    """[rows, cols] f32 -> [rows * cols/32 * 18] uint8, ggml quantize_row_q4_0_ref."""
    r, c = x.shape
    b = x.reshape(r, c // 32, 32)
    arg = np.abs(b).argmax(axis=2)                      # first index of the largest |x|
    mx = np.take_along_axis(b, arg[..., None], axis=2)[..., 0]
    d = (mx / np.float32(-8)).astype(np.float32)
    idv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
    v = b * idv[..., None] + np.float32(8.5)
    n = np.minimum(15, np.trunc(v).astype(np.int32)).astype(np.uint8)
    out = np.empty((r, c // 32, 18), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(r, c // 32, 2)
    out[..., 2:] = n[..., :16] | (n[..., 16:] << 4)
    return out.reshape(-1)


_Q3K = None


def _q3k_lib():
    """Load (building on first use) the ggml reference Q3_K quantiser."""
    global _Q3K
    if _Q3K is not None:
        return _Q3K
    import ctypes
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    so, c = os.path.join(here, "libk3q3k.so"), os.path.join(here, "k3q3k.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
        cc = os.environ.get("CC", "cc")
        subprocess.check_call([cc, "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                               "-o", so, c, "-lm"])
    lib = ctypes.CDLL(so)
    lib.k3_quantize_q3k.restype = ctypes.c_int64
    lib.k3_quantize_q3k.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                    ctypes.c_int64]
    _Q3K = lib
    return lib


def q3_k(x):
    """[rows, cols] f32 -> [rows * cols/256 * 110] uint8, ggml quantize_row_q3_K_ref."""
    r, c = x.shape
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty(r * (c // 256) * 110, dtype=np.uint8)
    n = _q3k_lib().k3_quantize_q3k(x.ctypes.data, out.ctypes.data, r, c)
    if n != out.size:
        raise SystemExit("k3_quantize_q3k failed (row width %d)" % c)
    return out


BLOCK = {"Q8_0": (32, 34), "Q4_0": (32, 18), "Q3_K": (256, 110)}
ENC = {"Q8_0": q8_0, "Q4_0": q4_0, "Q3_K": q3_k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--type", required=True, choices=("q8_0", "q4_0", "q3_k"))
    a = ap.parse_args()
    if os.path.realpath(a.src) == os.path.realpath(a.out):
        print("output must not alias the source directory", file=sys.stderr)
        return 2
    tag = a.type.upper()
    os.makedirs(a.out, exist_ok=True)
    man = json.load(open(os.path.join(a.src, "trunk.json")))
    binp = open(os.path.join(a.src, "trunk.bin"), "rb")
    outp = open(os.path.join(a.out, "trunk.bin"), "wb")

    newman = {k: v for k, v in man.items() if k != "layers"}
    newman["layers"] = []
    nq = nbytes_in = nbytes_out = 0
    for li, lay in enumerate(man["layers"]):
        binp.seek(lay["file_off"])
        run = binp.read(lay["nbytes"])
        items = sorted(lay["tensors"].items(), key=lambda kv: kv[1]["off"])
        pad = (-outp.tell()) % ALIGN
        if pad:
            outp.write(b"\0" * pad)
        file_off = outp.tell()
        new_tensors, pos = {}, 0
        for name, t in items:
            o, nb, dt, shape = t["off"], t["nbytes"], t["dtype"], t.get("shape", [])
            raw = run[o:o + nb]
            if is_matmul(name):
                if dt != "BF16" or len(shape) != 2:
                    raise SystemExit(f"{name}: matmul weight is {dt} {shape}, expected 2-D BF16")
                if shape[1] % 32:
                    raise SystemExit(f"{name}: row width {shape[1]} is not a multiple of 32; "
                                     "the layer cannot be block-quantised")
                # Q3_K needs 256-wide rows; narrower ones go Q8_0 (same rule as k3_wdt_eff)
                ttag = "Q8_0" if (tag == "Q3_K" and shape[1] % 256) else tag
                f = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(shape)
                for r0 in range(0, shape[0], ROWS_PER_CHUNK):
                    outp.write(ENC[ttag](f[r0:r0 + ROWS_PER_CHUNK]).tobytes())
                bw, bb = BLOCK[ttag]
                enb = shape[0] * (shape[1] // bw) * bb
                new_tensors[name] = {"off": pos, "nbytes": enb, "dtype": ttag, "shape": shape}
                pos += enb
                nq += 1
                nbytes_in += nb
                nbytes_out += enb
            else:
                outp.write(raw)
                new_tensors[name] = {"off": pos, "nbytes": nb, "dtype": dt, "shape": shape}
                pos += nb
        pad = (-outp.tell()) % ALIGN
        if pad:
            outp.write(b"\0" * pad)
        nl = {k: v for k, v in lay.items() if k not in ("file_off", "nbytes", "tensors")}
        nl.update({"file_off": file_off, "nbytes": (pos + ALIGN - 1) & ~(ALIGN - 1),
                   "tensors": new_tensors})
        newman["layers"].append(nl)
        if (li + 1) % 10 == 0 or li + 1 == len(man["layers"]):
            print("  %s %d/%d layers, %.2f GB out" % (tag, li + 1, len(man["layers"]),
                                                     outp.tell() / 1e9), flush=True)
    binp.close()
    outp.close()
    json.dump(newman, open(os.path.join(a.out, "trunk.json"), "w"))
    print("wrote %s: %d matrices %s, %.3f GB -> %.3f GB (%.3f bytes/weight)"
          % (a.out, nq, tag, nbytes_in / 1e9, nbytes_out / 1e9,
             2.0 * nbytes_out / max(nbytes_in, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
