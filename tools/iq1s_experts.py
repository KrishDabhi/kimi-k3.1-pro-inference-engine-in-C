#!/usr/bin/env python3
"""iq1s_experts.py - routed experts at 1.56 bits/weight (IQ1_S) for bin/k3.

    python3 tools/iq1s_experts.py --gguf <first .gguf shard> --hf <HF checkpoint dir> \
                                  --out <model dir>

Reads the routed experts of a llama.cpp GGUF (blk.N.ffn_{gate,up,down}_exps, type IQ1_S,
e.g. an "UD-IQ1_S" Kimi K3 / K3.1 file) and writes them as safetensors the engine streams:

    language_model.model.layers.N.block_sparse_moe.experts.E.w1.weight_iq1s   gate
    language_model.model.layers.N.block_sparse_moe.experts.E.w2.weight_iq1s   down
    language_model.model.layers.N.block_sparse_moe.experts.E.w3.weight_iq1s   up

each U8 [rows][in/256*50], the three matrices of one expert written back to back so the
engine fetches an expert with ONE read (in the GGUF they sit in three different tensors).
Bytes are copied, never re-quantised.

It also copies config.json and the model-level tensors (embed_tokens, lm_head, final norm,
output AttnRes) from the HF checkpoint, so <out> is a complete model dir for

    bin/k3 <out> --trunk <packed, optionally quant_trunk.py'd, trunk> ...

LAYOUT FACTS (llama.cpp src/models/kimi-k31.cpp load_arch_tensors)
    ffn_gate_exps / ffn_up_exps  ne = {latent, moe_inter, n_expert}  -> expert e is the
                                 contiguous [moe_inter rows][latent] slab e
    ffn_down_exps                ne = {moe_inter, latent, n_expert}  -> [latent][moe_inter]
    IQ1_S                        ggml type 19, 256 weights per 50-byte block
"""
import argparse
import glob
import json
import os
import re
import struct
import sys

import numpy as np

GGML_IQ1_S = 19
QK_K, IQ1S_BYTES = 256, 50
PRE = "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s.weight_iq1s"
MODEL_LEVEL = ("language_model.model.embed_tokens.weight", "language_model.lm_head.weight",
               "language_model.model.norm.weight",
               "language_model.model.output_attn_res_norm.weight",
               "language_model.model.output_attn_res_proj.weight")


# ------------------------------------------------------------------------- GGUF reader
def _str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}


def _val(f, t):
    if t == 8:
        return _str(f)
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        return [_val(f, et) for _ in range(n)]
    fmt = _SCALAR[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def gguf_tensors(path):
    """{name: (path, abs_offset, type, ne)} for one GGUF file (format v2/v3)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        (ver,) = struct.unpack("<I", f.read(4))
        if ver < 2:
            raise SystemExit(f"{path}: GGUF v{ver} is not supported")
        nt, nkv = struct.unpack("<QQ", f.read(16))
        kv = {}
        for _ in range(nkv):
            k = _str(f)
            (t,) = struct.unpack("<I", f.read(4))
            kv[k] = _val(f, t)
        infos = []
        for _ in range(nt):
            name = _str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, ne, typ, off))
        align = int(kv.get("general.alignment", 32))
        base = (f.tell() + align - 1) // align * align
    return kv, {n: (path, base + off, typ, ne) for n, ne, typ, off in infos}


def gguf_all(first):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    paths = sorted(glob.glob(m.group(1) + "-*-of-" + m.group(3) + ".gguf")) if m else [first]
    kv, out = {}, {}
    for p in paths:
        k, t = gguf_tensors(p)
        kv.update(k)
        out.update(t)
    return kv, out


# ------------------------------------------------------------------ safetensors writer
def write_safetensors(path, items):
    """items: list of (name, dtype_str, shape, bytes). Written in the given order."""
    hdr, off = {}, 0
    for name, dt, shape, data in items:
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, _, _, data in items:
            f.write(data)


def read_safetensors_tensor(path, name):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
        if name not in hdr:
            return None
        e = hdr[name]
        f.seek(8 + n + e["data_offsets"][0])
        return e["dtype"], e["shape"], f.read(e["data_offsets"][1] - e["data_offsets"][0])


# ------------------------------------------------------------------------ IQ1_S decode
def iq1s_grid():
    """The ggml codebook, parsed from the engine's own copy (src/core/k3_iq1s_grid.h)."""
    h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "core",
                     "k3_iq1s_grid.h")
    vals = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]{16}", open(h).read())]
    assert len(vals) == 2048
    return np.array(vals, dtype=np.uint64).view(np.int8).reshape(2048, 8)


def iq1s_dequant(raw, n):
    """bytes -> float32[n], ggml dequantize_row_iq1_s."""
    g = iq1s_grid()
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, IQ1S_BYTES)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    qs = b[:, 2:34].reshape(-1, 8, 4).astype(np.int32)
    qh = b[:, 34:50].copy().view(np.uint16).astype(np.int32)        # [nb, 8]
    dl = d[:, None] * (2 * ((qh >> 12) & 7) + 1).astype(np.float32)
    delta = np.where(qh & 0x8000, np.float32(-0.125), np.float32(0.125))
    idx = qs | (((qh[:, :, None] >> (3 * np.arange(4))) & 7) << 8)  # [nb, 8, 4]
    w = g[idx].astype(np.float32)                                    # [nb, 8, 4, 8]
    out = dl[:, :, None, None] * (w + delta[:, :, None, None])
    return out.reshape(-1)[:n].astype(np.float32)


# ----------------------------------------------------------------------------- convert
def convert(gguf_first, hf_dir, out):
    kv, tens = gguf_all(gguf_first)
    cfg = json.load(open(os.path.join(hf_dir, "config.json")))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    layers = sorted({int(m.group(1)) for n in tens
                     for m in [re.match(r"blk\.(\d+)\.ffn_gate_exps\.weight$", n)] if m})
    if not layers:
        raise SystemExit("no blk.N.ffn_gate_exps.weight tensors in the GGUF")
    total = 0
    for L in layers:
        mats = {}
        for wid, gname in (("w1", "ffn_gate_exps"), ("w3", "ffn_up_exps"), ("w2", "ffn_down_exps")):
            p, off, typ, ne = tens["blk.%d.%s.weight" % (L, gname)]
            if typ != GGML_IQ1_S:
                raise SystemExit("blk.%d.%s is ggml type %d, not IQ1_S (19); this tool copies "
                                 "IQ1_S bytes and never re-quantises" % (L, gname, typ))
            cols, rows, nexp = ne
            if cols % QK_K:
                raise SystemExit("blk.%d.%s row width %d is not a multiple of 256" % (L, gname, cols))
            rowb = cols // QK_K * IQ1S_BYTES
            mats[wid] = (p, off, rows, cols, nexp, rowb)
        nexp = mats["w1"][4]
        items = []
        with open(mats["w1"][0], "rb") as f1, open(mats["w2"][0], "rb") as f2, \
             open(mats["w3"][0], "rb") as f3:
            fh = {"w1": f1, "w2": f2, "w3": f3}
            for e in range(nexp):
                for wid in ("w1", "w2", "w3"):      # engine order inside an expert run
                    p, off, rows, cols, _, rowb = mats[wid]
                    fh[wid].seek(off + e * rows * rowb)
                    data = fh[wid].read(rows * rowb)
                    items.append((PRE % (L, e, wid), "U8", (rows, rowb), data))
                    total += len(data)
        write_safetensors(os.path.join(out, "experts-layer%03d.safetensors" % L), items)
        print("  layer %d: %d experts, %.2f GB" % (L, nexp, sum(len(i[3]) for i in items) / 1e9),
              flush=True)

    # model-level tensors from the HF checkpoint
    found = []
    for st in sorted(glob.glob(os.path.join(hf_dir, "*.safetensors"))):
        for name in MODEL_LEVEL:
            if name in [f[0] for f in found]:
                continue
            t = read_safetensors_tensor(st, name)
            if t:
                found.append((name, t[0], t[1], t[2]))
    write_safetensors(os.path.join(out, "model-level.safetensors"), found)
    print("wrote %s: %d layers of IQ1_S experts (%.2f GB), %d model-level tensors"
          % (out, len(layers), total / 1e9, len(found)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="first shard of a GGUF with IQ1_S experts")
    ap.add_argument("--hf", required=True, help="HF checkpoint dir: config.json + model-level tensors")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    convert(a.gguf, a.hf, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
