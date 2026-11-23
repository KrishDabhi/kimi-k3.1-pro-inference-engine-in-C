#!/usr/bin/env python3
"""iq1s_experts.py - routed experts at 2.06 bits/weight (IQ2_XXS) or 1.56 (IQ1_S) for bin/k3.

    python3 tools/iq1s_experts.py --gguf <first .gguf shard> --hf <HF checkpoint dir> \
                                  --out <model dir> [--lm-head q8_0] [--keep-going]

Reads the routed experts of a llama.cpp GGUF (blk.N.ffn_{gate,up,down}_exps of type
IQ2_XXS (ggml 16) or IQ1_S (ggml 19), e.g. an imatrix "IQ2_XXS" Kimi K3.1 file) and writes
them as safetensors the engine streams:

    language_model.model.layers.N.block_sparse_moe.experts.E.w1.weight_<fmt>   gate
    language_model.model.layers.N.block_sparse_moe.experts.E.w2.weight_<fmt>   down
    language_model.model.layers.N.block_sparse_moe.experts.E.w3.weight_<fmt>   up

<fmt> = iq2xxs (U8 [rows][in/256*66]) or iq1s (U8 [rows][in/256*50]); the three matrices
of one expert are written back to back so the engine fetches an expert with ONE read (in
the GGUF they sit in three different tensors). Bytes are copied, never re-quantised. The
format is taken from the GGUF, per layer; the engine picks it per expert by tensor name.

--lm-head q8_0 writes language_model.lm_head.weight as Q8_0 (34 bytes per 32 weights,
ggml quantize_row_q8_0_ref via quant_trunk.q8_0): 1.25 GB instead of 2.35 GB of bf16,
which the 16 GB mode streams on EVERY token. The engine projects it with k3_matmul_q8_0.

DISK: the expert files (702 GB for IQ2_XXS K3.1) and the source GGUF do not fit together
on a 1 TB volume. Layers are converted in order and each layer file is complete when
written, so the GGUF can be fetched and converted shard by shard: --keep-going skips
layers whose GGUF tensors are not present yet and leaves existing layer files alone.

It also copies config.json and the model-level tensors (embed_tokens, lm_head, final norm,
output AttnRes) from the HF checkpoint, so <out> is a complete model dir for

    bin/k3 <out> --trunk <packed, optionally quant_trunk.py'd, trunk> ...

LAYOUT FACTS (llama.cpp src/models/kimi-k31.cpp load_arch_tensors)
    ffn_gate_exps / ffn_up_exps  ne = {latent, moe_inter, n_expert}  -> expert e is the
                                 contiguous [moe_inter rows][latent] slab e
    ffn_down_exps                ne = {moe_inter, latent, n_expert}  -> [latent][moe_inter]
    IQ1_S                        ggml type 19, 256 weights per 50-byte block
    IQ2_XXS                      ggml type 16, 256 weights per 66-byte block
"""
import argparse
import glob
import json
import os
import re
import struct
import sys

import numpy as np

GGML_IQ1_S, GGML_IQ2_XXS = 19, 16
QK_K, IQ1S_BYTES, IQ2XXS_BYTES = 256, 50, 66
# ggml type -> (tensor-name suffix, bytes per 256 weights)
FORMATS = {GGML_IQ1_S: ("weight_iq1s", IQ1S_BYTES), GGML_IQ2_XXS: ("weight_iq2xxs", IQ2XXS_BYTES)}
PRE = "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s.weight_iq1s"
PRE_FMT = "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s.%s"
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


def _lowbit_tables():
    """IQ2_XXS codebook and the IQ2 sign table, from the engine's copy (k3_lowbit_grids.h)."""
    h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "core",
                     "k3_lowbit_grids.h")
    t = open(h).read()
    g = t[t.index("k3_iq2xxs_grid"):t.index("k3_ksigns_iq2xs")]
    grid = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]{16}", g)]
    k = t[t.index("k3_ksigns_iq2xs[128] = {"):]
    signs = [int(v) for v in re.findall(r"\b\d+\b", k[k.index("{"):k.index("}")])]
    assert len(grid) == 256 and len(signs) == 128
    return (np.array(grid, dtype=np.uint64).view(np.uint8).reshape(256, 8).astype(np.float32),
            np.array(signs, dtype=np.uint8))


def iq2xxs_dequant(raw, n):
    """bytes -> float32[n], ggml dequantize_row_iq2_xxs."""
    grid, ks = _lowbit_tables()
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, IQ2XXS_BYTES)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    q = b[:, 2:].reshape(-1, 8, 8)                                   # [nb, ib, 8 bytes]
    a = q[:, :, 4:].copy().view(np.uint32)[:, :, 0].astype(np.int64)  # [nb, ib]
    db = (d[:, None] * (np.float32(0.5) + (a >> 28).astype(np.float32)) * np.float32(0.25)).astype(np.float32)
    g = grid[q[:, :, :4].astype(np.int64)]                           # [nb, ib, 4, 8]
    sg = ks[(a[:, :, None] >> (7 * np.arange(4))) & 127]             # [nb, ib, 4]
    neg = ((sg[..., None] >> np.arange(8)) & 1).astype(bool)          # [nb, ib, 4, 8]
    w = (db[:, :, None, None] * g).astype(np.float32)
    w = np.where(neg, -w, w)
    return w.reshape(-1)[:n].astype(np.float32)


# ----------------------------------------------------------------------------- convert
def convert(gguf_first, hf_dir, out, lm_head=None, keep_going=False):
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
    done = 0
    for L in layers:
        mats = {}
        lpath = os.path.join(out, "experts-layer%03d.safetensors" % L)
        names = ["blk.%d.%s.weight" % (L, g) for g in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")]
        if keep_going and (os.path.exists(lpath) or any(n not in tens for n in names)):
            continue
        ltyp = None
        for wid, gname in (("w1", "ffn_gate_exps"), ("w3", "ffn_up_exps"), ("w2", "ffn_down_exps")):
            p, off, typ, ne = tens["blk.%d.%s.weight" % (L, gname)]
            if typ not in FORMATS:
                raise SystemExit("blk.%d.%s is ggml type %d; this tool copies IQ2_XXS (16) or "
                                 "IQ1_S (19) bytes and never re-quantises" % (L, gname, typ))
            if ltyp is not None and typ != ltyp:
                raise SystemExit("blk.%d: gate/up/down have different ggml types" % L)
            ltyp = typ
            cols, rows, nexp = ne
            if cols % QK_K:
                raise SystemExit("blk.%d.%s row width %d is not a multiple of 256" % (L, gname, cols))
            rowb = cols // QK_K * FORMATS[typ][1]
            mats[wid] = (p, off, rows, cols, nexp, rowb)
        suffix = FORMATS[ltyp][0]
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
                    if len(data) != rows * rowb:
                        raise SystemExit("blk.%d: short read (truncated GGUF?)" % L)
                    items.append((PRE_FMT % (L, e, wid, suffix), "U8", (rows, rowb), data))
                    total += len(data)
        tmp = lpath + ".part"
        write_safetensors(tmp, items)
        os.replace(tmp, lpath)                    # a layer file is complete or absent
        done += 1
        print("  layer %d: %d experts %s, %.2f GB" % (L, nexp, suffix[7:],
              sum(len(i[3]) for i in items) / 1e9), flush=True)

    # model-level tensors from the HF checkpoint (once: --keep-going reruns skip it)
    if keep_going and os.path.exists(os.path.join(out, "model-level.safetensors")):
        print("wrote %s: %d new layer files of experts (%.2f GB); model-level.safetensors "
              "already present" % (out, done, total / 1e9))
        return
    found = []
    for st in sorted(glob.glob(os.path.join(hf_dir, "*.safetensors"))):
        for name in MODEL_LEVEL:
            if name in [f[0] for f in found]:
                continue
            t = read_safetensors_tensor(st, name)
            if t:
                if lm_head == "q8_0" and name == "language_model.lm_head.weight":
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                    import quant_trunk as QT
                    if t[0] != "BF16" or len(t[1]) != 2 or t[1][1] % 32:
                        raise SystemExit("lm_head is %s %s; expected 2-D BF16, width %% 32" % (t[0], t[1]))
                    rows, cols = t[1]
                    u16 = np.frombuffer(t[2], dtype=np.uint16).reshape(rows, cols)
                    q = b"".join(QT.q8_0(QT.bf16_to_f32(u16[r0:r0 + 4096])).tobytes()
                                 for r0 in range(0, rows, 4096))
                    t = ("Q8_0", t[1], q)
                found.append((name, t[0], t[1], t[2]))
    write_safetensors(os.path.join(out, "model-level.safetensors"), found)
    for fn in ("tiktoken.model", "tokenizer_config.json"):     # so --chat finds them in <out>
        if os.path.exists(os.path.join(hf_dir, fn)):
            with open(os.path.join(hf_dir, fn), "rb") as fi, open(os.path.join(out, fn), "wb") as fo:
                fo.write(fi.read())
    print("wrote %s: %d new layer files of experts (%.2f GB), %d model-level tensors%s"
          % (out, done, total / 1e9, len(found), ", lm_head Q8_0" if lm_head else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True,
                    help="first shard of a GGUF with IQ2_XXS (or IQ1_S) experts")
    ap.add_argument("--hf", required=True, help="HF checkpoint dir: config.json + model-level tensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lm-head", choices=("bf16", "q8_0"), default="bf16",
                    help="q8_0: store lm_head as Q8_0 (1.25 GB instead of 2.35 GB per token)")
    ap.add_argument("--keep-going", action="store_true",
                    help="skip layers missing from the GGUF or already converted "
                         "(convert shard by shard when disk is short)")
    a = ap.parse_args()
    convert(a.gguf, a.hf, a.out, None if a.lm_head == "bf16" else a.lm_head, a.keep_going)
    return 0


if __name__ == "__main__":
    sys.exit(main())
