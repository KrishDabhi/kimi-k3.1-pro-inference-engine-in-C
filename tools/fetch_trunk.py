#!/usr/bin/env python3
"""fetch_trunk.py - get the Kimi K3.1 Pro trunk and model-level files WITHOUT downloading
the 1.56 TB official checkpoint.

    # straight from Hugging Face, ~114 GB transferred instead of 1,561 GB
    python3 tools/fetch_trunk.py \
        --src https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main \
        --trunk-out /models/k31_trunk_bf16 --hf-out /models/k31_hf

    # from shards already on disk (download a few, run, delete, repeat; it resumes)
    python3 tools/fetch_trunk.py --src /scratch/k31_shards \
        --trunk-out /models/k31_trunk_bf16 --hf-out /models/k31_hf

WHAT IT WRITES
  --trunk-out  trunk.bin + trunk.json: every non-routed-expert tensor of the 93 layers,
               one 4096-aligned run per layer, exactly the format tools/pack_trunk.py
               writes (bf16, ~108.8 GB). Then: quant_trunk.py --type q3_k (-> 23.4 GB)
               and delete this bf16 copy.
  --hf-out     config.json, the tokenizer files, and model-level.safetensors holding the
               embedding, lm_head, final norm and output AttnRes tensors (~4.7 GB bf16).
               This directory is what tools/iq1s_experts.py --hf reads.

HOW
  A safetensors shard is an 8-byte header length, a JSON header with every tensor's
  byte range, then the data. From a URL this tool reads only each shard's header (a few
  hundred KB) and then the byte ranges of the tensors it needs, with HTTP Range requests.
  The routed experts (1.45 TB of the 1.56 TB) are never transferred.

  Layers are written in order and the manifest is saved after every layer, so an
  interrupted run continues where it stopped (rerun the same command). With a local
  --src it stops at the first layer whose shard is not present and says which shard to
  fetch next; download it, delete shards whose layers are done, rerun.

  HF_TOKEN in the environment is sent as a bearer token if the repository needs one.
"""
import argparse
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request

ALIGN = 4096
CHUNK = 64 << 20
EXPERT = ".block_sparse_moe.experts."
LAYER = "language_model.model.layers.%d."
MODEL_LEVEL = ("language_model.model.embed_tokens.weight", "language_model.lm_head.weight",
               "language_model.model.norm.weight",
               "language_model.model.output_attn_res_norm.weight",
               "language_model.model.output_attn_res_proj.weight")
SMALL_FILES = ("config.json", "tiktoken.model", "tokenizer_config.json",
               "generation_config.json", "chat_template.jinja")


class MissingShard(Exception):
    pass


class Source:
    """A directory or a URL prefix holding model.safetensors.index.json and the shards."""

    def __init__(self, src):
        self.src = src.rstrip("/")
        self.remote = src.startswith("http://") or src.startswith("https://")
        self.token = os.environ.get("HF_TOKEN")
        self.bytes_in = 0

    def _req(self, name, rng=None):
        r = urllib.request.Request(self.src + "/" + name)
        if rng:
            r.add_header("Range", "bytes=%d-%d" % rng)
        if self.token:
            r.add_header("Authorization", "Bearer " + self.token)
        return r

    def read(self, name, off, n):
        if n <= 0:
            return b""
        if not self.remote:
            p = os.path.join(self.src, name)
            if not os.path.exists(p):
                raise MissingShard(name)
            with open(p, "rb") as f:
                f.seek(off)
                b = f.read(n)
            if len(b) != n:
                raise SystemExit("%s: short read at %d (file truncated?)" % (name, off))
            return b
        for attempt in range(5):
            try:
                with urllib.request.urlopen(self._req(name, (off, off + n - 1)), timeout=120) as r:
                    if r.status != 206 and not (r.status == 200 and off == 0):
                        raise SystemExit("%s: server ignored the Range request (HTTP %d); "
                                         "use a local --src instead" % (name, r.status))
                    b = r.read(n)
                if len(b) != n:
                    raise urllib.error.URLError("short body %d of %d" % (len(b), n))
                self.bytes_in += n
                return b
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                    raise SystemExit("%s/%s: HTTP %d%s" % (self.src, name, e.code,
                        " (accept the model license on Hugging Face and set HF_TOKEN)"
                        if e.code in (401, 403) else ""))
                if attempt == 4:
                    raise SystemExit("%s: %s" % (name, e))
                time.sleep(2 ** attempt)

    def whole(self, name):
        """A small file, or None if it does not exist."""
        if not self.remote:
            p = os.path.join(self.src, name)
            return open(p, "rb").read() if os.path.exists(p) else None
        try:
            with urllib.request.urlopen(self._req(name), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise SystemExit("%s/%s: HTTP %d%s" % (self.src, name, e.code,
                " (accept the model license on Hugging Face and set HF_TOKEN)"
                if e.code in (401, 403) else ""))

    def weight_map(self):
        idx = self.whole("model.safetensors.index.json")
        if idx is not None:
            return json.loads(idx)["weight_map"]
        if self.remote:
            raise SystemExit("no model.safetensors.index.json at " + self.src)
        wm = {}                                       # local, no index: scan what is here
        for fn in sorted(os.listdir(self.src)):
            if fn.endswith(".safetensors"):
                for name in header(self, fn)[0]:
                    if name != "__metadata__":
                        wm[name] = fn
        return wm


_HDR = {}


def header(src, shard):
    if shard not in _HDR:
        (n,) = struct.unpack("<Q", src.read(shard, 0, 8))
        _HDR[shard] = (json.loads(src.read(shard, 8, n)), 8 + n)
    return _HDR[shard]


def fetch_tensors(src, names, wm, sink):
    """Write the named tensors to sink back to back, merging adjacent byte ranges of the
    same shard into one request. Returns {name: (offset in this write, nbytes, dtype, shape)}."""
    loc = []
    for name in names:
        hdr, base = header(src, wm[name])
        e = hdr[name]
        a, b = e["data_offsets"]
        loc.append((wm[name], base + a, b - a, name, e["dtype"], e["shape"]))
    loc.sort()
    out, pos, i = {}, 0, 0
    while i < len(loc):
        shard, start, n, *_ = loc[i]
        j, end = i, start + n
        while j + 1 < len(loc) and loc[j + 1][0] == shard and loc[j + 1][1] == end:
            j += 1
            end += loc[j][2]
        for k in range(i, j + 1):
            _, s, nb, name, dt, shp = loc[k]
            out[name] = (pos + (s - start), nb, dt, shp)
        off = start
        while off < end:
            m = min(CHUNK, end - off)
            sink.write(src.read(shard, off, m))
            off += m
        pos += end - start
        i = j + 1
    return out


def write_safetensors(path, items):
    hdr, off = {}, 0
    for name, dt, shape, data in items:
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for *_, data in items:
            f.write(data)
    os.replace(tmp, path)


def do_trunk(src, wm, out, nlayers):
    os.makedirs(out, exist_ok=True)
    binp, manp = os.path.join(out, "trunk.bin"), os.path.join(out, "trunk.json")
    part = manp + ".part"
    man = {"n_layers": nlayers, "align": ALIGN, "layers": []}
    if os.path.exists(manp):
        print("trunk: %s is complete, skipping" % manp)
        return 0
    if os.path.exists(part):
        man = json.load(open(part))
    done = len(man["layers"])
    end = man["layers"][-1]["file_off"] + man["layers"][-1]["nbytes"] if done else 0
    mode = "r+b" if os.path.exists(binp) else "wb"
    t0, moved = time.time(), 0
    with open(binp, mode) as f:
        f.truncate(end)
        f.seek(end)
        for L in range(done, nlayers):
            pre = LAYER % L
            names = sorted(n for n in wm if n.startswith(pre) and EXPERT not in n)
            if not names:
                raise SystemExit("layer %d: no tensors in the index" % L)
            file_off = f.tell()
            try:
                t = fetch_tensors(src, names, wm, f)
            except MissingShard as e:
                f.truncate(file_off)
                need = sorted({wm[n] for n in names})
                print("trunk: stopped at layer %d of %d. Needs shard(s): %s\n"
                      "  download them into %s and rerun the same command; shards holding "
                      "only layers < %d can be deleted." % (L, nlayers, ", ".join(need),
                                                            src.src, L))
                return 3
            own = sum(v[1] for v in t.values())
            pad = (-f.tell()) % ALIGN
            if pad:
                f.write(b"\0" * pad)
            man["layers"].append({
                "layer": L, "shard": wm[names[0]], "file_off": file_off,
                "nbytes": (own + ALIGN - 1) & ~(ALIGN - 1),
                "tensors": {n: {"off": v[0], "nbytes": v[1], "dtype": v[2], "shape": v[3]}
                            for n, v in sorted(t.items())}})
            moved += own
            f.flush()
            os.fsync(f.fileno())
            with open(part, "w") as m:
                json.dump(man, m)
            if (L + 1) % 5 == 0 or L + 1 == nlayers:
                el = time.time() - t0
                print("  trunk %d/%d layers, %.2f GB this run, %.0f MB/s"
                      % (L + 1, nlayers, moved / 1e9, moved / 1e6 / max(el, 1e-9)), flush=True)
    os.replace(part, manp)
    print("trunk: wrote %s (%d layers)" % (manp, nlayers))
    return 0


def do_model_level(src, wm, out):
    os.makedirs(out, exist_ok=True)
    for fn in SMALL_FILES:
        b = src.whole(fn)
        if b is not None:
            open(os.path.join(out, fn), "wb").write(b)
    if not os.path.exists(os.path.join(out, "config.json")):
        raise SystemExit("no config.json at " + src.src)
    dst = os.path.join(out, "model-level.safetensors")
    if os.path.exists(dst):
        print("model-level: %s exists, skipping" % dst)
        return 0
    names = [n for n in MODEL_LEVEL if n in wm]
    items = []
    try:
        for n in names:
            hdr, base = header(src, wm[n])
            e = hdr[n]
            a, b = e["data_offsets"]
            data = bytearray()
            off = base + a
            while off < base + b:
                m = min(CHUNK, base + b - off)
                data += src.read(wm[n], off, m)
                off += m
            items.append((n, e["dtype"], e["shape"], bytes(data)))
    except MissingShard as e:
        print("model-level: needs shard %s; download it and rerun" % e)
        return 3
    write_safetensors(dst, items)
    print("model-level: wrote %s (%d tensors, %.2f GB)"
          % (dst, len(items), sum(len(i[3]) for i in items) / 1e9))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="URL prefix (.../resolve/main) or shard directory")
    ap.add_argument("--trunk-out", required=True)
    ap.add_argument("--hf-out", required=True)
    ap.add_argument("--layers", type=int, default=0, help="default: num_hidden_layers from config")
    a = ap.parse_args()
    src = Source(a.src)
    wm = src.weight_map()
    cfg = src.whole("config.json")
    n = a.layers or json.loads(cfg).get("text_config", json.loads(cfg)).get("num_hidden_layers", 93)
    rc = do_model_level(src, wm, a.hf_out)
    rc = max(rc, do_trunk(src, wm, a.trunk_out, n))
    if src.remote:
        print("transferred %.2f GB" % (src.bytes_in / 1e9))
    return rc


if __name__ == "__main__":
    sys.exit(main())
