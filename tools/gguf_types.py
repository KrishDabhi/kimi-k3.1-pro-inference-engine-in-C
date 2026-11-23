#!/usr/bin/env python3
"""gguf_types.py - which quantisation types a (split) GGUF uses for the routed experts,
read from the headers only. Run it BEFORE downloading ~700 GB.

    python3 tools/gguf_types.py \
        https://huggingface.co/<user>/<repo>/resolve/main/<dir>/<name>-00001-of-00014.gguf
    python3 tools/gguf_types.py /scratch/k31-iq2xxs-00001-of-00014.gguf

Given the first shard of a split GGUF it visits every "-0000N-of-0000M" shard. From a URL
it reads only each shard's header with HTTP Range requests (a few MB per shard; the
first shard carries the tokenizer vocabulary). HF_TOKEN is sent if set.

Prints, per expert tensor kind (ffn_gate_exps / ffn_up_exps / ffn_down_exps), how many
layers use each ggml type, and whether tools/iq1s_experts.py can convert the file:
it copies IQ2_XXS (2.0625 bits) or IQ1_S (1.5625 bits) expert bytes, one type per layer,
and refuses everything else. For this engine's 2-bit floor all expert tensors must be
IQ2_XXS.
"""
import os
import re
import struct
import sys
import urllib.request

GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
              9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
              15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
              26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
              35: "TQ2_0", 39: "MXFP4"}
SUPPORTED = {"IQ2_XXS", "IQ1_S"}


class Reader:
    """Sequential reader over a local file or a URL, fetching more on demand."""

    def __init__(self, where):
        self.where, self.buf, self.pos = where, b"", 0
        self.remote = where.startswith("http://") or where.startswith("https://")
        self.f = None if self.remote else open(where, "rb")
        self.fetched = 0

    def _more(self, need):
        if not self.remote:
            self.buf += self.f.read(max(need, 1 << 20))
            return
        want = max(need, 4 << 20, len(self.buf))
        r = urllib.request.Request(self.where)
        r.add_header("Range", "bytes=%d-%d" % (len(self.buf), len(self.buf) + want - 1))
        if os.environ.get("HF_TOKEN"):
            r.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
        with urllib.request.urlopen(r, timeout=120) as resp:
            if resp.status != 206:
                raise SystemExit("%s: server ignored the Range request (HTTP %d)"
                                 % (self.where, resp.status))
            b = resp.read()
        self.fetched += len(b)
        self.buf += b

    def take(self, n):
        while self.pos + n > len(self.buf):
            before = len(self.buf)
            self._more(self.pos + n - len(self.buf))
            if len(self.buf) == before:
                raise SystemExit("%s: header ends early" % self.where)
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]


def _skip_val(r, t):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8:
        r.take(r.u("Q"))
    elif t == 9:
        et, n = r.u("I"), r.u("Q")
        if et in fixed:
            r.take(fixed[et] * n)
        else:
            for _ in range(n):
                _skip_val(r, et)
    else:
        r.take(fixed[t])


def tensor_types(where):
    r = Reader(where)
    if r.take(4) != b"GGUF":
        raise SystemExit(where + ": not a GGUF file")
    ver = r.u("I")
    if ver < 2:
        raise SystemExit("GGUF v%d is not supported" % ver)
    nt, nkv = r.u("Q"), r.u("Q")
    for _ in range(nkv):
        r.take(r.u("Q"))
        _skip_val(r, r.u("I"))
    out = []
    for _ in range(nt):
        name = r.take(r.u("Q")).decode()
        nd = r.u("I")
        ne = [r.u("Q") for _ in range(nd)]
        typ = r.u("I")
        r.u("Q")
        out.append((name, typ, ne))
    return out, r.fetched


def shards(first):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    return ["%s-%05d-of-%s.gguf" % (m.group(1), i, m.group(3)) for i in range(1, int(m.group(3)) + 1)]


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    kinds = {"ffn_gate_exps": {}, "ffn_up_exps": {}, "ffn_down_exps": {}}
    other, per_layer, total = {}, {}, 0
    for s in shards(sys.argv[1]):
        ts, fetched = tensor_types(s)
        total += fetched
        for name, typ, ne in ts:
            tn = GGML_TYPES.get(typ, "type%d" % typ)
            k = next((k for k in kinds if ("." + k + ".") in name), None)
            if k:
                kinds[k][tn] = kinds[k].get(tn, 0) + 1
                L = int(name.split(".")[1])
                per_layer.setdefault(L, set()).add(tn)
            else:
                other[tn] = other.get(tn, 0) + 1
        print("  read header of %s" % os.path.basename(s), flush=True)
    print("\nrouted experts (count of layers per type):")
    for k, d in kinds.items():
        print("  %-14s %s" % (k, ", ".join("%s x%d" % kv for kv in sorted(d.items())) or "-"))
    print("other tensors: " + ", ".join("%s x%d" % kv for kv in sorted(other.items())))
    bad = sorted(L for L, t in per_layer.items() if len(t) != 1 or not t <= SUPPORTED)
    floor = sorted(L for L, t in per_layer.items() if "IQ1_S" in t)
    if not per_layer:
        print("\nVERDICT: no routed-expert tensors found")
        return 1
    if bad:
        print("\nVERDICT: NOT convertible by iq1s_experts.py: layers %s mix types or use types "
              "other than IQ2_XXS / IQ1_S" % bad[:20])
        return 1
    if floor:
        print("\nVERDICT: convertible, but layers %s are IQ1_S (1.56 bits, below the 2-bit "
              "floor)" % floor[:20])
        return 1
    print("\nVERDICT: convertible, every routed expert is IQ2_XXS")
    if total:
        print("(read %.1f MB of headers)" % (total / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
