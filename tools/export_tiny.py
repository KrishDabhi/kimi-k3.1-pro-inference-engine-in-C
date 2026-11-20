#!/usr/bin/env python
"""export_tiny.py - write a K3 reference state_dict as the flat fp32 fixture k3_model reads.

    python tools/export_tiny.py <state_dict.pt> <out_prefix>
        -> <out_prefix>.bin   every tensor as little-endian float32, back to back
           <out_prefix>.json  {"config": ..., "n_tensors", "total_floats",
                               "tensors": {name: {"offset", "shape", "numel"}}}

Tensor names are the state_dict keys with '.' replaced by '_'; offsets count floats.
The config is copied from the oracle json written by make_k3_oracle.py
(pass --config <ref.json>), so the weights and the config cannot drift apart.

The repo's committed tiny_k3.bin predates this script; this exporter reproduces it
byte for byte from the same seed (checked when it was added).
"""
import argparse
import json
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state_dict")
    ap.add_argument("out_prefix")
    ap.add_argument("--config", required=True, help="ref json holding the 'config' block")
    a = ap.parse_args()

    sd = torch.load(a.state_dict, map_location="cpu", weights_only=True)
    cfg = json.load(open(a.config))["config"]

    tensors, off = {}, 0
    with open(a.out_prefix + ".bin", "wb") as f:
        for name in sorted(sd):
            t = sd[name].detach().to(torch.float32).contiguous().numpy()
            key = name.replace(".", "_")
            tensors[key] = {"offset": off, "shape": list(t.shape), "numel": int(t.size)}
            f.write(t.astype("<f4").tobytes())
            off += int(t.size)
    with open(a.out_prefix + ".json", "w") as f:
        json.dump({"config": cfg, "n_tensors": len(tensors), "total_floats": off,
                   "tensors": tensors}, f, indent=1)
    print(f"{len(tensors)} tensors, {off} floats -> {a.out_prefix}.bin/.json")


if __name__ == "__main__":
    sys.exit(main())
