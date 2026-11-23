#!/usr/bin/env python3
"""budget16.py - SSD bytes and seconds per token for Kimi K3.1 Pro under bin/k3 --preset 16gb.

    python3 tools/budget16.py                       # the default 16 GB plan below
    python3 tools/budget16.py --ram-gb 32 --drives 2 --experts 11

Arithmetic, not a measurement: bytes come from ggml block layouts and the K3.1 Pro shapes;
the RAM plan copies --preset 16gb (src/cli/k3_run.c, fit16). bin/k3 prints the same
"per token from SSD" figure from the actual files at startup; trust that one.

  trunk     every non-routed-expert weight, read EVERY token: pinned in RAM, or streamed
  lm_head   read every token (2.35 GB bf16, 1.25 GB Q8_0), streamed in 16 GB mode
  experts   top-k x 92 MoE layers x one expert's bytes, read every token
"""
import argparse

TRUNK_PARAMS = 56_743_648_000 - 2 * 163_840 * 7168       # repo census minus embed + lm_head
EXPERT_PARAMS = 3 * 3072 * 3584                           # 33,030,144
LM_PARAMS = 163_840 * 7168
MOE_LAYERS, N_LAYERS, TOPK = 92, 93, 16
BPW = {"bf16": 16.0, "q8_0": 8.5, "q4_0": 4.5, "q3_k": 3.4375, "iq2_xxs": 2.0625,
       "iq1_s": 1.5625, "mxfp4": 4.25}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ram-gb", type=float, default=16, help="installed RAM")
    ap.add_argument("--os-gb", type=float, default=3.5,
                    help="RAM the OS + desktop keep (MemTotal - MemAvailable before bin/k3)")
    ap.add_argument("--trunk", default="q3_k", choices=("bf16", "q8_0", "q4_0", "q3_k"))
    ap.add_argument("--expert-fmt", default="iq2_xxs", choices=("mxfp4", "iq2_xxs", "iq1_s"))
    ap.add_argument("--lm-head", default="q8_0", choices=("bf16", "q8_0"))
    ap.add_argument("--experts", type=int, default=TOPK, help="--experts N (16 = as trained)")
    ap.add_argument("--drives", type=int, default=1, help="NVMe drives striped (RAID0) on CPU lanes")
    ap.add_argument("--drive-gbs", type=float, default=3.2, help="sustained read per drive, GB/s")
    a = ap.parse_args()
    GB = 1e9

    avail = (a.ram_gb - a.os_gb) * GB
    reserve = (1.5 + 0.45 + 0.6) * GB + 0.05 * avail     # fit16 reserve
    trunk_budget = avail - reserve - 0.40 * GB             # minus the 0.40 GB expert cache
    trunk = TRUNK_PARAMS * BPW[a.trunk] / 8
    layer = trunk / N_LAYERS
    pinned = max(0.0, min(trunk, trunk_budget - 2 * layer))   # 2 ring slots stream the rest
    streamed = trunk - pinned
    lm = LM_PARAMS * BPW[a.lm_head] / 8
    exp1 = EXPERT_PARAMS * BPW[a.expert_fmt] / 8
    k = min(max(a.experts, 1), TOPK)
    experts = k * MOE_LAYERS * exp1
    total = streamed + lm + experts
    bw = a.drives * a.drive_gbs * GB
    print(f"RAM {a.ram_gb:.0f} GB: available {avail/GB:.1f}, reserved {reserve/GB:.2f}, "
          f"trunk pinned {pinned/GB:.1f} of {trunk/GB:.1f} GB ({a.trunk})")
    print(f"per token from SSD: trunk {streamed/GB:.2f} + lm_head {lm/GB:.2f} ({a.lm_head}) + "
          f"experts {experts/GB:.2f} ({k} x {MOE_LAYERS} x {exp1/1e6:.2f} MB {a.expert_fmt}) "
          f"= {total/GB:.2f} GB")
    print(f"SSD floor: {a.drives} x {a.drive_gbs} GB/s = {bw/GB:.1f} GB/s -> "
          f"{total/bw:.2f} s/token ({bw/total:.2f} tok/s)")
    print(f"expert files on disk: {MOE_LAYERS * 896 * exp1 / GB:.0f} GB; trunk file {trunk/GB:.1f} GB")
    if k < TOPK:
        print(f"NOTE --experts {k}: output differs from the model as trained (lossy)")


if __name__ == "__main__":
    main()
