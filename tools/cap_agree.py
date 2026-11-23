#!/usr/bin/env python3
"""cap_agree.py - what does --experts N change, on YOUR prompts? Measure before using it.

    python3 tools/cap_agree.py <model_dir> --trunk <trunk_dir> --prompts prompts.txt \
        --caps 11,8 --gen 48 [-- extra bin/k3 args, e.g. --preset 16gb]

For every prompt (one per line: plain text, or `ids:1,2,3` for token ids) it runs bin/k3 greedily with all 16 routed
experts and with each --experts N, then reports per cap:

  same tokens   generated tokens identical to the uncapped run, position by position
  first diff    mean index of the first differing token (higher is better; = --gen if none)
  exact runs    prompts whose whole generation is identical
  GB read       routed-expert bytes actually read (the JSON's expert_bytes_read)

Greedy decoding diverges for good once one token differs, so "first diff" is the strict
number and "same tokens" counts positions that happen to re-align. Read the differing
generations yourself for the tasks you care about (code, math): token agreement says how
often the output changes, not whether the changed output is worse.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile


def run(k3, model, trunk, prompt, gen, cap, extra, out):
    cmd = [k3, model, "--trunk", trunk] + (["--ids", prompt[4:]] if prompt.startswith("ids:") else ["--prompt", prompt]) + [ "--gen", str(gen), "--out", out] + extra
    if cap:
        cmd += ["--experts", str(cap)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-1500:] + r.stderr[-1500:])
        raise SystemExit("bin/k3 failed: %s" % " ".join(cmd))
    d = json.load(open(out))
    return d["generated_ids"], d.get("expert_bytes_read", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--caps", default="11,8")
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--k3", default=os.path.join(os.path.dirname(__file__), "..", "bin", "k3"))
    ap.add_argument("extra", nargs="*", help="after --: extra bin/k3 arguments")
    a = ap.parse_args()
    prompts = [l.rstrip("\n") for l in open(a.prompts) if l.strip()]
    caps = [int(c) for c in a.caps.split(",")]
    out = os.path.join(tempfile.mkdtemp(), "o.json")
    base, base_gb = [], 0
    for p in prompts:
        ids, b = run(a.k3, a.model, a.trunk, p, a.gen, 0, a.extra, out)
        base.append(ids)
        base_gb += b
    print("all 16 experts: %d prompts x %d tokens, %.1f GB of expert reads"
          % (len(prompts), a.gen, base_gb / 1e9))
    for c in caps:
        same = total = exact = 0
        first = []
        gb = 0
        for p, ref in zip(prompts, base):
            ids, b = run(a.k3, a.model, a.trunk, p, a.gen, c, a.extra, out)
            gb += b
            n = min(len(ids), len(ref))
            s = sum(1 for i in range(n) if ids[i] == ref[i])
            same += s
            total += n
            fd = next((i for i in range(n) if ids[i] != ref[i]), n)
            first.append(fd)
            exact += fd == n
        print("--experts %2d: same tokens %5.1f%%, first diff at %.1f of %d, exact runs %d/%d, "
              "%.1f GB of expert reads (%.0f%%)"
              % (c, 100.0 * same / max(total, 1), sum(first) / max(len(first), 1), a.gen,
                 exact, len(prompts), gb / 1e9, 100.0 * gb / max(base_gb, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
