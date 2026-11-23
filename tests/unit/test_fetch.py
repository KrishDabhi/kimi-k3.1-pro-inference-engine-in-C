#!/usr/bin/env python3
"""test_fetch.py - tools/fetch_trunk.py and tools/gguf_types.py, over HTTP Range requests.

    python3 tests/unit/test_fetch.py <bin/k3> <work_dir>

Serves a tiny Kimi K3.1 checkpoint from a local HTTP server that honours Range (as the
Hugging Face CDN does) and checks:
  (a) fetch_trunk.py over HTTP writes the same tensors, byte for byte, as pack_trunk.py
      reading the files, and bin/k3 gives bit-identical logits with either trunk;
  (b) it transfers only trunk + model-level bytes, not the routed experts;
  (c) a local-directory run interrupted after some layers resumes to the same result;
  (d) gguf_types.py reads expert types from GGUF headers (local and over HTTP) and
      gives the right verdict for all-IQ2_XXS and for an IQ2_XXS + Q2_K mix.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, HERE)
from test_iq1s_e2e import write_gguf  # noqa: E402

IDS = "3,7,11,5,9,40,2,77"
ENV = dict(os.environ, no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")


def serve(root):
    served = {"bytes": 0}

    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=root, **k)

        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.translate_path(self.path)
            if not os.path.isfile(path):
                self.send_error(404)
                return
            size = os.path.getsize(path)
            rng = self.headers.get("Range")
            if not rng:
                self.send_response(200)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with open(path, "rb") as f:
                    data = f.read()
                self.wfile.write(data)
                served["bytes"] += len(data)
                return
            a, b = rng.split("=")[1].split("-")
            a, b = int(a), min(int(b), size - 1)
            self.send_response(206)
            self.send_header("Content-Range", "bytes %d-%d/%d" % (a, b, size))
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(a)
                data = f.read(b - a + 1)
            self.wfile.write(data)
            served["bytes"] += len(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1], served


def run(cmd, ok_codes=(0,)):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode not in ok_codes:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise SystemExit("FAILED (%d): %s" % (r.returncode, " ".join(cmd)))
    return r.stdout


def tensors(tdir):
    man = json.load(open(os.path.join(tdir, "trunk.json")))
    out = {}
    with open(os.path.join(tdir, "trunk.bin"), "rb") as f:
        for lay in man["layers"]:
            for n, t in lay["tensors"].items():
                f.seek(lay["file_off"] + t["off"])
                out[n] = (t["dtype"], t["shape"], f.read(t["nbytes"]))
    return out


def main():
    k3, work = sys.argv[1], sys.argv[2]
    py = sys.executable
    ck = os.path.join(work, "ck")
    run([py, os.path.join(TOOLS, "make_tiny_checkpoint.py"), ck, "--k31", "--prompt-ids", IDS])
    wm = {}
    for fn in sorted(os.listdir(ck)):
        if fn.endswith(".safetensors"):
            with open(os.path.join(ck, fn), "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                for name in json.loads(f.read(n)):
                    if name != "__metadata__":
                        wm[name] = fn
    json.dump({"weight_map": wm}, open(os.path.join(ck, "model.safetensors.index.json"), "w"))
    ck_bytes = sum(os.path.getsize(os.path.join(ck, f)) for f in os.listdir(ck))
    ok = True

    run([py, os.path.join(TOOLS, "pack_trunk.py"), ck, os.path.join(work, "packed"), "13"])
    srv, url, served = serve(ck)
    out = run([py, os.path.join(TOOLS, "fetch_trunk.py"), "--src", url,
               "--trunk-out", os.path.join(work, "http"), "--hf-out", os.path.join(work, "hf")])
    srv.shutdown()
    a, b = tensors(os.path.join(work, "packed")), tensors(os.path.join(work, "http"))
    same = a.keys() == b.keys() and all(a[k] == b[k] for k in a)
    ok &= same
    print("  (a) HTTP fetch == pack_trunk, %d tensors byte-identical: %s"
          % (len(a), "PASS" if same else "FAIL"))
    expert_bytes = 0
    for fn in os.listdir(ck):
        if fn.endswith(".safetensors"):
            with open(os.path.join(ck, fn), "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                h = json.loads(f.read(n))
            expert_bytes += sum(e["data_offsets"][1] - e["data_offsets"][0]
                                for k, e in h.items() if ".block_sparse_moe.experts." in k)
    lean = served["bytes"] <= ck_bytes - expert_bytes
    ok &= lean
    print("  (b) served %.2f MB of a %.2f MB checkpoint (%.2f MB are routed experts, never "
          "requested): %s" % (served["bytes"] / 1e6, ck_bytes / 1e6, expert_bytes / 1e6,
                              "PASS" if lean else "FAIL"))

    lg = []
    for t in ("packed", "http"):
        lp = os.path.join(work, t + ".logits")
        run([k3, ck, "--trunk", os.path.join(work, t), "--trunk-gb", "0.2", "--cache-gb", "0.01",
             "--ids", IDS, "--gen", "1", "--dump-logits", lp])
        lg.append(open(lp, "rb").read())
    g = lg[0] == lg[1] and len(lg[0]) > 0
    ok &= g
    print("  (a) bin/k3 logits with the fetched trunk bit-identical to the packed trunk: %s"
          % ("PASS" if g else "FAIL"))

    # (c) resume: complete a local run, then fake an interruption after 5 layers
    loc = os.path.join(work, "local")
    run([py, os.path.join(TOOLS, "fetch_trunk.py"), "--src", ck, "--trunk-out", loc,
         "--hf-out", os.path.join(work, "hf2")])
    man = json.load(open(os.path.join(loc, "trunk.json")))
    full = open(os.path.join(loc, "trunk.bin"), "rb").read()
    man["layers"] = man["layers"][:5]
    os.remove(os.path.join(loc, "trunk.json"))
    json.dump(man, open(os.path.join(loc, "trunk.json.part"), "w"))
    with open(os.path.join(loc, "trunk.bin"), "r+b") as f:
        f.truncate(man["layers"][-1]["file_off"] + man["layers"][-1]["nbytes"] + 12345)  # torn write
    run([py, os.path.join(TOOLS, "fetch_trunk.py"), "--src", ck, "--trunk-out", loc,
         "--hf-out", os.path.join(work, "hf2")])
    g = open(os.path.join(loc, "trunk.bin"), "rb").read() == full and tensors(loc) == b
    ok &= g
    print("  (c) local run resumed after layer 5 (torn tail) == uninterrupted run: %s"
          % ("PASS" if g else "FAIL"))
    g = os.path.exists(os.path.join(work, "hf", "model-level.safetensors")) and \
        os.path.exists(os.path.join(work, "hf", "config.json"))
    ok &= g
    print("  model-level.safetensors + config.json written: %s" % ("PASS" if g else "FAIL"))

    # (d) gguf_types: all IQ2_XXS (type 16), then down as Q2_K (type 10)
    gd = os.path.join(work, "gguf")
    os.makedirs(gd)
    blob = bytes(66 * 4)
    for tag, down in (("ok", 16), ("mix", 10)):
        ts = []
        for L in (1, 2):
            ts.append(("blk.%d.ffn_gate_exps.weight" % L, (256, 4, 1), 16, blob))
            ts.append(("blk.%d.ffn_up_exps.weight" % L, (256, 4, 1), 16, blob))
            ts.append(("blk.%d.ffn_down_exps.weight" % L, (256, 4, 1), down, blob))
        ts.append(("blk.1.attn_q.weight", (256, 4), 8, bytes(34 * 32)))
        write_gguf(os.path.join(gd, "m-%s-00001-of-00001.gguf" % tag), ts)
    srv, url, _ = serve(gd)
    for where in ("local", "http"):
        base = gd if where == "local" else url
        o1 = run([py, os.path.join(TOOLS, "gguf_types.py"), base + "/m-ok-00001-of-00001.gguf"])
        o2 = run([py, os.path.join(TOOLS, "gguf_types.py"), base + "/m-mix-00001-of-00001.gguf"],
                 ok_codes=(1,))
        g = "every routed expert is IQ2_XXS" in o1 and "NOT convertible" in o2 and "Q2_K x2" in o2
        ok &= g
        print("  (d) gguf_types %-5s: all-IQ2_XXS accepted, IQ2_XXS+Q2_K refused: %s"
              % (where, "PASS" if g else "FAIL"))
    srv.shutdown()
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
