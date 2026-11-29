# kimi-k3.1-pro-in-C

A C inference engine that runs **Kimi K3.1 Pro** (2.8 T parameters, ~104 B active per token) on a **16 GB RAM, Intel i7-10700K, Linux** PC. No weight is stored below **2 bits**. Inference is one 430 KB C binary; no Python runs while the model runs.

> **Status:**
> - Every format and code path is verified against PyTorch and ggml on tiny models (`make test`).
> - It is **been under QA on the real K3.1 Pro weights or on an i7-10700K**.
> - Speeds below are arithmetic for SSD time plus a CPU measurement taken on a remote server actuall benchmarks are under testing.

---

## 1. Quick start

The whole path in seven commands, run from the repository directory. Sections 2–5 explain each step and what can go wrong.

```bash
# 1. build and test (Linux, gcc or clang)
git clone https://github.com/krish-dabhi45/kimi-k3.1-pro-inference-engine-in-C.git && cd kimi-k3.1-pro-inference-engine-in-C
make i7-10700k && make test

# 2. trunk + config + tokenizer from the official repo: ~114 GB transferred, not 1.56 TB
python3 tools/fetch_trunk.py --src https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main \
        --trunk-out /models/k31_trunk_bf16 --hf-out /models/k31_hf

# 3. trunk to 3.44 bits (23.4 GB), then drop the bf16 copy
python3 tools/quant_trunk.py /models/k31_trunk_bf16 /models/k31_trunk_q3k --type q3_k && rm -r /models/k31_trunk_bf16

# 4. experts: check a K3.1 GGUF's expert types from its headers, then convert shard by shard (section 4.3)
python3 tools/gguf_types.py https://huggingface.co/<repo>/resolve/main/<path>-00001-of-000NN.gguf
python3 tools/iq1s_experts.py --gguf /models/gguf/<name>-00001-of-000NN.gguf \
        --hf /models/k31_hf --out /models/k31 --lm-head q8_0 --keep-going

# 5. run
sudo swapoff -a
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive \
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat
```

---

## 2. Requirements

| Item | Needed | Why |
|---|---|---|
| CPU | x86-64 with AVX2 + FMA + F16C (i7-10700K: yes) | Kernels use them; `make i7-10700k` emits no AVX-512 |
| RAM | 16 GB (32 GB halves the SSD reads, see §7) | Trunk layers that fit stay in RAM; the rest stream every token |
| OS | Linux (Kali / Debian / Ubuntu) | O_DIRECT reads, `MemAvailable`, mdadm |
| OS drive | any NVMe, ~20 GB free beyond the OS | the build (a few MB), Python + numpy + `hf`; all model data goes to `/models` |
| Model drives | 2 × NVMe (e.g. 2 × 512 GB) striped as RAID0, ≥ 1 TB usable | Experts 702 GB + trunk 23.4 GB + conversion scratch (§4.4) |
| Build packages | `gcc` or `clang`, `make`, `libgomp` (comes with gcc) | `sudo apt install build-essential` |
| Conversion packages | `python3`, `numpy`, `huggingface_hub` (`hf` CLI) | Download and conversion only: `pip install numpy huggingface_hub` |
| Test packages (optional) | `torch` (CPU) | Only the end-to-end tests compare against PyTorch; without it they print `NOT RUN` |
| Drive tools | `mdadm`, `xfsprogs`, `fio`, `nvme-cli` | RAID0 setup and checks: `sudo apt install mdadm xfsprogs fio nvme-cli` |

---

## 3. Setup

### 3.1 Build and test

```bash
make i7-10700k     # -march=skylake -mtune=skylake; on the 10700K itself plain `make` is the same
make test          # ~5 min; ends with "ALL WEIGHTLESS TESTS PASSED"
make bench         # every kernel on your cores: ms, weights/s
```

### 3.2 Model drives (RAID0)

Rule: at most **one** model drive may sit behind the motherboard chipset.

- On Z490 / B460 / H470 boards with a 10th-gen CPU, the M.2 slots are wired to the chipset. The chipset shares one ~3.9 GB/s link with everything behind it.
- The CPU's own lanes go to the x16-size slot(s), reached with an M.2-to-PCIe x4 adapter card.
- Board options and the full check are in [docs/GUIDE.md §4](docs/GUIDE.md).

Check where each drive is connected:

```bash
lsblk -d -o NAME,TRAN,MODEL,SIZE
for d in /sys/block/nvme*; do echo "$d -> $(readlink -f $d/device | grep -o '0000:00:[0-9a-f.]*' | head -1)"; done
#   00:01.x = CPU lanes      00:1b.x / 00:1c.x / 00:1d.x = chipset
```

Stripe the two model drives. **This erases them.**

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=2 --chunk=512K /dev/nvme1n1 /dev/nvme2n1
sudo mkfs.xfs /dev/md0 && sudo mkdir -p /models && sudo mount -o noatime /dev/md0 /models
echo '/dev/md0 /models xfs noatime 0 0' | sudo tee -a /etc/fstab
sudo mdadm --detail --scan | sudo tee -a /etc/mdadm/mdadm.conf && sudo update-initramfs -u
sudo chown $USER /models
sudo fio --name=t --filename=/dev/md0 --direct=1 --rw=randread --bs=1M --iodepth=32 --runtime=30 --readonly
```

The `fio` result is your real read speed. Two PCIe 3.0 drives should give ~6.4 GB/s.

### 3.3 OS settings for a run

```bash
sudo systemctl isolate multi-user.target   # optional: no desktop, ~2 GB more RAM for the trunk
sudo swapoff -a                            # the RAM-resident trunk must not be swapped out
grep MemAvailable /proc/meminfo            # what the engine will plan with
```

Return to the desktop with `sudo systemctl isolate graphical.target`; turn swap back on with `sudo swapon -a`.

---

## 4. Download the model

The engine needs three things from two sources:

| Piece | Source | Download size | Ends up as |
|---|---|---|---|
| Trunk (attention, shared experts, dense layer, routers, norms) | Official repo [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (1.56 TB, 96 safetensors shards) via `fetch_trunk.py` | ~108.8 GB | 23.4 GB Q3_K trunk |
| `config.json`, tokenizer, embedding, `lm_head`, final norms | Same official repo, same command | ~4.7 GB | `/models/k31_hf`, `lm_head` → 1.25 GB Q8_0 |
| Routed experts (92 layers × 896) | A community **K3.1** GGUF whose experts are **IQ2_XXS** | ~710 GB | 702 GB of expert files |

### 4.1 Hugging Face access

```bash
pip install -U huggingface_hub numpy
hf auth login           # or: export HF_TOKEN=hf_...
```

If the model page asks you to accept the Kimi K3.1 Pro License, accept it on the website first. Both `fetch_trunk.py` and `hf` send your token.

### 4.2 Trunk and model-level files (official repo)

```bash
python3 tools/fetch_trunk.py --src https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main \
        --trunk-out /models/k31_trunk_bf16 --hf-out /models/k31_hf
python3 tools/quant_trunk.py /models/k31_trunk_bf16 /models/k31_trunk_q3k --type q3_k
rm -r /models/k31_trunk_bf16
```

How `fetch_trunk.py` avoids the full download:

- It reads each shard's JSON header (byte offsets of every tensor).
- It then downloads only the byte ranges of non-expert tensors, using HTTP Range requests. The 1.45 TB of MXFP4 routed experts are never transferred.
- It saves its progress after every layer; if interrupted, rerun the same command.

If your network cannot do range requests, use the fallback:

1. Download shards with `hf download moonshotai/Kimi-K3.1-Pro <shard> --local-dir /models/shards`.
2. Run `fetch_trunk.py --src /models/shards ...`.
3. It stops at the first layer whose shard is missing and names it. Fetch that shard, delete finished shards, rerun.

### 4.3 Experts (community GGUF)

Moonshot publishes no GGUF. `iq1s_experts.py` copies expert bytes only if every expert tensor of a layer is IQ2_XXS (or IQ1_S, below the 2-bit floor). The engine has no kernel for other types.

**Check a file's types from its headers before downloading ~700 GB.** This reads only a few MB per shard:

```bash
python3 tools/gguf_types.py https://huggingface.co/<user>/<repo>/resolve/main/<dir>/<file>-00001-of-000NN.gguf
#   VERDICT: convertible, every routed expert is IQ2_XXS     <- usable
```

K3.1 GGUFs known on 2026-11-23:

| Repository | Expert types (as published) | Size | Usable here |
|---|---|---|---|
| [`KarLexAI/Kimi-K3.1-Pro-GGUF`](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF), folder `KLX-IQ2_XXS` | IQ2_XXS tier; per-tensor type map not published | 709.9 GB | **Check with `gguf_types.py` first** |
| [`fairfieldt/Kimi-K3.1-Pro-IQ2_XXS-Q2_K-GGUF`](https://huggingface.co/fairfieldt/Kimi-K3.1-Pro-IQ2_XXS-Q2_K-GGUF) | IQ2_XXS gate/up, **Q2_K down**; one GGUF split into byte ranges | 859 GB | No: no Q2_K expert kernel |
| [`midagedev/Kimi-K3.1-Pro-GGUF`](https://huggingface.co/midagedev/Kimi-K3.1-Pro-GGUF) | mostly **IQ1_S** (1.56 bits) | 580 GB | Converts, but below the 2-bit floor |

Kimi K3 (not K3.1) GGUFs do not work: the weights are different. If no published file passes the check, make one with llama.cpp's `llama-imatrix` + `llama-quantize` on a machine that holds the model. IQ2_XXS requires an importance matrix. The commands are in [docs/GUIDE.md §5](docs/GUIDE.md).

### 4.4 Shard-by-shard download and conversion (fits 1 TB)

The GGUF (~710 GB) and the converted experts (702 GB) do not fit on 1 TB together, so download one shard at a time:

1. Download one shard.
2. Convert every layer that is complete.
3. Delete shards no longer needed.

Keep the previous shard until the next one is converted, because a layer can span two shards.

```bash
REPO=<user>/<repo>; DIR=<dir>; NAME=<file name without -0000N-of-000NN.gguf>; N=<shard count>
mkdir -p /models/gguf
for i in $(seq 1 $N); do
  f=$(printf "%s-%05d-of-%05d.gguf" "$NAME" $i $N)
  hf download $REPO "$DIR/$f" --local-dir /models/gguf
  python3 tools/iq1s_experts.py --gguf "/models/gguf/$DIR/$(printf "%s-%05d-of-%05d.gguf" "$NAME" 1 $N)" \
          --hf /models/k31_hf --out /models/k31 --lm-head q8_0 --keep-going
  [ $i -gt 1 ] && rm -f "/models/gguf/$DIR/$(printf "%s-%05d-of-%05d.gguf" "$NAME" $((i-1)) $N)"
done
ls /models/k31/experts-layer*.safetensors | wc -l     # must print 92
```

How the conversion behaves:

- Each layer file is written to `.part` and renamed when complete, so an interrupted run never leaves a half layer.
- It refuses truncated reads, mixed types within a layer, and types other than IQ2_XXS / IQ1_S.

Disk use on the 1,024 GB array:

| Stage | Contents | Approx. size |
|---|---|---|
| After 4.2 | Q3_K trunk + small files | ~28 GB |
| Peak during 4.4 | trunk + converted experts + 2 GGUF shards | ~830 GB |
| Final | trunk + experts | ~730 GB |

---

## 5. Run

```bash
sudo swapoff -a
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive \
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat
```

Startup prints the RAM split and the GB read per token. Illustrative values for 14.8 GB available (your numbers come from your files and RAM):

```
16gb budget: 14.8 GB available (the OS and running programs already excluded), 1.00 GB kept free for the OS page cache, 2.55 GB scratch + KDA state + KV cache -> trunk 10.8 GB pinned/ring, expert cache 0.40 GB, ...
per token from SSD: 26.80 GB = trunk 13.02 GB streamed (N of 93 layers pinned) + lm_head 1.25 GB (Q8_0) + experts 12.53 GB (16 x 92 MoE layers x 8.52 MB IQ2_XXS)
```

Batch mode instead of chat:

```bash
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental \
         --prompt "Write a C function that reverses a string." --gen 64 --out run.json
```

`run.json` holds the generated token ids and text, bytes read per source, and peak RSS.

---

## 6. How it works

### 6.1 Why speed = bytes per token

All 2.8 T parameters do not fit in 16 GB. Every token runs all 93 layers:

- the **trunk** (attention, shared experts, routers): used by every token;
- **16 of 896 routed experts** per MoE layer: chosen per token.

Whatever is not in RAM is read from SSD for that token. A token therefore takes between max(SSD time, CPU time) and their sum. The engine reads layer L+1 and the chosen experts while computing, so the two overlap.

### 6.2 What is stored how

| Part | Format | Bits per weight | Read per token (16 GB, headless) | Notes |
|---|---|---|---|---|
| Routed experts (16 of 896 per layer, 92 layers) | **IQ2_XXS** (ggml layout) | 2.0625 | 12.53 GB | 8.52 MB per expert, copied from the GGUF unchanged |
| Trunk | **Q3_K** (ggml layout) | 3.4375 | 13.0 GB streamed, 10.3 GB pinned | 23.4 GB total; KDA `f_b_proj` (128 wide) is Q8_0 |
| Output head (`lm_head`) | **Q8_0** | 8.5 | 1.25 GB | Streamed in 4 MB chunks |
| Embedding | bf16 | 16 | 14 KB | One row per token |
| Router, norms, biases | f32 / bf16 | – | inside the trunk | Expert selection is never quantised |

The Q8_0 / Q4_0 / Q3_K / IQ1_S / IQ2_XXS kernels:

- turn activations into int8 per 32 values;
- compute each block's dot product exactly as an integer;
- add blocks in a fixed order.

So the scalar build and the AVX2 build give the same bits.

### 6.3 Where the OS runs, and where RAM goes

- **On disk:** the OS runs from its own NVMe; the model is on the RAID0 array.
- **In RAM:** `--preset 16gb` starts from `MemAvailable`, which already excludes the OS and running programs.

| From `MemAvailable` | Size |
|---|---|
| Left free for the OS page cache | max(1 GB, 5%) |
| Scratch, index, buffers | 1.5 GB |
| KDA recurrent state (69 layers × 96 heads × 128 × 128 floats) | 0.45 GB |
| KV cache (~8.8k positions × 67.6 KB) | 0.6 GB |
| Expert cache | 0.40 GB |
| Trunk: 2 ring slots + layers pinned largest first | the rest |

| 16 GB, OS use assumed (measure with `free -h`) | OS + programs | Trunk pinned |
|---|---|---|
| Desktop session | 3.5 GB | 8.0 GB |
| Headless | 1.2 GB | 10.3 GB |

The pinned trunk is not `mlock`ed. That is why swap must be off (§3.3).

### 6.4 Seconds per token (16 GB)

From `tools/budget16.py`:

- SSD: 3.2 GB/s per NVMe.
- CPU: 18.1 core-seconds per token, measured for this layout with `tools/bench_decode_layers.c` on a 2.1 GHz Xeon. On 8 cores that is 2.26 s.

| Setup | GB read per token | 1 NVMe | 2 NVMe RAID0 |
|---|---|---|---|
| Desktop session | 29.1 | 9.1–11.4 s | 4.5–6.8 s |
| **Headless** | 26.8 | 8.4–10.6 s | **4.2–6.5 s** |
| Headless + `--experts 11` *(changes output)* | 22.9 | 7.2–9.2 s | 3.6–5.6 s |
| Headless + `--experts 8` *(changes output)* | 20.5 | 6.4–8.3 s | 3.2–5.1 s |
| 32 GB RAM, headless | 13.8 | 4.3–6.6 s | 2.3–4.4 s |

On 16 GB, 13.0 of the 26.8 GB per token is trunk that does not fit in RAM. More RAM is the only change that removes it without changing the output. Plan with your own numbers:

```bash
python3 tools/budget16.py --avail-gb <MemAvailable in GB> --drives 2 --cpu-core-s <from bench_decode_layers>
```

### 6.5 Model support

- **Kimi K3.1 Pro:**
  - 69 Kimi Delta Attention layers + 24 Gated DeepSeek Sparse Attention (DSA) layers.
  - DSA uses a lightning indexer (32 heads × 128) to pick the top 2,048 positions.
  - KV cache is the 576-wide MLA latent plus the indexer key: 67.6 KB per position.
  - MoE: 896 experts, top-16, 2 shared, SiTU-GLU.
- **Kimi K3** (no DSA) still runs; its oracle test is in `make test`.

---

## 7. Reference

### Command line

| Flag | What it does |
|---|---|
| `--preset 16gb` | RAM plan of §6.3. Streams the embedding and `lm_head`. Prints the split and GB per token. |
| `--trunk DIR` | Packed trunk; layer L+1 is read while layer L computes. |
| `--incremental` | Carry KV cache and recurrent state between tokens. |
| `--chat` | Terminal chat with the released template. Needs `tiktoken.model` + `tokenizer_config.json` in the model dir (copied by `iq1s_experts.py`) or `--tok DIR`. |
| `--prompt TEXT` / `--prompt-file PATH` / `--ids 1,2,3`, `--gen N` | Batch input and token count. |
| `--experts N` | Run only the N highest-weight of the 16 selected experts. Expert reads and expert CPU × N/16. **Changes the output**: measure with `tools/cap_agree.py` first. |
| `--dump-logits FILE`, `--out FILE` | Final logits (float32); JSON report (tokens, bytes per source, peak RSS). |

| Environment variable | What it does |
|---|---|
| `K3_NO_OVERLAP=1` | Serial expert I/O. Output identical; isolates the overlap in A/B timings. |
| `K3_QACT_F32=1` | Float activations in the quantised kernels (testing only). |
| `K3_IQ1S_GATHER=1` | AVX2 gather in the IQ1_S kernel. Off by default: the 10700K's Downfall microcode slows `vpgather`. |

### Tools

| Tool | Input → output |
|---|---|
| `tools/fetch_trunk.py` | Official repo URL or shard dir → `trunk.bin`/`trunk.json` (bf16) + `config.json`, tokenizer, `model-level.safetensors`. Range requests; resumable. |
| `tools/quant_trunk.py --type q3_k\|q4_0\|q8_0` | bf16 trunk → quantised trunk, byte-identical to ggml's reference quantisers. |
| `tools/gguf_types.py` | GGUF URL or file → expert types per layer + verdict. Headers only. |
| `tools/iq1s_experts.py` | K3.1 GGUF (IQ2_XXS experts) + `--hf` dir → per-layer expert files, Q8_0 `lm_head`, tokenizer copy. `--keep-going` for shard-by-shard. |
| `tools/pack_trunk.py` | A full local checkpoint → bf16 trunk (when you already have all 96 shards). |
| `tools/budget16.py` | MemAvailable, formats, drives, CPU core-seconds → RAM split, GB per token, s/token range. |
| `tools/cap_agree.py` | Your prompts → token agreement and expert bytes for `--experts N` vs all 16. |
| `make bench`, `tools/bench_decode_layers.c` | Kernel speeds; CPU seconds per decode token for this layout. |

### Repository layout

| Path | Contents |
|---|---|
| `src/core/k3_ops.c`, `k3_lowbit.inc` | All kernels: DSA/MLA attention, KDA recurrence, router, MoE, Q8_0 / Q4_0 / Q3_K / IQ1_S / IQ2_XXS / MXFP4 matmuls. |
| `src/io/` | safetensors reader; trunk streamer (pinned layers + ring + prefetch thread); O_DIRECT expert loader. |
| `src/cache/` | Expert cache with batched reads. |
| `src/model/` | Binds tensors to layers; one weight-format tag per layer. |
| `src/cli/k3_run.c` | The `k3` program: presets, RAM plan, decode loop, per-token SSD report. |
| `src/chat/`, `src/tokenizer/`, `third_party/` | Chat template, sampler, tokenizer, JSON parser. |
| `tools/` | Download, conversion, quantisation, budget, benchmark, PyTorch reference (`k3_ref.py`), real-weight verifiers. |
| `tests/` | `make test`: unit tests, ggml fixtures, tiny-model oracles, end-to-end runs through `bin/k3`. |
| `docs/GUIDE.md` | Drive options, RAM plan, measurements, quality notes, hardware settings. |

### Verification (`make test`)

- **Formats:**
  - Q3_K and IQ2_XXS decode bit-identical to ggml's decoder on ggml-quantised blocks.
  - `quant_trunk.py` byte-identical to ggml's quantisers.
- **Kernels:** within 6e-8 of a dequantised reference; scalar and AVX2 output digests identical.
- **K3.1 tiny oracle (DSA):** 20/20 tokens, logits within 1.2e-5 of PyTorch. A dense-attention control fails it, which proves the test sees DSA.
- **Full 16 GB layout through `bin/k3`:**
  - float activations match a PyTorch emulation to 2.2e-6;
  - int8 activations give the same argmax;
  - `--experts` matches its emulation, and is bit-identical at N = top-k.
- **Downloads:**
  - `fetch_trunk.py` over HTTP Range writes the same bytes as `pack_trunk.py`; `bin/k3` logits are bit-identical with either; routed-expert bytes are never requested; an interrupted run resumes to the identical file.
  - `gguf_types.py` reads types from headers locally and over HTTP.

**Not verified:**
- real K3.1 Pro weights (tensor names in the real shards and GGUFs);
- output quality of Q3_K + IQ2_XXS on the real model;
- timing on an i7-10700K.

---

## 8. Credits and license

Apache-2.0 (`LICENSE`).

- **ggml code (MIT):** the IQ1_S / IQ2_XXS tables and the Q3_K reference quantiser are copied from ggml.
- **Weights:** Kimi K3.1 Pro weights are Moonshot AI's, under the Kimi K3.1 Pro License; none are included in this repository.
