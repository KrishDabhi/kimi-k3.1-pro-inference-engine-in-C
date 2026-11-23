# kimi-k3.1-pro-in-C

A C inference engine for **Kimi K3.1 Pro** (2.8 T parameters, ~104 B active per token) on a **16 GB RAM, Intel i7-10700K, Linux** machine. No weight is stored below **2 bits**.

The model is far larger than RAM, so every token reads weights from SSD. A token takes between the larger and the sum of two times:

- **SSD time:** bytes read per token ÷ SSD speed
- **CPU time:** CPU work ÷ cores

The engine cuts the bytes and runs reads in parallel with compute:

- 2-bit experts
- a 3.4-bit trunk
- an 8-bit output head
- a RAM plan that pins as much trunk as fits

> **Status:** every format and code path is verified against PyTorch and ggml on tiny models (`make test`).
> **It has not yet run on the real K3.1 Pro weights or on an i7-10700K.**
> The SSD side below is arithmetic. The CPU side is measured, but on the 2.1 GHz Xeon these patches were built on.

## Runtime: one C binary, no Python

| Step | When | Needs |
|---|---|---|
| **Inference** (`bin/k3`) | on your PC, every token | The 430 KB binary. It links only libc, libm and libgomp (OpenMP). No Python, PyTorch or numpy is loaded. |
| Making the model files (`pack_trunk.py`, `quant_trunk.py`, `iq1s_experts.py`) | once, before inference | python3 + numpy (`pack_trunk.py`: standard library only). No PyTorch. |
| `make test` end-to-end legs, `tools/k3_ref.py` | only when testing the engine | PyTorch, as the independent reference the C output is compared against on tiny models. Without it those legs print `NOT RUN`. CI runs them on GitHub's servers. |

## Where the OS runs, and where RAM goes

- **On disk:** the OS runs from its own NVMe; the model sits on two other NVMe drives striped together (RAID0). See [docs/GUIDE.md §4](docs/GUIDE.md).
- **In RAM:** `--preset 16gb` starts from Linux's `MemAvailable`, which already excludes everything the OS and running programs use. From that it:
  - leaves **max(1 GB, 5%) free for the OS page cache**;
  - keeps 2.55 GB for scratch, KDA state (0.45 GB) and KV cache (0.6 GB, ~8.8k tokens);
  - keeps 0.40 GB of expert cache;
  - pins trunk layers with the rest.

| 16 GB, OS use assumed (measure yours with `free -h`) | OS + programs | Left for OS page cache | Engine reserves | Trunk pinned |
|---|---|---|---|---|
| Desktop session | 3.5 GB | 1.0 GB | 2.95 GB | 8.0 GB |
| Headless (`sudo systemctl isolate multi-user.target`) | 1.2 GB | 1.0 GB | 2.95 GB | 10.3 GB |

Run with `sudo swapoff -a` and no other programs open. The pinned trunk is not `mlock`ed, so with swap on, memory pressure would push it to swap ([GUIDE §2](docs/GUIDE.md)).

## Seconds per token on 16 GB

From `tools/budget16.py`:
- SSD: 3.2 GB/s per NVMe.
- CPU: 18.1 core-seconds per token, measured for this layout, spread over 8 cores = 2.26 s.

The range runs from fully overlapped (SSD and CPU time run at the same time) to not overlapped (one after the other).

| Setup | GB read per token | 1 NVMe | 2 NVMe RAID0 |
|---|---|---|---|
| Desktop session | 29.1 | 9.1–11.4 s | 4.5–6.8 s |
| **Headless** | 26.8 | 8.4–10.6 s | **4.2–6.5 s** |
| Headless + `--experts 11` *(changes output)* | 22.9 | 7.2–9.2 s | 3.6–5.6 s |
| Headless + `--experts 8` *(changes output)* | 20.5 | 6.4–8.3 s | 3.2–5.1 s |
| 32 GB RAM, headless | 13.8 | 4.3–6.6 s | 2.3–4.4 s |

On 16 GB, 13.0 of the 26.8 GB per token is trunk that does not fit in RAM. More RAM is the only change that removes it without changing the output.

## What is stored how

| Part | Format | Bits per weight | Read per token (16 GB, headless) | Notes |
|---|---|---|---|---|
| Routed experts (16 of 896 per layer, 92 layers) | **IQ2_XXS** (ggml layout) | 2.0625 | 12.53 GB | 8.52 MB per expert. 702 GB on disk. Copied from an imatrix GGUF, never re-quantised. |
| Trunk (attention, shared experts, dense layer, latent projections) | **Q3_K** (ggml layout) | 3.4375 | 13.0 GB streamed (10.3 GB pinned) | 23.4 GB total. KDA `f_b_proj` (128 wide) is stored as Q8_0. |
| Output head (`lm_head`) | **Q8_0** | 8.5 | 1.25 GB | Streamed in 4 MB chunks. |
| Embedding | bf16 | 16 | 14 KB | One row per token. |
| Router, norms, biases | f32 / bf16 | – | inside the trunk | Expert selection is never quantised. |

The Q8_0, Q4_0, Q3_K, IQ1_S and IQ2_XXS kernels work the same way:
- each turns activations into int8 in blocks of 32;
- each block's dot product is computed exactly as an integer;
- blocks are added in a fixed order.

As a result, the scalar build and the AVX2 build give the same bits.

## Model support

- **Kimi K3.1 Pro:**
  - 93 layers: 69 Kimi Delta Attention + 24 Gated DeepSeek Sparse Attention (DSA).
  - DSA uses a lightning indexer (32 heads × 128) to pick the top 2,048 positions.
  - KV cache is the 576-wide MLA latent plus the indexer key: 67.6 KB per position.
  - MoE: 896 experts, top-16, 2 shared, SiTU-GLU.
- **Kimi K3** (no DSA) still runs; its oracle test is part of `make test`.

## Quick start

```bash
git clone https://github.com/krish-dabhi45/kimi-k3.1-pro-in-C.git && cd kimi-k3.1-pro-in-C
make i7-10700k            # Skylake ISA (AVX2, FMA, F16C); the binary contains no AVX-512
make test                 # optional, ~5 min
```

Making the model files, once (full steps, disk space and drive setup: [docs/GUIDE.md](docs/GUIDE.md)):

```bash
python3 tools/pack_trunk.py  /data/Kimi-K3.1-Pro  /data/k31_trunk_bf16  93
python3 tools/quant_trunk.py /data/k31_trunk_bf16 /models/k31_trunk_q3k --type q3_k
python3 tools/iq1s_experts.py --gguf /scratch/k31-iq2xxs-00001-of-000NN.gguf \
        --hf /data/Kimi-K3.1-Pro --out /models/k31 --lm-head q8_0 --keep-going
```

Run:

```bash
sudo swapoff -a
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive \
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat
```

## Command line (main flags)

| Flag | What it does |
|---|---|
| `--preset 16gb` | RAM plan above. Streams the embedding and `lm_head`. Prints the split and the GB read per token at startup. |
| `--trunk DIR` | Packed trunk from `pack_trunk.py` / `quant_trunk.py`. Layer L+1 is read while layer L computes. |
| `--incremental` | Carry KV cache and recurrent state between tokens instead of recomputing the prefix. |
| `--chat` | Terminal chat with the released template. Needs `tiktoken.model` and `tokenizer_config.json` (model dir or `--tok DIR`). |
| `--prompt TEXT` / `--ids 1,2,3`, `--gen N` | Batch-mode input and token count. |
| `--experts N` | Run only the N highest-weight of the 16 selected experts. Expert reads and expert CPU × N/16. **Changes the output**: measure first with `tools/cap_agree.py`. |
| `--dump-logits FILE`, `--out FILE` | Final logits (float32) and a JSON report: tokens, bytes read per source, peak RSS. |

| Environment variable | What it does |
|---|---|
| `K3_NO_OVERLAP=1` | Serial expert I/O. Output is identical, so A/B timings isolate the overlap. |
| `K3_QACT_F32=1` | Float activations in the quantised kernels (testing only). |
| `K3_IQ1S_GATHER=1` | AVX2 gather in the IQ1_S kernel. Off by default: the 10700K's Downfall microcode slows `vpgather`. |

## Tools

| Tool | Input → output |
|---|---|
| `tools/pack_trunk.py` | Official checkpoint → `trunk.bin` + `trunk.json`: one contiguous run per layer, 4 KB aligned. |
| `tools/quant_trunk.py --type q3_k\|q4_0\|q8_0` | bf16 trunk → block-quantised trunk. Byte-identical to ggml's reference quantisers; Q3_K runs ggml's C code (`tools/k3q3k.c`) via ctypes. |
| `tools/iq1s_experts.py` | GGUF (IQ2_XXS or IQ1_S experts) + HF config → one safetensors file per layer, each expert one contiguous read. Options `--lm-head q8_0`, `--keep-going`. |
| `tools/budget16.py` | MemAvailable or RAM, formats, drives, CPU core-seconds → RAM split, GB per token, s/token range. |
| `tools/cap_agree.py` | Your prompts → token agreement and expert bytes for `--experts N` vs all 16. |
| `make bench` (`tools/bench_qkernels.c`) | Every kernel at K3.1 shapes → ms, weights/s, GB/s. |
| `tools/bench_decode_layers.c` | One decode token, every layer type, this layout → CPU seconds per token. |

## Repository layout

| Path | Contents |
|---|---|
| `src/core/k3_ops.c`, `k3_lowbit.inc` | All kernels: DSA/MLA attention, KDA recurrence, router, MoE, and the Q8_0 / Q4_0 / Q3_K / IQ1_S / IQ2_XXS / MXFP4 matmuls. |
| `src/io/` | safetensors reader; trunk streamer (pinned layers + ring + prefetch thread); O_DIRECT expert loader. |
| `src/cache/` | Expert cache with batched reads. |
| `src/model/` | Binds tensors to layers; one weight-format tag per layer. |
| `src/cli/k3_run.c` | The `k3` program: presets, RAM plan, decode loop, per-token SSD report. |
| `src/chat/`, `src/tokenizer/`, `third_party/` | Chat template, sampler, tiktoken-style tokenizer, JSON parser. |
| `tools/` | Converters, quantisers, budget, benchmarks, PyTorch reference (`k3_ref.py`) and real-weight verifiers. |
| `tests/` | `make test`: unit tests, ggml fixtures, tiny-model oracles, end-to-end runs through `bin/k3`. |

## Verification (`make test`)

- **Formats vs ggml:**
  - Q3_K and IQ2_XXS decoding is bit-identical to ggml's own decoder on blocks quantised by ggml.
  - `quant_trunk.py` output is byte-identical to ggml's quantisers.
- **Kernels:** match a dequantise-then-dot reference to 6e-8. Scalar and AVX2 builds give the same output digest.
- **K3.1 tiny oracle (DSA):** 20/20 tokens, logits within 1.2e-5 of PyTorch. A dense-attention control fails it, which proves the test sees DSA.
- **Full 16 GB layout through `bin/k3`** (IQ2_XXS experts from a GGUF, Q3_K trunk, Q8_0 `lm_head`, streamed mode):
  - float activations match a PyTorch emulation to 2.2e-6;
  - int8 activations give the same argmax;
  - `--experts` matches its emulation, and is bit-identical when N = top-k.

**Not verified:**
- real K3.1 Pro weights;
- output quality of Q3_K + IQ2_XXS on the real model;
- timing on an i7-10700K.

## Credits and license

Apache-2.0 (see `LICENSE`, `NOTICE`).

- **Engine:** derived from [FareedKhan-dev/kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) (Apache-2.0).
- **ggml code (MIT):** the IQ1_S / IQ2_XXS tables and the Q3_K reference quantiser are copied from ggml.
- **Weights:** Kimi K3.1 Pro weights are Moonshot AI's, under their own license; none are included.
