# kimi-k3.1-pro-in-C

A C inference engine for **Kimi K3.1 Pro** (2.8 T parameters, ~104 B active per token) on a **16 GB RAM, Intel i7-10700K, Linux** machine. No weight is stored below **2 bits**.

The model is far larger than RAM, so every token streams weights from SSD. Speed is set by one number: **bytes read from SSD per token**. This engine cuts that number and reads it in parallel with compute:

- 2-bit experts
- a 3.4-bit trunk
- an 8-bit output head
- a RAM plan that pins as much trunk as fits
- reads overlapped with compute

> **Status:** every format and code path is verified against PyTorch and ggml on tiny models (`make test`). **It has not yet run on the real K3.1 Pro weights**, and every speed below is arithmetic from bytes per token and SSD bandwidth, not a measurement.

## Expected speed on 16 GB

From `tools/budget16.py`; the engine prints the same figure from your real files at startup.

| Setup | GB read per token | 1 NVMe (3.2 GB/s) | 2 NVMe RAID0 (6.4 GB/s) |
|---|---|---|---|
| Desktop session running | 28.7 | 9.0 s | 4.5 s |
| Headless (`systemctl isolate multi-user.target`) | 26.6 | 8.3 s | **4.2 s** |
| Headless + `--experts 11` *(changes output)* | 22.6 | 7.1 s | 3.5 s |
| Headless + `--experts 8` *(changes output)* | 20.3 | 6.3 s | 3.2 s |
| 32 GB RAM, same files | 13.8 | 4.3 s | 2.2 s |

On 16 GB the trunk does not fit in RAM. 12.8 GB of the 26.6 GB is trunk re-read every token, and only more RAM removes it without changing the output.

## What is stored how

| Part | Format | Bits per weight | Read per token (16 GB) | Notes |
|---|---|---|---|---|
| Routed experts (16 of 896 per layer, 92 layers) | **IQ2_XXS** (ggml layout) | 2.0625 | 12.53 GB | 8.52 MB per expert; 702 GB on disk; copied from an imatrix GGUF, never re-quantised |
| Trunk (attention, shared experts, dense layer, latent projections) | **Q3_K** (ggml layout) | 3.4375 | 12.8 GB streamed + 10.6 GB pinned | 23.4 GB in total. KDA `f_b_proj` (128 wide) is stored as Q8_0 |
| Output head (`lm_head`) | **Q8_0** | 8.5 | 1.25 GB | streamed in 4 MB chunks |
| Embedding | bf16 | 16 | 14 KB | one row per token |
| Router, norms, biases | f32 / bf16 | – | in the trunk | expert selection is never quantised |

Every kernel quantises activations to int8 per 32 values, sums each block as an exact integer, and adds the blocks in a fixed order. As a result, the scalar build and the AVX2 build produce the same bits.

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
make i7-10700k            # Skylake ISA (AVX2, FMA, F16C); never emits AVX-512
make test                 # optional, ~5 min; see "What needs Python" below
```

### What needs Python (and what does not)

| Step | Runs | Needs |
|---|---|---|
| **Inference** (`bin/k3`) | on your PC, every token | **Nothing but the 430 KB C binary**: links only libc, libm, libgomp (OpenMP). No Python, no PyTorch, no numpy is loaded; all RAM goes to the model plan in `--preset 16gb` |
| Making the model files (`pack_trunk.py`, `quant_trunk.py`, `iq1s_experts.py`) | once, offline | python3 + numpy (`pack_trunk.py`: standard library only). No PyTorch |
| `make test` end-to-end legs, `tools/k3_ref.py` | only when testing the engine | PyTorch: it is the independent reference the C output is compared against, on tiny models of a few MB. Without it those legs print `NOT RUN` and the C-only tests still run. CI runs them on GitHub's servers, not on your PC |

Producing the model files: full steps, disk space and drive layout are in [docs/GUIDE.md](docs/GUIDE.md).

```bash
# 1. trunk: pack the non-expert tensors per layer from the official checkpoint, then Q3_K
python3 tools/pack_trunk.py  /data/Kimi-K3.1-Pro  /data/k31_trunk_bf16  93
python3 tools/quant_trunk.py /data/k31_trunk_bf16 /models/k31_trunk_q3k --type q3_k

# 2. experts + Q8_0 lm_head, from a K3.1 GGUF whose experts are IQ2_XXS (shard by shard)
python3 tools/iq1s_experts.py --gguf /scratch/k31-iq2xxs-00001-of-000NN.gguf \
        --hf /data/Kimi-K3.1-Pro --out /models/k31 --lm-head q8_0 --keep-going
```

Run:

```bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive \
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat
```

## Command line (main flags)

| Flag | What it does |
|---|---|
| `--preset 16gb` | Reads `MemAvailable` and reserves 2.55 GB + 5% for scratch, KDA state and KV cache. Keeps a 0.40 GB expert cache and pins trunk layers (largest first) with the rest. Streams the embedding and `lm_head`. |
| `--trunk DIR` | Packed trunk from `pack_trunk.py` / `quant_trunk.py`; layer L+1 is read while layer L computes |
| `--incremental` | Carry KV and KDA state between tokens instead of recomputing the prefix |
| `--chat` | Interactive chat with the released chat template (needs the tokenizer files in the model dir) |
| `--prompt TEXT` / `--ids 1,2,3`, `--gen N` | Batch mode input and number of tokens |
| `--experts N` | Run only the N highest-weight of the 16 selected experts. Expert reads × N/16. **Changes the output**; measure first with `tools/cap_agree.py` |
| `--dump-logits FILE`, `--out FILE` | Final logits (float32) and a JSON report (tokens, bytes read per source, peak RSS) |

| Environment variable | What it does |
|---|---|
| `K3_NO_OVERLAP=1` | Serial expert I/O. Output is identical, so A/B timings isolate the overlap |
| `K3_QACT_F32=1` | Float activations in the quantised kernels (testing only) |
| `K3_IQ1S_GATHER=1` | AVX2 gather in the IQ1_S kernel. Off by default: the 10700K's Downfall microcode slows `vpgather` |

## Tools

| Tool | Input → output |
|---|---|
| `tools/pack_trunk.py` | Official checkpoint → `trunk.bin` + `trunk.json`, one contiguous run per layer, 4 KB aligned |
| `tools/quant_trunk.py --type q3_k\|q4_0\|q8_0` | bf16 trunk → block-quantised trunk. Byte-identical to ggml's reference quantisers; Q3_K runs ggml's C code (`tools/k3q3k.c`) through ctypes |
| `tools/iq1s_experts.py` | GGUF (IQ2_XXS or IQ1_S experts) + HF config → one safetensors file per layer, each expert one contiguous read. `--lm-head q8_0`, `--keep-going` |
| `tools/budget16.py` | RAM, formats, drives → GB per token and s/token |
| `tools/cap_agree.py` | Your prompts → token agreement and expert bytes for `--experts N` vs all 16 |
| `make bench` (`tools/bench_qkernels.c`) | Every kernel at K3.1 shapes → ms, weights/s, GB/s |

## Repository layout

| Path | Contents |
|---|---|
| `src/core/k3_ops.c`, `k3_lowbit.inc` | All kernels: DSA / MLA attention, KDA recurrence, router, MoE, Q8_0 / Q4_0 / Q3_K / IQ1_S / IQ2_XXS / MXFP4 matmuls |
| `src/io/` | safetensors reader, packed-trunk streamer (pin + ring + prefetch thread), expert loader (O_DIRECT) |
| `src/cache/` | Expert cache with batched reads |
| `src/model/` | Binds tensors to layers; one weight-format tag per layer |
| `src/cli/k3_run.c` | The `k3` program: presets, memory plan, decode loop, per-token SSD report |
| `src/chat/`, `src/tokenizer/`, `third_party/` | Chat template, sampler, tiktoken-style tokenizer, JSON parser |
| `tools/` | Converters, quantisers, budget and verification tools, PyTorch reference (`k3_ref.py`) |
| `tests/` | `make test`: unit tests, ggml fixtures, tiny-model oracles, end-to-end runs through `bin/k3` |

## Verification (`make test`)

- **Formats vs ggml:**
  - Q3_K and IQ2_XXS decoding is bit-identical to ggml's own decoder on blocks quantised by ggml.
  - `quant_trunk.py` output is byte-identical to ggml's quantisers.
- **Kernels:** match a dequantise-then-dot reference to 6e-8; scalar and AVX2 builds give the same output digest.
- **K3.1 tiny oracle (DSA):** 20/20 tokens; logits within 1.2e-5 of PyTorch. A dense-attention control fails it, which proves the fixture sees DSA.
- **Full 16 GB layout through `bin/k3`** (IQ2_XXS experts from a GGUF, Q3_K trunk, Q8_0 `lm_head`, streamed mode):
  - float activations match a PyTorch emulation to 2.2e-6;
  - int8 activations give the same argmax;
  - `--experts` matches its emulation, and is bit-identical when N = top-k.

**Not verified:**
- real K3.1 Pro weights;
- output quality of Q3_K + IQ2_XXS on the real model;
- speed on an i7-10700K.

## Credits and license

Apache-2.0 (see `LICENSE`, `NOTICE`).

- **Engine:** derived from [FareedKhan-dev/kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) (Apache-2.0).
- **ggml code (MIT):** the IQ1_S / IQ2_XXS tables and the Q3_K reference quantiser are copied from ggml.
- **Weights:** Kimi K3.1 Pro weights are Moonshot AI's, under their own license; none are included.
