# Changelog

## 3.1.0 (2026-11-23): Kimi K3.1 Pro on 16 GB, nothing below 2 bits

The first release under this name. Derived from kimi-k3-in-c 2.0.0 (Kimi K3, bf16 trunk, MXFP4 experts).

### Model

- **Kimi K3.1 Pro:**
  - DeepSeek Sparse Attention on the 24 full-attention layers (lightning indexer, top-2048, biased LayerNorm key).
  - `dsa_config` is parsed and validated.
- **Absorbed MLA over a latent KV cache:** 67.6 KB per position, down from 2.37 MB.

### Bytes per token (what sets speed on 16 GB)

- **Routed experts:** IQ2_XXS, 2.0625 bits, 8.52 MB per expert (was MXFP4, 17.55 MB).
- **Trunk:** Q3_K, 3.4375 bits, 23.4 GB (was bf16, 108.8 GB). The quantiser is byte-identical to ggml's.
- **lm_head:** Q8_0, 1.25 GB per token (was bf16, 2.35 GB).
- Q8_0 / Q4_0 trunks and IQ1_S experts remain supported.

### Runtime

- **`--preset 16gb`:**
  - Starts from `MemAvailable`, so the OS and running programs are excluded.
  - Leaves max(1 GB, 5%) of it free for the OS page cache.
  - Reserves 2.55 GB for scratch, KDA state and KV cache.
  - Keeps a minimal expert cache.
  - Pins trunk layers with all remaining RAM.
  - Streams the embedding and lm_head.
- **Expert reads overlapped with compute:** groups of 4 on an I/O thread; bit-identical to serial.
- **`--experts N`:** runs the N highest-weight of the selected experts. Lossy; off by default.
- **Startup report:** GB read per token from SSD, and the time floor at 1 and 2 drives.

### CPU (i7-10700K)

- **`make i7-10700k`:** Skylake ISA, never emits AVX-512.
- **Q8_0 / Q4_0:** 4-row tiles, 1.36–1.60× faster.
- **Q3_K and IQ2_XXS kernels:** integer-exact.
- **DSA dot products:** fixed-order 16-lane form.
- **No gather instructions in default paths:** the 10700K's Downfall mitigation slows them.

### Tools

- `quant_trunk.py --type q3_k`
- `iq1s_experts.py` (IQ2_XXS, `--lm-head q8_0`, `--keep-going`)
- `budget16.py`: RAM split, GB per token, s/token range (SSD and measured CPU)
- `bench_decode_layers.c`: CPU time of one decode token in this layout (18.1 core-seconds at 8,192 context, 2.1 GHz Xeon)
- `cap_agree.py`
- `make bench`

### Tests

- ggml fixtures for every block format.
- Scalar == AVX2 digest.
- K3.1 tiny oracle with a dense-attention negative control.
- End-to-end runs of the full 16 GB layout through `bin/k3`.

### Removed from the upstream tree

- Kimi K3 documentation, images and the K3 technical report.
- Jetson results.
- CMake build, examples, scripts and benchmark harnesses tied to the K3 checkpoint.
