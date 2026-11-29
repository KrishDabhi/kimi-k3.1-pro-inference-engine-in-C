# kimi-k3.1-pro-in-C: setup and operation guide

This engine runs **Kimi K3.1 Pro** on a **16 GB, i7-10700K, Linux** machine with **no weight below 2 bits**.

The time per token is set by two numbers:

- **SSD time:** bytes read from SSD per token ÷ read speed.
- **CPU time:** CPU work per token ÷ cores.

The engine overlaps the two, so a token takes between the larger of them and their sum.

Everything here is verified on tiny models against PyTorch, and against ggml for every quantisation format. **Nothing has run on the real 2.8 T weights or on an i7-10700K yet.** Section 9 lists what that leaves open.

## 1. What is in the engine, and why

| Part | Files | Effect on 16 GB |
|---|---|---|
| **IQ2_XXS routed experts** (2.0625 bits/weight, ggml layout) | `k3_lowbit.inc`, `k3_lowbit_grids.h`, `k3_load.c`, `tools/iq1s_experts.py` | Meets the 2-bit floor. 8.52 MB per expert; 12.53 GB of experts read per token; 702 GB on disk. IQ1_S (1.56 bits) still loads, but is below the floor. |
| **Q3_K trunk** (3.4375 bits/weight) | `k3_lowbit.inc`, `k3_bind.c`, `k3.h` (`k3_wdt_eff`), `tools/quant_trunk.py`, `tools/k3q3k.c` | Trunk is 23.4 GB (Q4_0: 30.6 GB). The quantiser is ggml's reference C code, byte-identical. Rows not 256 wide (only KDA `f_b_proj`, 1.6 M weights per layer) are stored as Q8_0 by a fixed width rule. |
| **Q8_0 lm_head**, streamed | `k3_st.c`, `k3_bind.c`, `iq1s_experts.py --lm-head q8_0` | 2.35 GB → 1.25 GB read per token. |
| **`--preset 16gb`** | `k3_run.c` | RAM plan in section 2; streams the embedding (one 14 KB row per token) and lm_head. |
| **Trunk streaming** | `k3_trunk.c` | Pins the largest trunk layers that fit and streams the rest through 2 ring slots, reading layer L+1 while layer L computes. |
| **Expert I/O thread** | `k3_ops.c` (`k3_moe`), `k3_cache.c` | Experts are read in groups of 4 while the shared expert and the already-arrived experts compute. Bit-identical to serial reads (`K3_NO_OVERLAP=1`). |
| **DSA + latent KV cache** | `k3_ops.c`, `k3_cfg.h` | DSA is what makes it K3.1. The KV cache is 67.6 KB per position (8k context: 0.55 GB). |
| **`--experts N`** | `k3_ops.c` (`k3_router`), `k3_run.c` | Runs only the N highest-weight of the 16 selected experts. Expert reads × N/16. **Changes the output**; off by default. |
| **Startup report** | `k3_run.c` | From the actual files: GB read per token and the SSD time at 1 and 2 drives. |

## 2. Where the OS runs, and how RAM is split

**The OS runs from its own NVMe.** The model files live on separate drives (section 4). While a model runs, the OS drive is read only for the OS's own programs.

**In RAM, the OS is excluded before the engine plans anything.**

`--preset 16gb` starts from Linux's `MemAvailable`: the RAM the kernel can hand out after the kernel, services, desktop and every running program have taken theirs. That is `MemTotal − MemAvailable`, and the engine never counts it. From `MemAvailable` it then takes:

| Reserve | Size | What it is |
|---|---|---|
| OS page cache | max(1 GB, 5% of `MemAvailable`) | Left free so the OS's programs and libraries stay in RAM instead of being re-read from the OS drive |
| Scratch, index, buffers | 1.5 GB | Activations, safetensors index, I/O buffers |
| KDA state | 0.45 GB | 69 layers × 96 heads × 128 × 128 floats |
| KV cache | 0.6 GB | about 8.8k positions × 67.6 KB |
| Expert cache | 0.40 GB | 17 slots of IQ2_XXS need 0.15 GB |
| **Trunk** | **everything left** | 2 ring slots, the rest pinned (largest layers first) |

Measure your own numbers before relying on any table here:

```bash
free -h                                   # "used" = what the OS and programs take
grep MemAvailable /proc/meminfo           # in kB; this is what the engine starts from
python3 tools/budget16.py --avail-gb 14.6 --drives 2      # your measured MemAvailable in GB
```

Example splits on 16 GB. The OS figures are **assumptions**; replace them with your `free -h` output.

| Session | OS + programs | MemAvailable | OS page cache | Scratch + KDA + KV | Expert cache | Trunk pinned |
|---|---|---|---|---|---|---|
| Desktop session, nothing else open (assumed) | 3.5 GB | 12.5 GB | 1.0 GB | 2.55 GB | 0.40 GB | 8.0 GB (+ ring) |
| Headless: `sudo systemctl isolate multi-user.target` (assumed) | 1.2 GB | 14.8 GB | 1.0 GB | 2.55 GB | 0.40 GB | 10.3 GB (+ ring) |

**Swap.** The pinned trunk is ordinary memory, not `mlock`ed.

- **With swap enabled:** opening another program mid-run makes Linux write trunk pages to swap and read them back as small random reads. That is slow, and it wears whichever drive holds the swap.
- **Run with swap off:** `sudo swapoff -a` (re-enable with `sudo swapon -a`), and don't open other programs while `bin/k3` runs.
- **What happens instead with swap off:** a program that needs more RAM than is left is killed by the kernel's out-of-memory killer. That is usually `bin/k3`, the largest process; the OS itself keeps running.

## 3. Seconds per token

From `tools/budget16.py`; arithmetic, not timed on the target machine.

- **SSD read speed:** 3.2 GB/s per PCIe 3.0 NVMe.
- **CPU work:** 18.1 core-seconds per token, **measured** with `tools/bench_decode_layers.c` for this exact layout at 8,192 context, on the 2.1 GHz Xeon these patches were built on (section 8). Spread over 8 cores: 2.26 s.
- **Range in the table:** low end = SSD time fully hidden behind CPU (or vice versa); high end = SSD + CPU with no overlap.

| Layout | Trunk pinned | GB read per token | 1 drive | 2 drives (RAID0) |
|---|---|---|---|---|
| earlier: Q4_0 trunk, IQ1_S experts (below 2 bits), bf16 lm_head, desktop | 7.9 GB | 34.6 | 10.8–13.1 s | 5.4–7.7 s |
| Q4_0 trunk, IQ2_XXS experts, bf16 lm_head, desktop | 7.9 GB | 37.6 | 11.7–14.0 s | 5.9–8.1 s |
| **Q3_K trunk, IQ2_XXS experts, Q8_0 lm_head, desktop** | 8.0 GB | 29.1 | 9.1–11.4 s | 4.5–6.8 s |
| **same, headless** | 10.3 GB | 26.8 | 8.4–10.6 s | **4.2–6.5 s** |
| headless + `--experts 11` (lossy) | 10.3 GB | 22.9 | 7.2–9.2 s | 3.6–5.6 s |
| headless + `--experts 8` (lossy) | 10.3 GB | 20.5 | 6.4–8.3 s | 3.2–5.1 s |
| *32 GB RAM, headless* | 23.4 GB (all) | 13.8 | 4.3–6.6 s | 2.3–4.4 s |
| *32 GB RAM, headless, `--experts 11`* | 23.4 GB (all) | 9.9 | 3.1–5.1 s | 2.0–3.5 s |

- On 16 GB, **13.0 of the 26.8 GB read per token is trunk that did not fit in RAM**. More RAM is the only change that removes it without changing the output.
- With 32 GB and 2 drives, the CPU (about 2.0–2.3 s) becomes the limit instead of the SSD.
- **Why RAM goes to the trunk, not an expert cache.** These were measured on Kimi K3 (same 896-expert, top-16 MoE) by the project this engine is derived from:
  - **Expert cache:** 0.0% true hits at every budget up to 64 GB, because the router is trained to spread load evenly.
  - **RAM split:** at 128 GB, giving RAM to the trunk first ran 1.69× faster than giving it to the cache first.
  - **Trunk quantisation:** on 31 attention tensors, int4 weight error was 17.4% against 0.96% for int8. That is why the trunk is 3.4 bits with a scale per 16 weights, not plain 2-bit.

## 4. Drives

**Where each piece goes:**
- the OS on its NVMe;
- the model on the two 512 GB NVMe drives, striped (RAID0);
- SATA SSDs (~0.53 GB/s each) are too slow for the model.

**The rule:** at most **one** model drive may sit behind the chipset.

- **The chipset link:** on Z490 / B460 / H470 boards with a 10th-gen CPU, the M.2 slots and SATA ports are wired to the chipset. The chipset reaches the CPU over one DMI 3.0 link (about 3.9 GB/s), shared by everything behind it. One NVMe behind it gets ~3.2–3.5 GB/s, because the OS drive is nearly idle during a run; two model drives behind it share that single ~3.9 GB/s.
- **The CPU lanes:** the CPU's own 16 PCIe lanes go to the x16-size slot(s). The 10700K's built-in graphics leaves them free. A 10700**KF** needs a graphics card, which takes them.
- **Check your board manual.** Some Z490 boards have an M.2 slot wired to the CPU that only works with 11th-gen CPUs.

| Board | Model drive A | Model drive B | Read speed |
|---|---|---|---|
| Two CPU x16-size slots that run x8/x8 (many Z490) | M.2-to-PCIe x4 adapter in CPU slot 1 | adapter in CPU slot 2 | ~6.4 GB/s |
| One CPU x16 slot (B460 / H470, some Z490) | adapter in the CPU x16 slot | a chipset M.2 slot | ~6.4 GB/s |
| Both in chipset M.2 slots | chipset | chipset | ~3.5–3.9 GB/s total: no gain |

Check after installing:

```bash
lsblk -d -o NAME,TRAN,MODEL,SIZE                    # TRAN must be nvme for model drives
for d in /sys/block/nvme*; do echo "$d -> $(readlink -f $d/device | grep -o '0000:00:[0-9a-f.]*' | head -1)"; done
#   00:01.x = CPU lanes      00:1b.x / 00:1c.x / 00:1d.x = chipset
sudo lspci -vv | grep -E 'Non-Volatile|LnkSta:'     # want Speed 8GT/s, Width x4
```

Stripe the two model drives (this erases them):

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=2 --chunk=512K /dev/nvme1n1 /dev/nvme2n1
sudo mkfs.xfs /dev/md0 && sudo mkdir -p /models && sudo mount -o noatime /dev/md0 /models
echo '/dev/md0 /models xfs noatime 0 0' | sudo tee -a /etc/fstab
sudo mdadm --detail --scan | sudo tee -a /etc/mdadm/mdadm.conf && sudo update-initramfs -u
sudo fio --name=t --filename=/dev/md0 --direct=1 --rw=randread --bs=1M --iodepth=32 --runtime=30 --readonly
```

How the stripe behaves:

- Reads are O_DIRECT, 1 MiB chunks, many in flight. With a 512 KB stripe each read is split across both drives.
- RAID0 runs at about 2 × the slower drive.
- If one drive fails the array is lost. Only a re-conversion is lost; the OS is on its own drive.

| Data | Size | Location |
|---|---|---|
| Expert files, `model-level.safetensors`, `config.json` | 702 GB + 2.4 GB | `/models/k31` |
| Q3_K trunk (`trunk.bin`, `trunk.json`) | 23.4 GB | `/models/k31_trunk_q3k`. Streamed every token on 16 GB, so keep it off the OS drive |
| Swap | – | Off during runs (section 2). Never on `/models` |

The 1,024 GB array holds IQ2_XXS experts at 69% full. Q2_K experts (894 GB) would be 87% full; IQ3_XXS (1,042 GB) does not fit.

## 5. Producing the files

Order, with the download sources: [README §4](../README.md#4-download-the-model). These steps run once, before inference. They need python3 + numpy + `huggingface_hub`, not PyTorch.

```bash
# 1. trunk + config + tokenizer + embedding/lm_head from the official repo, by HTTP Range
#    (only non-expert tensors are transferred: ~114 GB of the 1.56 TB); resumable
python3 tools/fetch_trunk.py --src https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main \
        --trunk-out /models/k31_trunk_bf16 --hf-out /models/k31_hf
python3 tools/quant_trunk.py /models/k31_trunk_bf16 /models/k31_trunk_q3k --type q3_k   # 23.4 GB
rm -r /models/k31_trunk_bf16
#    tools/libk3q3k.so is built on first use (needs cc); Q3_K needs no importance matrix

# 2. experts: verify a K3.1 GGUF's expert types from its headers (a few MB per shard)
python3 tools/gguf_types.py https://huggingface.co/<user>/<repo>/resolve/main/<dir>/<file>-00001-of-000NN.gguf

# 3. download shard by shard and convert (README §4.4 has the loop); lm_head -> Q8_0
python3 tools/iq1s_experts.py --gguf /models/gguf/<dir>/<file>-00001-of-000NN.gguf \
        --hf /models/k31_hf --out /models/k31 --lm-head q8_0 --keep-going
```

**If no published GGUF has all-IQ2_XXS experts.** llama.cpp's IQ2_XXS quantiser refuses to run without an importance matrix (`GGML_ASSERT(quant_weights)`). It has to be made on a machine that holds the model:

```bash
llama-imatrix  -m k31-q8_0.gguf -f calibration.txt -o k31.imatrix
llama-quantize --imatrix k31.imatrix --tensor-type ffn_gate_exps=iq2_xxs \
    --tensor-type ffn_up_exps=iq2_xxs --tensor-type ffn_down_exps=iq2_xxs \
    k31-q8_0.gguf k31-iq2xxs.gguf Q8_0
```

Kimi K3 (not K3.1) GGUFs do not work: the weights are different.

**What `iq1s_experts.py` refuses:**
- expert tensors of any type other than IQ2_XXS / IQ1_S;
- layers whose gate, up and down types differ;
- truncated reads.

It writes each layer file atomically (`.part`, then rename). It copies `tiktoken.model` and `tokenizer_config.json` into the model dir for `--chat`.

## 6. Running

```bash
make i7-10700k                                    # Skylake ISA: AVX2/FMA/F16C, no AVX-512
sudo systemctl isolate multi-user.target          # optional: no desktop, ~2 GB more trunk pinned
sudo swapoff -a                                   # section 2
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive \
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat
```

At startup the program prints two lines:

- `16gb budget: … GB available (the OS and running programs already excluded) …`: the RAM split.
- `per token from SSD: X GB = trunk … + lm_head … + experts …`: with the SSD time at 3.2 and 6.4 GB/s.

What to read from them:

- **Measured s/token close to the SSD time:** storage is the limit.
- **Measured s/token well above it:** check CPU time (section 8).
- **`OMP_WAIT_POLICY=passive`:** threads sleep while waiting for the SSD instead of spinning at full power. Cost: thread wake-up latency, estimated (not measured) at ~15 ms per token, under 0.5% at 4 s per token.

### `--experts N` (lossy)

```bash
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat --experts 11
```

**What it does:**

1. The router still picks the top 16 experts.
2. Only the N with the highest weights run.
3. They keep the weights they had among the 16; the normalisation stays the trained one.
4. Expert reads and expert CPU time scale by N/16.

**What it costs in quality:** no published measurement exists for Kimi K3/K3.1.

- In 2026 preprints on other fine-grained MoEs, keeping 2/3 of the chosen experts kept 98.8% of benchmark scores.
- Halving them cost 0.35–0.80 points on large Qwen MoEs.
- Generation tasks (code, math) degrade first.

Measure on your own prompts before keeping it:

```bash
python3 tools/cap_agree.py /models/k31 --trunk /models/k31_trunk_q3k --prompts my_prompts.txt \
        --caps 11,8 --gen 48 -- --preset 16gb --incremental
```

## 7. Verification (`make test`, all pass)

- **Kernels** (`tests/unit/test_qblock.c`):
  - Q3_K and IQ2_XXS decode is bit-identical to ggml's `dequantize_row_q3_K` / `dequantize_row_iq2_xxs`, on blocks quantised by ggml (fixtures `tests/fixtures/q3k_ggml.bin`, `iq2xxs_ggml.bin`).
  - The kernels match a dequantised reference to 6e-8.
  - Q3_K-tagged 128-wide rows run as Q8_0.
  - Scalar build and AVX2 build: identical output digest.
- **Quantiser:** `tools/k3q3k.c` output is byte-identical to ggml's `quantize_row_q3_K_ref`. Checked against ggml on 3.7 M weights, including all-zero and tiny groups.
- **Q3_K trunk end to end** (`test_q3k_e2e.py`):
  - 17 matrix kinds are Q3_K; only `f_b_proj` is Q8_0.
  - Float activations: the engine matches a PyTorch emulation (independent numpy Q3_K decoder) to 3.6e-6.
  - Int8 activations: same argmax.
- **16 GB layout end to end** (`test_16gb_e2e.py`): IQ2_XXS experts from a GGUF, Q3_K trunk, Q8_0 lm_head, streamed mode.
  - Float activations: matches emulation to 2.2e-6.
  - Int8 activations: same argmax.
  - `--experts 1` of top-2: matches its emulation to 1.5e-6 and differs from the uncapped run.
  - `--experts` = top-k: bit-identical to no cap.
- **Also checked:** the K3.1 DSA oracle (20/20 tokens, logits within 1.2e-5), the K3 oracle, Q8_0 / Q4_0 / IQ1_S, and the dense-attention negative control.
- **Which tests need PyTorch:** the end-to-end legs use it as the independent reference. Without it they print `NOT RUN` and the C tests still run. Inference never uses Python.

## 8. CPU (i7-10700K)

### Build

The i7-10700K (Comet Lake) has the Skylake ISA: AVX2, FMA, F16C, BMI2, **no AVX-512, no VNNI**.

- `make i7-10700k` (`-march=skylake -mtune=skylake`) builds the right ISA; I checked the binary contains no `zmm` or mask-register instructions.
- On the 10700K itself, plain `make` gives the same result.

### CPU time per decode token, this layout

`tools/bench_decode_layers.c`: weights in RAM, 2 threads, on the 2.1 GHz Xeon these patches were built on (not a 10700K).

| Part | ms per token (context 512 / 8,192) |
|---|---|
| 24 DSA layers | 873 / 1,391 |
| 69 KDA layers | 2,808 |
| 92 × 16 IQ2_XXS experts | 3,273 |
| 92 × shared expert + latent down/up (Q3_K) | 1,492 |
| lm_head (Q8_0) | 71 |
| **Total** | **8.52 / 9.03 s wall = 17.0 / 18.1 core-seconds** |

- On 8 cores at this host's per-core speed that is 2.1–2.3 s per token. The 10700K at up to 4.7 GHz may be faster per core; measure it there.
- The routed experts are 36% of the CPU time, so `--experts N` cuts CPU time too.

### Kernel speed, single thread (same host)

| Kernel | Shape | Time | Weights/s |
|---|---|---|---|
| Q4_0 trunk | 4096 × 7168 | 2.44 ms | 12.0 G |
| **Q3_K trunk** | 4096 × 7168 | 4.41 ms | 6.7 G |
| IQ1_S expert | 3072 × 3584 | 2.67 ms | 4.1 G |
| **IQ2_XXS expert** | 3072 × 3584 | 1.32 ms | 8.3 G |

- **Q3_K vs Q4_0:** Q3_K costs 1.8× the CPU of Q4_0 per weight and saves 24% of the bytes. On 16 GB the bytes matter more.
- **IQ2_XXS codebook:** loaded with scalar loads, no `vpgather`, so the 10700K's Gather Data Sampling ("Downfall") microcode does not slow it.

### Measure on your machine

```bash
make bench                                                    # every kernel, your cores
gcc -O3 -march=skylake -fopenmp -ffp-contract=off -Iinclude -Iinclude/k3 \
    tools/bench_decode_layers.c build/src/core/k3_ops.o -lm -o bench_decode_layers
OMP_NUM_THREADS=8 ./bench_decode_layers 512 8192              # CPU per token on your CPU
python3 tools/budget16.py --avail-gb <MemAvailable GB> --drives 2 --cpu-core-s <measured>
sudo fio --name=t --filename=/dev/md0 --direct=1 --rw=randread --bs=1M --iodepth=32 --runtime=30 --readonly
sudo turbostat --quiet --show Busy%,Bzy_MHz,PkgWatt,PkgTmp -i 5
sudo nvme smart-log /dev/nvme1 | grep -Ei 'temperature|warning_temp_time|percentage_used'
```

If s/token is the same at `OMP_NUM_THREADS=4` and `=8`, storage is the limit: keep 4 for less heat.

### Keeping the hardware at stock

- **CPU power:** Intel's limits for the 10700K (125 W PL1, 229 W PL2, 56 s). Turn off "Multi-Core Enhancement" or "unlimited power" in the BIOS.
- **RAM:** two DIMMs (dual channel). XMP at the DIMMs' rated profile; do not tighten tREFI or tRFC.
- **NVMe:** a heatsink on every model drive. A Gen3 drive without one reaches 70 °C within minutes of sustained reads, and throttling directly slows tokens. Check `warning_temp_time` and `percentage_used` monthly.

## 9. Under testing, not done

- **Real K3.1 Pro weights:** tensor names in a real K3.1 IQ2_XXS GGUF and in the official shards (`fetch_trunk.py` and `pack_trunk.py` are tested on tiny checkpoints only), and range requests against the Hugging Face CDN (tested against a local server).
- **Quality on the real model:** Q3_K trunk (no imatrix) plus IQ2_XXS experts. On synthetic expert rows, output error was Q3_K 15–17%, IQ2_XXS 33–38%, IQ1_S 48–55%. That shows which format is better, not perplexity.
- **Timing on the 10700K and these drives:** sections 3 and 8 are arithmetic plus a CPU measurement on a different host.
- **Not built:**
  - `mlock` of the pinned trunk;
  - an IQ3_XXS trunk (needs an imatrix and ggml's grid search);
  - pinning the Q8_0 lm_head when RAM allows (saves 1.25 GB per token on 32 GB);
  - `--spec` under `--preset 16gb`: verifying k drafted tokens reads the union of their experts, about 1 + 0.98k times the expert bytes, so it is slower than plain decoding unless most drafts are accepted.
