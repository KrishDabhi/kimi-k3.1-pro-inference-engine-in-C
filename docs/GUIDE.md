# kimi-k3.1-pro-in-C: setup and operation guide

This engine runs **Kimi K3.1 Pro** on a **16 GB, i7-10700K** machine with **no weight below 2 bits**. On 16 GB the speed is set by one number: the bytes each token reads from SSD. Every change here either cuts those bytes or reads them faster.

Everything is verified on tiny models against PyTorch, and against ggml for every quantisation format. **Nothing here has run on the real 2.8 T weights yet.** Section 7 lists what that leaves open.

## 1. What the engine does for 16 GB, and why

| change | files | effect on 16 GB |
|---|---|---|
| **IQ2_XXS routed experts** (2.0625 bits/weight, ggml layout) | `k3_lowbit.inc`, `k3_lowbit_grids.h`, `k3_load.c`, `tools/iq1s_experts.py` | The 2-bit floor. 8.52 MB per expert; 12.53 GB of experts per token; 702 GB on disk. IQ1_S (1.56 bits) still loads, but is below the floor. |
| **Q3_K trunk** (3.4375 bits/weight) | `k3_lowbit.inc`, `k3_bind.c`, `k3.h` (`k3_wdt_eff`), `tools/quant_trunk.py`, `tools/k3q3k.c` | Trunk 30.6 GB (Q4_0) → 23.4 GB. The quantiser is ggml's reference code, byte-identical. Rows not 256 wide (only KDA `f_b_proj`) are stored Q8_0 by a fixed width rule. |
| **Q8_0 lm_head**, streamed | `k3_st.c`, `k3_bind.c`, `iq1s_experts.py --lm-head q8_0` | 2.35 GB → 1.25 GB read per token. |
| **`--experts N`** | `k3_ops.c` (`k3_router`), `k3_run.c` | Runs only the N highest-weight of the top-16 experts. Expert reads × N/16. **Changes the output**; off by default. |
| **Per-token SSD report** | `k3_run.c` | At startup, from the actual files: GB per token and the time floor at 1 and 2 drives. |
| **`tools/budget16.py`**, **`tools/cap_agree.py`** | tools | Plan a layout before building it; measure what `--experts N` changes on your own prompts. |
| DSA, latent KV cache, `--preset 16gb`, expert I/O overlapped with compute | `k3_ops.c`, `k3_cfg.h`, `k3_run.c`, `k3_cache.c` | DSA is what makes it K3.1; the latent cache is 67.6 KB per position (8k context: 0.55 GB); reads of experts run on an I/O thread while the shared expert computes. |

## 2. Seconds per token (arithmetic from `tools/budget16.py`, not measured)

16 GB RAM, `--preset 16gb`. "Desktop" assumes the OS keeps 3.5 GB; "headless" (no desktop session) assumes 1.2 GB, which leaves 2.2 GB more to pin trunk layers. One PCIe 3.0 NVMe sustains about 3.2 GB/s.

| layout | trunk pinned | GB read per token | 1 drive (3.2 GB/s) | 2 drives RAID0 (6.4 GB/s) |
|---|---|---|---|---|
| earlier layout: Q4_0 trunk, IQ1_S experts (below the 2-bit floor), bf16 lm_head | 8.3 GB | 34.2 | 10.7 s | 5.3 s |
| Q4_0 trunk, IQ2_XXS experts, bf16 lm_head | 8.3 GB | 37.2 | 11.6 s | 5.8 s |
| **Q3_K trunk, IQ2_XXS experts, Q8_0 lm_head** (desktop) | 8.4 GB | 28.7 | 9.0 s | 4.5 s |
| same, **headless** | 10.6 GB | 26.6 | 8.3 s | **4.2 s** |
| headless + `--experts 11` (lossy) | 10.6 GB | 22.6 | 7.1 s | 3.5 s |
| headless + `--experts 8` (lossy) | 10.6 GB | 20.3 | 6.3 s | 3.2 s |
| *32 GB RAM, same files* | 23.4 GB (all) | 13.8 | 4.3 s | 2.2 s |
| *32 GB RAM + `--experts 11`* | 23.4 GB (all) | 9.9 | 3.1 s | 1.5 s |

```bash
python3 tools/budget16.py --os-gb 1.2 --drives 2            # any row above; see --help
```

- These are SSD floors. CPU work overlaps them: the trunk ring reads layer L+1 while layer L computes, and expert reads run on an I/O thread.
- Why RAM goes to the trunk and not to an expert cache. These were measured on Kimi K3, which has the same 896-expert, top-16 MoE, by the project this engine is derived from:
  - **Expert cache:** 0.0% true hits at every budget up to 64 GB, because the router is trained to spread load evenly.
  - **RAM split:** at 128 GB, giving RAM to the trunk first ran 1.69× faster than giving it to the cache first.
  - **Trunk quantisation:** on 31 attention tensors, int4 weight-reconstruction error was 17.4% against 0.96% for int8. That is why the trunk is 3.4 bits (Q3_K) with per-16 scales and not plain 2-bit.
- On 16 GB, **the trunk that does not fit in RAM is the largest single cost**: 12.8 GB of the 26.6. More RAM removes it entirely, and is the only change that does so without changing the output.

## 3. Drives: where the files go

The two model drives only help if they do not share the chipset link.

**Check the layout first.** On Z490 with a 10th-gen CPU, every M.2 slot and SATA port hangs off the chipset. All of them share one DMI 3.0 link (about 3.9 GB/s), including the OS drive. The CPU's own 16 PCIe lanes go to the x16-size slots, and the 10700K's built-in graphics leaves them free. A 10700**KF** has no built-in graphics, so a GPU would take those lanes.

```bash
lsblk -d -o NAME,TRAN,MODEL,SIZE                    # TRAN: nvme or sata (SATA ~0.53 GB/s: do not use)
for d in /sys/block/nvme*; do echo "$d -> $(readlink -f $d/device | grep -o '0000:00:[0-9a-f.]*' | head -1)"; done
#   00:01.x = CPU lanes      00:1b.x / 00:1c.x / 00:1d.x = chipset (shares DMI with the OS drive)
sudo lspci -vv | grep -E 'Non-Volatile|LnkSta:'     # want Speed 8GT/s, Width x4 on each model drive
```

**Recommended layout:**

- OS on the existing NVMe.
- The two 512 GB NVMe drives on M.2-to-PCIe x4 adapter cards, one in each CPU-wired x16-size slot (x8/x8).
- The two model drives striped (RAID0):

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=2 --chunk=512K /dev/nvme1n1 /dev/nvme2n1
sudo mkfs.xfs /dev/md0 && sudo mkdir -p /models && sudo mount -o noatime /dev/md0 /models
echo '/dev/md0 /models xfs noatime 0 0' | sudo tee -a /etc/fstab
sudo mdadm --detail --scan | sudo tee -a /etc/mdadm/mdadm.conf && sudo update-initramfs -u
sudo fio --name=t --filename=/dev/md0 --direct=1 --rw=randread --bs=1M --iodepth=32 --runtime=30 --readonly
```

Why RAID0 needs no engine change:

- Expert and trunk reads are O_DIRECT, 1 MiB chunks, many in flight.
- With a 512 KB stripe, each 1 MiB read is split across both drives, so both work on every layer.
- RAID0 loses everything if one drive fails. Here that costs only a re-conversion, because the OS and your files are on the other drive.

| data | size | location |
|---|---|---|
| expert files (`experts-layer*.safetensors`), `model-level.safetensors`, `config.json` | 702 GB + 2.4 GB | `/models/k31` |
| Q3_K trunk (`trunk.bin`, `trunk.json`) | 23.4 GB | `/models/k31_trunk_q3k` (16 GB: re-read every token, keep it off the OS drive) |
| swap | – | never on `/models`; swap writes wear the drives far more than reads |

The 1,024 GB array holds IQ2_XXS experts at 69% full. Q2_K experts (894 GB) would be 87% full; IQ3_XXS (1,042 GB) does not fit.

## 4. Producing the files

```bash
# 1. trunk: pack the non-expert tensors per layer from the official checkpoint, then Q3_K
python3 tools/pack_trunk.py  /data/Kimi-K3.1-Pro  /data/k31_trunk_bf16  93
python3 tools/quant_trunk.py /data/k31_trunk_bf16 /models/k31_trunk_q3k --type q3_k
#    builds tools/libk3q3k.so on first use (needs cc); Q3_K needs no importance matrix

# 2. experts: a K3.1 GGUF whose routed experts are IQ2_XXS. llama.cpp's IQ2_XXS quantiser
#    refuses to run without an importance matrix (GGML_ASSERT(quant_weights)), so use a
#    published imatrix IQ2_XXS K3.1 file, or make one where the model fits:
#      llama-imatrix  -m k31-q8_0.gguf -f calibration.txt -o k31.imatrix
#      llama-quantize --imatrix k31.imatrix --tensor-type ffn_gate_exps=iq2_xxs \
#          --tensor-type ffn_up_exps=iq2_xxs --tensor-type ffn_down_exps=iq2_xxs \
#          k31-q8_0.gguf k31-iq2xxs.gguf Q8_0
#    Kimi K3 (not K3.1) GGUFs do not work: different weights.

# 3. lay the experts out for the engine (one read per expert) and quantise lm_head to Q8_0.
#    The GGUF (~715 GB) and the output (702 GB) do not fit on 1 TB together: fetch a few
#    GGUF shards, convert, delete them, repeat. --keep-going skips layers that are not in
#    the shards present yet or are already converted; each layer file is written
#    atomically (.part, then rename).
python3 tools/iq1s_experts.py --gguf /scratch/k31-iq2xxs-00001-of-000NN.gguf \
        --hf /data/Kimi-K3.1-Pro --out /models/k31 --lm-head q8_0 --keep-going
```

- `iq1s_experts.py` copies the GGUF's IQ2_XXS bytes and never re-quantises.
- It refuses expert tensors of any other type except IQ1_S.
- It refuses layers whose gate, up and down types differ.

## 5. Running

```bash
make i7-10700k                                    # Skylake ISA: AVX2/FMA/F16C, no AVX-512
sudo systemctl isolate multi-user.target          # optional: headless frees ~2 GB for pinning
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive \
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat
```

The run prints `per token from SSD: X GB = trunk ... + lm_head ... + experts ...` and the floor at 3.2 and 6.4 GB/s.

- If measured seconds per token are close to the floor, storage is the limit.
- If they are well above it, measure the CPU (section 8).
- `OMP_WAIT_POLICY=passive` keeps idle threads asleep while they wait for the SSD, instead of spinning at full power. It costs under 0.2% of time per token.

### `--experts N` (lossy)

```bash
./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --incremental --chat --experts 11
```

**What it does:**

1. The router still picks the top 16 experts.
2. Only the N with the highest weights run.
3. They keep the weights they had among the 16; the normalisation stays the trained one.
4. Expert reads scale by N/16.

**What it costs in quality:** no published measurement exists for Kimi K3/K3.1.

- On other fine-grained MoEs, keeping about 2/3 of the chosen experts (11 of 16) kept about 99% of benchmark scores.
- Halving them cost under 1 point on large Qwen MoEs.
- Generation tasks (code, math) degrade first.

Measure on your own prompts before keeping it:

```bash
python3 tools/cap_agree.py /models/k31 --trunk /models/k31_trunk_q3k --prompts my_prompts.txt \
        --caps 11,8 --gen 48 -- --preset 16gb --incremental
```

## 6. Verification (`make test`, all pass)

- **Kernels** (`tests/unit/test_qblock.c`):
  - Q3_K and IQ2_XXS decode is bit-identical to ggml's `dequantize_row_q3_K` / `dequantize_row_iq2_xxs`, on blocks quantised by ggml (fixtures `tests/fixtures/q3k_ggml.bin`, `iq2xxs_ggml.bin`).
  - The kernels match a dequantised reference to 6e-8.
  - Q3_K-tagged 128-wide rows run as Q8_0.
  - Scalar build and AVX2 build: identical output digest.
- **Quantiser:** `tools/k3q3k.c` output is byte-identical to ggml's `quantize_row_q3_K_ref`. Checked against `ggml-quants.c` on 3.7M weights with all-zero and tiny groups.
- **Q3_K trunk end to end** (`test_q3k_e2e.py`):
  - 17 matrix kinds are Q3_K and only `f_b_proj` is Q8_0.
  - Float activations: the engine matches a PyTorch emulation (independent numpy Q3_K decoder) to 3.6e-6.
  - Int8 activations: same argmax.
- **16 GB layout end to end** (`test_16gb_e2e.py`): IQ2_XXS experts from a GGUF, Q3_K trunk, Q8_0 lm_head, `--ultra-low-memory`.
  - Float activations: matches emulation to 2.2e-6.
  - Int8 activations: same argmax.
  - `--experts 1` of top-2: matches an emulation that drops the lower-weight expert, to 1.5e-6, and differs from the uncapped run.
  - `--experts` equal to top-k: bit-identical to no cap.
- **Still passing:** the K3.1 DSA oracle, the K3 oracle, the Q8_0 / Q4_0 / IQ1_S paths and the DSA negative control.

## 7. Not verified, not done

- **Real K3.1 Pro weights:** tensor names in a real K3.1 IQ2_XXS GGUF, `pack_trunk.py` on the K3.1 shard layout.
- **Quality on the real model:** Q3_K trunk (no imatrix) plus IQ2_XXS experts. On synthetic expert rows, output error was Q3_K 15–17%, IQ2_XXS 33–38%, IQ1_S 48–55%. That shows which format is better, not perplexity.
- **Speed on the 10700K and the drives:** everything in section 2 is arithmetic.
- **Not built:**
  - an IQ3_XXS trunk: needs an imatrix and ggml's grid search;
  - pinning the Q8_0 lm_head when RAM allows (saves 1.25 GB per token on 32 GB);
  - `--spec` under `--ultra-low-memory`: verifying k drafts loads the union of their experts, about 1 + 0.98k times the bytes, so it is slower than serial decode unless most drafts are accepted.

## 8. i7-10700K: build, CPU work per token, tuning

### Build

The i7-10700K (Comet Lake) has the Skylake ISA: AVX2, FMA, F16C, BMI2, **no AVX-512, no VNNI**.

- `make i7-10700k` (`-march=skylake -mtune=skylake`) builds the right ISA.
- On the 10700K itself, plain `make` gives the same result.
- `make i7-10700k` matters when building on a newer machine: a `-march=native` binary from an AVX-512 host can crash with an illegal instruction on a 10700K.

### Kernel speed, single thread

Measured on the 2.1 GHz build host (not a 10700K), best of 15 runs, Skylake codegen:

| kernel | shape | time | weights/s |
|---|---|---|---|
| Q4_0 trunk | 4096 × 7168 | 2.44 ms | 12.0 G |
| **Q3_K trunk** | 4096 × 7168 | 4.41 ms | 6.7 G |
| IQ1_S expert | 3072 × 3584 | 2.67 ms | 4.1 G |
| **IQ2_XXS expert** | 3072 × 3584 | 1.32 ms | 8.3 G |

- **Per token, CPU only:** the Q3_K trunk (54.4 B weights) plus 16 × 92 IQ2_XXS experts (48.6 B) is about 14 core-seconds at this host's speed. On 8 cores that is about 1.8 s, below the 4.2 s SSD floor of the 2-drive 16 GB layout.
- **Q3_K vs Q4_0:** Q3_K costs 1.8× more CPU than Q4_0 per weight and saves 24% of the bytes. On 16 GB the bytes win.
- **IQ2_XXS codebook:** loaded with four scalar loads, no `vpgather`, so the Gather Data Sampling ("Downfall") microcode on the 10700K does not slow it.

### Measure on the 10700K

```bash
sudo fio --name=t --filename=/dev/md0 --direct=1 --rw=randread --bs=1M --iodepth=32 --runtime=30 --readonly
OMP_NUM_THREADS=8  ./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --ids 1,2,3 --gen 8
OMP_NUM_THREADS=4  ./bin/k3 /models/k31 --trunk /models/k31_trunk_q3k --preset 16gb --ids 1,2,3 --gen 8
#   same s/token at 4 and 8 threads -> storage-bound: keep 4 (less heat, same speed)
sudo turbostat --quiet --show Busy%,Bzy_MHz,PkgWatt,PkgTmp -i 5
sudo nvme smart-log /dev/nvme1 | grep -Ei 'temperature|warning_temp_time|percentage_used'
```

### Hardware rules that keep the machine at stock

- **CPU power:** keep Intel's limits for the 10700K (125 W PL1, 229 W PL2, 56 s). Turn off "Multi-Core Enhancement" or "unlimited power" in the BIOS. Decode is storage-bound, so this costs no speed.
- **RAM:** two DIMMs (dual channel). XMP at the DIMMs' rated profile is fine; do not tighten tREFI or tRFC.
- **NVMe:** a heatsink on every model drive. A Gen3 drive without one reaches 70 °C in minutes of sustained reads, and throttling shows up directly as slower tokens. Check `warning_temp_time` and `percentage_used` monthly.
