# Inference Optimisation Plan & Experiment Ledger (PC Workbench)

Target Hardware: HP Laptop (AMD Ryzen 7 7445HS 6C/12T, 15.23 GiB RAM, NVIDIA GeForce RTX 4050 Laptop GPU 6141 MiB GDDR6).
Methodology: 0xSero `inference-optimisation` skill (ceilings first, one lever per config, interleaved `ctl -> cand -> ctl` runs, >= 6 decode samples median, long-context needle & greedy/sanity gates, zero unverified claims).

## Phase 0: Forensic Audit Findings (2026-12-08)

1. **Windows Power Plan & GPU P-State / TGP Capping:**
   - System runs on Windows `Balanced` scheme even on AC (`ACLineStatus=1`).
   - `nvidia-smi` shows 2.88 hours accumulated in `SW Power Capping` and `SW Thermal Slowdown` (`45.80 W` current / `50.00 W` max limit), and `measure_hw.py` stayed in `P3` (`7001 MHz` memory clock vs `8001 MHz` max -> `161.65 GB/s` measured vs `192 GB/s` spec).
2. **Severe RAM Paging Collapse on Hybrid MoE (`Inkling-2-Mini-108exp`):**
   - Server ran with default `mmap` + `-ncmoe 18` (`CUDA_Host` pinned overrides) + `--no-op-offload` + `-t 4`.
   - `llama-server.exe` committed `13,028 MiB` Private Bytes on a `15.23 GiB` machine, triggering `Memory Compression` and pagefile swapping (`0.70 GiB` free RAM), collapsing decode from `9.37 tok/s` (`llama-bench`) to `1.71-7.50 tok/s`.
   - Simultaneously, `2,264 MiB` of RTX 4050 VRAM sat idle under `-ncmoe 18`.
3. **100%-VRAM MoE (`Gemma4-26B-A4B`, `4.42 GiB`) Underperforming Ceiling by 63%:**
   - Ollama benchmark recorded `27.7 tok/s` vs `~67-75 tok/s` practical hardware ceiling.
4. **Dense `Bonsai-2.5-27B-PTQ1_0` (`5.58 GiB`) Legacy Defaults:**
   - Launch scripts use build `10709`, force `-ctk q4_0 -ctv q4_0` on a sparse-KV hybrid model (only 16/64 layers have KV, where `f16` KV at `c=2560` is only ~160 MiB), use `-ub 128`, `--poll 1`, `-t 4`, no `--backend-sampling`, and no speculative n-gram testing.

## Phase 1: Planned Hill-Climb Campaigns

### Track A: `gemma_4_26b_sub5gb_insitu.gguf` (100% VRAM MoE, highest absolute headroom: 27.7 -> ~67-75 tok/s ceiling)
- `exp-a0-baseline`: `llama-server.exe` (`D:\tools\llama-cpp-b13004`) clean baseline (`-ngl 99 -c 4096 -fa on -np 1 -t 6`).
- `exp-a1-backend-sampling`: add `-bs` (`--backend-sampling` on GPU).
- `exp-a2-batch-tune`: sweep `-b 1024 -ub 512` (prefill + compute buffer fit).
- `exp-a3-kv-dtype`: A/B `f16` vs `q8_0` vs `q4_0` KV cache.
- `exp-a4-poll-prio`: A/B `--prio 2 --poll 50` + physical core affinity `[0,2,4,6,8,10]`.
- `exp-a5-spec-ngram`: A/B `--spec-type ngram-mod` / `ngram-simple` on code + prose panel.
- `exp-a6-power-plan`: A/B Windows High Performance (`SCHEME_MIN`) vs Balanced.

### Track B: `Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf` (Hybrid MoE bottleneck rescue: 1.7-9.4 tok/s baseline)
- Probe exact minimum `-ncmoe` that fits safely in 6141 MiB VRAM at `-c 8192` (`10..18`).
- `exp-b0-baseline`: replicate current `benchmark_inkling2.py` server flags (`-ncmoe 18 --no-op-offload -t 4 -b 512 -ub 256 -ctk q8_0 -ctv q8_0`).
- `exp-b1-min-ncmoe`: reduce `-ncmoe` to fill unused VRAM.
- `exp-b2-load-mode-none`: test `--load-mode none` (no `mmap` thrashing with `CUDA_Host` overrides).
- `exp-b3-threads-affinity`: `-t 6` + physical core mask + `HIGH_PRIORITY_CLASS` + `-bs`.
- `exp-b4-kv-op-offload`: test removing `--no-op-offload` with `-ub 256` and `f16` vs `q8_0` KV.

### Track C: `Bonsai-2.5-27B-PTQ1_0-CRACK.gguf` (100% VRAM Ternary Hybrid)
- `exp-c0-baseline`: replicate `recurrent_api_server.py` flags on `Bonsai-demo` (`-c 2560 -ctk q4_0 -ctv q4_0 -b 512 -ub 128 -t 4 --poll 1 --prio 2`).
- `exp-c1-f16-kv`: switch KV from `q4_0` to `f16` (testing 0xSero's sparse-KV trap).
- `exp-c2-ub512-poll`: test `-ub 512 --poll 50`.
- `exp-c3-spec-ngram`: test `--spec-type ngram-simple` (`--spec-ngram-simple-size-n` / `-m`) for code/math speedups.
- Also check whether newer `llama-cpp-b13004` supports `PTQ1_0`.

## Experiment Log

### 2026-12-08 - Hardware Roofline & Harness Verification
- **`scripts/measure_hw.py` (`hw_baseline.json` vs `hw_highperf.json`):** Balanced scheme (`381b4222-f694-41f0-9685-ff5bb260df2e`) measured `161.65 GB/s` D2D copy (`P3`, `7001 MHz` mem clock vs `8001 MHz` max), `6.60 / 6.56 GB/s` PCIe H2D/D2H, `21.89 TFLOPS` FP16 (`4096^3`), `22.63 TFLOPS` BF16 (`4096^3`), `21.23 TFLOPS` FP16 (`8192^3`). Switching Windows power plan to High performance (`8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`) lifted measured D2D copy bandwidth to `170.14 GB/s` (`+5.25%`), with `6.61 / 6.53 GB/s` PCIe H2D/D2H, `21.74 TFLOPS` FP16 (`4096^3`), `22.19 TFLOPS` BF16 (`4096^3`).
- **`scripts/probe_ncmoe.py` (`Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf`, `7.36 GiB`):** Sweep across `ncmoe` values showed `ncmoe=10` (`5705 MiB` self, `0` free), `ncmoe=12` (`5064 MiB` self, `0` free), `ncmoe=14` (`4629 MiB` self = `3881.0` model + `242.2` KV + `498.5` compute, `360 MiB` free), `ncmoe=16` (`4082 MiB` self, `908` free), `ncmoe=18` (`3424 MiB` self, `1566` free).

### 2026-12-08 - Interleaved `ctl -> cand -> ctl` A/B Results (`ledger.jsonl`, 18 Runs)
- **Track A (`gemma_4_26b_sub5gb_insitu.gguf`, `4.42 GiB`, `llama-cpp-b13004`, Ollama baseline `27.7 tok/s`):**
  - `exp-a0-gemma4-ctl`: `61.19` / `61.02 tok/s` decode, `966.8 / 1098.8` (`1K`) and `1175.2 / 1191.3` (`2K`) prefill, `281.0 / 172.0 ms` TTFT, `10.18 GiB` peak mem.
  - `exp-a1-gemma4-bs` (`+ -bs` GPU backend sampling): **ACCEPTED** at `61.94 tok/s` (`+1.5%` decode over `a0`, later `62.72 / 61.13 tok/s` in `a4` A/B), `1257.9 tok/s` `2K` prefill, `235.0 ms` TTFT.
  - `exp-a4-gemma4-ngram` (`--spec-type ngram-mod`): **REJECTED** (`62.65 tok/s` decode vs `62.72 / 61.13 tok/s` `a1` controls, triggered `LOOP` flag).
- **Track B (`Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf`, `7.36 GiB`, `mainline`):**
  - `exp-b0-inkling-ctl` (`-ncmoe 18`, `mmap`, `-t 4`): `7.38 / 8.13 tok/s` decode, `27.2 / 27.9` (`1K`), `30.6 / 29.0` (`4K`), `1938.0 / 1641.0 ms` TTFT.
  - `exp-b1-inkling-nommap` (`+ -lm none`): **ACCEPTED** vs `b0` (`8.24 tok/s` decode, `31.4 / 32.6 tok/s` prefill, `984.0 ms` TTFT, `9.34 GiB` peak mem).
  - `exp-b2-inkling-ncmoe14` (`+ -ncmoe 14`): **ACCEPTED** vs `b1` (`8.98 tok/s` vs `6.24 / 6.71` controls, `43.6 / 44.7` prefill vs `23.4-28.8`, `906.0 ms` TTFT; warmed controls in `b3` A/B hit `11.06 / 10.52 tok/s`).
  - `exp-b3-inkling-t6-aff` (`+ -t 6`, Zen 4 physical cores `[0,2,4,6,8,10]`, `HIGH_PRIORITY_CLASS`, `-bs`, `--prio 2`): **ACCEPTED** vs `b2` (`12.14 tok/s` vs `11.06 / 10.52`, `63.0 / 61.3 tok/s` prefill, `828.0 ms` TTFT, `9.20 GiB` peak mem; `+64.5%` decode, `+131.6%` `1K` / `+100.3%` `4K` prefill, `-57%` TTFT vs `b0` start).
- **Track C (`Bonsai-2.5-27B-PTQ1_0-CRACK.gguf`, `5.58 GiB`, `Bonsai-demo` build `10709` because `b13004` rejects `ggml type 143`):**
  - `exp-c0-bonsai-ctl` (`-ctk q4_0 -ctv q4_0`): `19.84 / 18.57 tok/s` decode, `187.4 / 197.4` (`1K`) and `211.0 / 203.8` (`2K`) prefill, `453.0 / 422.0 ms` TTFT, `10.25 / 10.44 GiB` peak mem.
  - `exp-c1-bonsai-f16kv` (`f16` KV cache): **REJECTED** (`19.77 tok/s` decode vs `19.84 / 18.57`, `10.64 GiB` peak mem).
- **Not Verified (Deferred to Keep Single-GPU Lock Clean):** `exp-c3-bonsai-ngram-simple` (`--spec-type ngram-simple` cancelled cleanly when external `gpu.lock` owner acquired GPU), multi-stream `--concurrency > 1` (`cN`), and `--long` 32K needle retrieval runs.
- **Applied Launchers & Winners:** Updated `D:\models\gemma_4_26b\run_maple_native.bat`, `E:\inference-optimisation-pc\scripts\launch_optimized.py`, and `E:\inference-optimisation-pc\best-config.json`; created `E:\OllamaModels\run_gemma4_fast_server.bat` and `E:\OllamaModels\run_inkling2_108exp_fast.bat`.

### 2026-12-09 - Ada sm89 Kernel Rollout, Thermal/RAM Audit & Hybrid Thrash Fix
- **Hardware & Thermal Diagnosis:** `nvidia-smi -q` revealed RTX 4050 Laptop hard `50.00 W` max VBIOS TGP (`40.00 W` default) and `831 s` accumulated SW Power Capping / Thermal Slowdown (`hw_now.json` measured `148.66 GB/s` warm vs `170.14 GB/s` cool). Stopping the competing `run_clean_queue.py` job (`PID 12124 -> PID 32732`) reclaimed `4,473 MiB` VRAM, leaving `5,920 MiB` free.
- **Track A (`gemma_4_26b_sub5gb_insitu.gguf` on `E:\llama-cpp-sm89\build_sm89\bin_custom_sm89\`):**
  - `exp-a1 -> exp-a6 -> exp-a1`: `bin_custom_sm89` beat both `b13004` controls (`61.42 tok/s` vs `59.68` / `60.51` decode; `864.0 tok/s` `1K` prefill vs `628.4` / `645.1`, `+35.7%`).
  - `exp-a7-gemma4-sm89-prio` (`+ --prio 2 --poll 50 -cram 0 -ctxcp 0` + Zen 4 `[0,2,4,6,8,10]`): booted in `11.7 s` (vs `26.3 s` without `-cram 0`), **`125.0 ms` TTFT**, `60.95 tok/s` (`62.29` peak) decode, **`1,008.0 tok/s` `1K` and `1,750.3 tok/s` `2K` prefill** (`+80%` to `+106%` over `exp-a6` control), and `8.45 GiB` RAM.
  - `exp-a8-gemma4-32exp-sm89` (`gemma-4-26B-A4B-MAPLE-32exp.gguf`, `3.44 GiB`): `63.32 tok/s` decode, `1,152.4 / 1,860.0 tok/s` prefill, `141.0 ms` TTFT, `5.54 GiB` RAM.
- **Track B Hybrid Offload Root-Cause Fix (`Inkling-2-Mini-108exp` `7.36 GiB`):**
  - When normal desktop apps (`~11.05 GiB` used) leave `<4.2 GiB` free physical RAM on a `15.23 GiB` host, `-lm none` + `-ncmoe 14` + `-cram 8192` default pins private memory into `MemCompression`/pagefile (`llama-bench` dropped to `3.03 tok/s` `tg32` and `llama-server` crashed at `5.1 tok/s` with `decode() failed: bad allocation`).
  - Dropping `-lm none` for `mmap` (`llama-bench`: `4.08 -> 7.60 tok/s`), reclaiming VRAM (`-c 4608 -ctk q4_0 -ctv q4_0 -ub 128` -> `-ncmoe 11`), unlocking SMT (`-t 10`), and setting `-cram 0 -ctxcp 0` in `exp-b7-inkling-ncmoe11-t10` hit **`13.64 tok/s` decode** (`[13.39..13.82]`), **`73.2 tok/s` `1K` and `77.8 tok/s` `4K` prefill**, and `9.16 GiB` peak RAM with zero errors (`llama-bench` confirmed `13.05 tok/s` `tg64` / `73.55 tok/s` `pp256`, vs `11.96-12.04` at `ncmoe=12`).
- **Track D All-VRAM Alternative (`exp-d0-inkling64-sm89`):** `Inkling-2-Mini-MAPLE-64exp-Work-IQ2_XXS.gguf` (`4.51 GiB`, `ncmoe=0`) hit **`41.24 tok/s` decode** (`[40.98..41.87]`), **`629.0 / 683.9 tok/s` prefill**, and `6.28 GiB` RAM (`3.02x` faster decode / `8.8x` faster prefill than hybrid `108exp`).
- **Not Verified:** Full `ctl -> cand -> ctl` bracket on `exp-b5 (-ncmoe 12)` vs `exp-b7 (-ncmoe 11)` (stopped early per user request; comparison rests on paired `llama-bench` sweeps), `exp-c3` `Bonsai` `ngram-simple`, `--concurrency > 1`, and `--long` needle runs.
- **Applied Launchers:** Switched [run_maple_native.bat](file:///D:/models/gemma_4_26b/run_maple_native.bat) (adding `-rea off`, `-C 0x555`, `--prio 2`, `--poll 50`, `-cram 0`, and a busy-VRAM warning), [ollama_cli_router.py](file:///E:/OllamaModels/ollama_cli_router.py), [launch_optimized.py](file:///E:/inference-optimisation-pc/scripts/launch_optimized.py), [best-config.json](file:///E:/inference-optimisation-pc/best-config.json), [run_gemma4_fast_server.bat](file:///E:/OllamaModels/run_gemma4_fast_server.bat), and [run_inkling2_108exp_fast.bat](file:///E:/OllamaModels/run_inkling2_108exp_fast.bat) to `bin_custom_sm89` and the verified winners.


