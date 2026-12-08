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
- **`scripts/measure_hw.py` (`hw_baseline.json`):** Measured `161.65 GB/s` D2D copy (`P3`, `7001 MHz` mem clock vs `8001 MHz` max), `6.60 / 6.56 GB/s` PCIe H2D/D2H, `21.89 TFLOPS` FP16 (`4096^3`), `22.63 TFLOPS` BF16 (`4096^3`), `21.23 TFLOPS` FP16 (`8192^3`).
- **`pytest tests/test_harness.py -v`:** 4 passed in 3.73s (ceiling calculations, bench AC/loop/needle checks, 12 generated A/B configs, CLI entrypoints).
- **Live `run_queue.py` A/B Runs (Deferred / Blocked on Active GPU Lock):** `run_sub6_controls_ta.py` (`ds_maple_48.gguf` + `gemma4_48exp_sub6`) is actively occupying `5,421 / 6,141 MiB` VRAM on port 8097 with `run_qwen4_tech_agent.py` (`UD-IQ3_XXS`) queued behind `fast_download.py`. Per 0xSero Ground Rule #4 (one GPU job at a time), interleaved `ctl -> cand -> ctl` server runs were staged and validated, not executed concurrently on top of active MAPLE benchmarks.

