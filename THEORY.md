# Theoretical Ceilings (0xSero Ceilings-First Baseline)

Measured on this machine using `scripts/measure_hw.py` (`hw_baseline.json`) while plugged into AC power:

## 1. Measured Hardware Roofline (`NVIDIA GeForce RTX 4050 Laptop GPU`)

| Hardware Metric | Measured Value | Theoretical Spec | Notes |
|---|---:|---:|---|
| Device-to-Device Memory Bandwidth (`256 MiB` copy) | **161.65 GB/s** | 192.0 GB/s | Measured in `P3` (`7001 MHz` mem clock vs `8001 MHz` max; `43.8 W` draw under `45.8 W` limit) |
| PCIe Host-to-Device / Device-to-Host | **6.60 / 6.56 GB/s** | ~16 GB/s (Gen4 x8) | Bottleneck for any CPU/CUDA_Host offloaded layers or activations |
| FP16 GEMM (`4096^3` / `8192^3`) | **21.89 / 21.23 TFLOPS** | ~24-30 TFLOPS (45 W) | 50% practical prefill compute ceiling = **10.95 TFLOPS** |
| BF16 GEMM (`4096^3`) | **22.63 TFLOPS** | - | Minimal thermal drop from `4096^3` to `8192^3` at 61 C |
| System RAM & Host CPU | **15.23 GiB DDR5 / Ryzen 7 7445HS (6C/12T)** | - | Tight host RAM triggers `Memory Compression` and pagefile thrashing when `mmap` + `CUDA_Host` (`-ncmoe`) run |

## 2. Per-Model Theoretical Ceilings (at `161.65 GB/s` & `10.95 TFLOPS` practical)

| Model | Disk Size | Architecture / KV Layers | Read Bytes / Token (100% VRAM) | Decode Ceiling (c1) | Prefill Ceiling (`4K`) | Prior Measured Baseline | Gap / Opportunity |
|---|---:|---|---:|---:|---:|---:|---|
| `Bonsai-2.5-27B-PTQ1_0-CRACK.gguf` | 5.58 GiB | `qwen35` dense hybrid (16/64 KV layers) | 5.70 GB | **27-28 tok/s** (no spec), **~38 tok/s** (spec `a=1.6`) | ~200 tok/s | 19.1 tok/s decode, 78 tok/s prefill | Remove `q4_0` KV tax on sparse-KV, raise `-ub`, test `--spec-type ngram-mod`, verify `70+` claim is impossible without spec |
| `gemma_4_26b_sub5gb_insitu.gguf` | 4.42 GiB | `gemma4` MoE (30L, 48 exp, top-8, SWA 1024) | 2.16 GB | **~67-75 tok/s** | ~1,272 tok/s | 27.7 tok/s (Ollama) | Massive **2.5x headroom** (`llama-server` CUDA graphs + `f16` KV + backend sampling + thread/batch tuning) |
| `Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf` | 7.36 GiB | `inkling2_loop` MoE (24 blk, 108 exp, top-8) | 1.48 GB (if fit; exceeds 6 GB VRAM) | 86-96 tok/s (VRAM limit); hybrid CPU/GPU capped by DDR5 | 1,709 tok/s (if VRAM) | 9.37 tok/s (`llama-bench`), 1.7-7.5 tok/s live (`-ncmoe 18`) | 2,264 MiB VRAM wasted under `-ncmoe 18`; `mmap` + `CUDA_Host` caused paging collapse; test min `-ncmoe`, `--load-mode none`, `-t 6`, `-bs` |
| `Qwen4-35B-A3B-MAPLE-160exp-UD-IQ2_XXS` | 7.33 GiB + 10.73 GiB PLE | `qwen4exp` hybrid (10/40 KV layers, 160 exp, top-8) | 2.04 GB (if fit; exceeds 6 GB VRAM) | 73-76 tok/s (VRAM limit); hybrid CPU/GPU capped by DDR5 | 1,641 tok/s (if VRAM) | ~18-22 tok/s (`128exp`) | Uses `mmap` with CPU overrides + `-t 4` + `q8_0` KV on 10/40 KV layers |
