# Inference Optimisation Workbench (RTX 4050 Laptop + Windows 11)

Structured local LLM serving optimization workbench implementing 0xSero's `inference-optimisation` methodology (ceilings first, noise-controlled `ctl -> cand -> ctl` A/B runs, hardware roofline measurement, memory cap watchdog, and long-context stability gates).

## Hardware Baseline

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB GDDR6, 45.8-50 W TGP)
- **Measured Device-to-Device Bandwidth:** 161.65 GB/s (`scripts/measure_hw.py`)
- **Measured PCIe H2D / D2H:** 6.60 / 6.56 GB/s
- **Measured FP16 / BF16 GEMM (`4096^3`):** 21.89 / 22.63 TFLOPS (`8192^3` FP16: 21.23 TFLOPS)
- **Host CPU & RAM:** AMD Ryzen 7 7445HS (6C/12T), 15.23 GiB DDR5

## Structure

- `THEORY.md`: Computed theoretical ceilings for local models (`ceiling.py`).
- `PLAN.md`: Forensic findings, optimization hypotheses, and A/B ledger verdicts.
- `hw_baseline.json`: Raw measured CUDA bandwidth, PCIe transfer rates, and GEMM TFLOPS.
- `configs/`: Ceiling JSONs and A/B server experiment configs.
- `scripts/`: Cross-platform harness (`measure_hw.py`, `ceiling.py`, `bench.py`, `mem.py`, `run_queue.py`).
- `ledger.jsonl`: Append-only structured benchmark results across all runs.

## Quick Commands

```powershell
# 1. Measure real hardware ceilings
python scripts/measure_hw.py --out-json hw_baseline.json

# 2. Compute model ceilings
python scripts/ceiling.py configs/ceiling-gemma4-26b-a4b-insitu.json

# 3. Run interleaved A/B experiment (control -> candidate -> control)
python scripts/run_queue.py --reps 6 ctl cand ctl

# 4. Print ledger summary
python scripts/bench.py show ledger.jsonl
```
