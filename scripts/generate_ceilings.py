#!/usr/bin/env python3
"""Generate 0xSero ceiling JSON configs for all local models using measured RTX 4050 specs."""
import json
import os
import subprocess
import sys


def main() -> int:
    workbench_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hw_path = os.path.join(workbench_dir, "hw_baseline.json")
    hw = json.load(open(hw_path, encoding="utf-8"))
    bandwidth_gbs = float(hw["d2d_copy_bandwidth_gbs"])
    peak_tflops = float(hw["fp16_gemm_4096_tflops"])

    # Step 1: Define verified GGUF byte-footprint profiles from local tensor inspection.
    models = {
        "ceiling-bonsai25-27b-ptq1.json": {
            "bandwidth_gbs": bandwidth_gbs,
            "peak_tflops": peak_tflops,
            "mfu": 0.5,
            "dense_gb": 5.426,
            "experts_gb": 0.0,
            "top_k": 0,
            "n_experts": 0,
            "lm_head_gb": 0.278,
            "active_params_b": 27.0,
            "attn_layers": 16,
            "attn_heads": 24,
            "head_dim": 256,
            "kv_bytes_per_token": 16 * 2 * 4 * 256 * 2,
            "spec": [
                {"drafts": 0, "accept": 1.0},
                {"drafts": 3, "accept": 1.6},
            ],
            "contexts": [2048, 4096, 8192],
            "concurrency": [1],
        },
        "ceiling-gemma4-26b-a4b-insitu.json": {
            "bandwidth_gbs": bandwidth_gbs,
            "peak_tflops": peak_tflops,
            "mfu": 0.5,
            "dense_gb": 1.225,
            "experts_gb": 3.090,
            "top_k": 8,
            "n_experts": 48,
            "lm_head_gb": 0.415,
            "active_params_b": 3.8,
            "attn_layers": 30,
            "attn_heads": 16,
            "head_dim": 256,
            "kv_bytes_per_token": 30 * 2 * 4 * 256 * 2,
            "spec": [
                {"drafts": 0, "accept": 1.0},
                {"drafts": 3, "accept": 1.8},
            ],
            "contexts": [2048, 4096, 8192],
            "concurrency": [1, 2],
        },
        "ceiling-inkling2-108exp-q2kxl.json": {
            "bandwidth_gbs": bandwidth_gbs,
            "peak_tflops": peak_tflops,
            "mfu": 0.5,
            "dense_gb": 0.727,
            "experts_gb": 6.656,
            "top_k": 8,
            "n_experts": 108,
            "lm_head_gb": 0.261,
            "active_params_b": 2.8,
            "attn_layers": 24,
            "attn_heads": 16,
            "head_dim": 128,
            "kv_bytes_per_token": 24 * 2 * 4 * 128 * 2,
            "spec": [
                {"drafts": 0, "accept": 1.0},
            ],
            "contexts": [4096, 8192],
            "concurrency": [1],
        },
        "ceiling-qwen4-160exp-iq2xxs.json": {
            "bandwidth_gbs": bandwidth_gbs,
            "peak_tflops": peak_tflops,
            "mfu": 0.5,
            "dense_gb": 1.400,
            "experts_gb": 5.820,
            "top_k": 8,
            "n_experts": 160,
            "lm_head_gb": 0.350,
            "active_params_b": 3.0,
            "attn_layers": 10,
            "attn_heads": 16,
            "head_dim": 256,
            "kv_bytes_per_token": 10 * 2 * 2 * 256 * 2,
            "spec": [
                {"drafts": 0, "accept": 1.0},
            ],
            "contexts": [4096, 8192],
            "concurrency": [1],
        },
    }

    # Step 2: Persist ceiling JSONs and invoke ceiling.py for exact computed tables.
    configs_dir = os.path.join(workbench_dir, "configs")
    ceiling_script = os.path.join(workbench_dir, "scripts", "ceiling.py")
    for filename, payload in models.items():
        cfg_path = os.path.join(configs_dir, filename)
        with open(cfg_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"=== {filename} ===")
        proc = subprocess.run([sys.executable, ceiling_script, cfg_path], capture_output=True, text=True)
        print(proc.stdout)
        if proc.stderr:
            print("STDERR:", proc.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
