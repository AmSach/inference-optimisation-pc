#!/usr/bin/env python3
"""Measure real GPU memory bandwidth (GB/s), PCIe H2D/D2H bandwidth, and GEMM TFLOPS.

Follows 0xSero's ceilings-first rule: measure the actual device instead of trusting
spec sheets, using large device-to-device copies and 4096^3 / 8192^3 FP16/BF16 GEMMs.
Requires PyTorch with CUDA support (`pip install torch`).
"""
import argparse
import json
import subprocess
import sys
import time


def read_gpu_telemetry() -> dict:
    """Query nvidia-smi for device name, VRAM, clocks, power, and temperature."""
    fields = [
        "name",
        "memory.total",
        "memory.used",
        "memory.free",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "clocks.sm",
        "clocks.mem",
        "pstate",
    ]
    cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
        return {"error": result.stderr.strip()}
    first_line = result.stdout.strip().splitlines()[0]
    values = [item.strip() for item in first_line.split(",")]
    return dict(zip(fields, values))


def measure_device_copy_bandwidth_gbs(torch_mod, buffer_mib: int, iterations: int) -> float:
    """Measure real device-to-device copy bandwidth in GB/s using a large contiguous tensor."""
    # Step 1: Allocate source and destination uint8 tensors sized to exceed L2 cache.
    byte_count = buffer_mib * 1024 * 1024
    source_tensor = torch_mod.empty(byte_count, dtype=torch_mod.uint8, device="cuda")
    dest_tensor = torch_mod.empty(byte_count, dtype=torch_mod.uint8, device="cuda")

    # Step 2: Warm up allocator and GPU clocks before recording CUDA events.
    for _ in range(5):
        dest_tensor.copy_(source_tensor)
    torch_mod.cuda.synchronize()

    # Step 3: Time repeated D2D copies using high-resolution CUDA events (2x bytes moved: read + write).
    start_event = torch_mod.cuda.Event(enable_timing=True)
    end_event = torch_mod.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(iterations):
        dest_tensor.copy_(source_tensor)
    end_event.record()
    torch_mod.cuda.synchronize()

    elapsed_seconds = start_event.elapsed_time(end_event) / 1000.0
    total_bytes_transferred = float(byte_count) * 2.0 * float(iterations)
    del source_tensor, dest_tensor
    torch_mod.cuda.empty_cache()
    return round(total_bytes_transferred / elapsed_seconds / 1e9, 2)


def measure_pcie_bandwidth_gbs(torch_mod, buffer_mib: int, iterations: int) -> dict:
    """Measure pinned host-to-device and device-to-host transfer bandwidth in GB/s."""
    # Step 1: Allocate pinned host memory and matching CUDA device tensor.
    byte_count = buffer_mib * 1024 * 1024
    host_tensor = torch_mod.empty(byte_count, dtype=torch_mod.uint8, pin_memory=True)
    device_tensor = torch_mod.empty(byte_count, dtype=torch_mod.uint8, device="cuda")

    for _ in range(3):
        device_tensor.copy_(host_tensor, non_blocking=False)
        host_tensor.copy_(device_tensor, non_blocking=False)
    torch_mod.cuda.synchronize()

    # Step 2: Measure Host -> Device throughput.
    h2d_start = time.perf_counter()
    for _ in range(iterations):
        device_tensor.copy_(host_tensor, non_blocking=False)
    torch_mod.cuda.synchronize()
    h2d_elapsed = time.perf_counter() - h2d_start

    # Step 3: Measure Device -> Host throughput.
    d2h_start = time.perf_counter()
    for _ in range(iterations):
        host_tensor.copy_(device_tensor, non_blocking=False)
    torch_mod.cuda.synchronize()
    d2h_elapsed = time.perf_counter() - d2h_start

    del host_tensor, device_tensor
    torch_mod.cuda.empty_cache()
    return {
        "h2d_gbs": round(float(byte_count) * iterations / h2d_elapsed / 1e9, 2),
        "d2h_gbs": round(float(byte_count) * iterations / d2h_elapsed / 1e9, 2),
    }


def measure_gemm_tflops(torch_mod, matrix_dim: int, dtype_name: str, iterations: int) -> float:
    """Measure sustained square GEMM throughput in TFLOPS at matrix_dim^3."""
    # Step 1: Map requested dtype string to PyTorch dtype and allocate square matrices.
    dtype_map = {
        "fp16": torch_mod.float16,
        "bf16": torch_mod.bfloat16,
        "fp32": torch_mod.float32,
    }
    tensor_dtype = dtype_map[dtype_name]
    left_matrix = torch_mod.randn((matrix_dim, matrix_dim), dtype=tensor_dtype, device="cuda")
    right_matrix = torch_mod.randn((matrix_dim, matrix_dim), dtype=tensor_dtype, device="cuda")

    # Step 2: Warm up tensor cores and clock boost before timing.
    for _ in range(5):
        _ = torch_mod.matmul(left_matrix, right_matrix)
    torch_mod.cuda.synchronize()

    # Step 3: Time iterations using CUDA events; matmul FLOPs = 2 * N^3.
    start_event = torch_mod.cuda.Event(enable_timing=True)
    end_event = torch_mod.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(iterations):
        _ = torch_mod.matmul(left_matrix, right_matrix)
    end_event.record()
    torch_mod.cuda.synchronize()

    elapsed_seconds = start_event.elapsed_time(end_event) / 1000.0
    total_flops = 2.0 * (float(matrix_dim) ** 3) * float(iterations)
    del left_matrix, right_matrix
    torch_mod.cuda.empty_cache()
    return round(total_flops / elapsed_seconds / 1e12, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure real GPU memory bandwidth and GEMM compute ceilings.")
    parser.add_argument("--copy-mib", type=int, default=256, help="Buffer size in MiB for D2D copy test.")
    parser.add_argument("--pcie-mib", type=int, default=128, help="Buffer size in MiB for PCIe H2D/D2H test.")
    parser.add_argument("--skip-8192", action="store_true", help="Skip 8192^3 GEMM on VRAM-constrained runs.")
    parser.add_argument("--out-json", default="", help="Optional path to save measurement JSON.")
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        print(json.dumps({"error": f"PyTorch not installed: {exc}"}))
        return 1

    if not torch.cuda.is_available():
        print(json.dumps({"error": "CUDA is not available in PyTorch."}))
        return 1

    # Step 1: Record pre-test telemetry and refuse if GPU has insufficient free VRAM.
    telemetry_before = read_gpu_telemetry()
    free_vram_mib = int(float(telemetry_before.get("memory.free", 0)))
    if free_vram_mib < (args.copy_mib * 2 + 256):
        print(json.dumps({
            "error": f"Insufficient free VRAM ({free_vram_mib} MiB) for safe bandwidth benchmark.",
            "telemetry": telemetry_before,
        }, indent=2))
        return 2

    # Step 2: Run D2D copy, PCIe H2D/D2H, and 4096^3 / 8192^3 GEMM sweeps.
    d2d_gbs = measure_device_copy_bandwidth_gbs(torch, args.copy_mib, iterations=40)
    pcie_gbs = measure_pcie_bandwidth_gbs(torch, args.pcie_mib, iterations=12)
    fp16_4096_tflops = measure_gemm_tflops(torch, 4096, "fp16", iterations=30)
    bf16_4096_tflops = measure_gemm_tflops(torch, 4096, "bf16", iterations=30)
    fp16_8192_tflops = None
    if not args.skip_8192 and free_vram_mib >= 1024:
        fp16_8192_tflops = measure_gemm_tflops(torch, 8192, "fp16", iterations=10)

    telemetry_after = read_gpu_telemetry()
    report = {
        "device_name": torch.cuda.get_device_name(0),
        "total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1),
        "d2d_copy_bandwidth_gbs": d2d_gbs,
        "pcie_bandwidth": pcie_gbs,
        "fp16_gemm_4096_tflops": fp16_4096_tflops,
        "bf16_gemm_4096_tflops": bf16_4096_tflops,
        "fp16_gemm_8192_tflops": fp16_8192_tflops,
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
    }
    output_text = json.dumps(report, indent=2)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as handle:
            handle.write(output_text + "\n")
    print(output_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
