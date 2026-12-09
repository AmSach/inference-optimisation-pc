#!/usr/bin/env python3
"""Cross-platform memory footprint probe (bytes) for bench.py's MemWatch watchdog.

Usage:
    python mem.py [process_substring] [--mode total|host|vram]

On Windows WDDM, nvidia-smi does not expose per-process VRAM reliably, so
mode='total' sums total GPU VRAM in use + host RSS of matching inference processes.
"""
import argparse
import subprocess
import sys


def query_gpu_used_bytes() -> int:
    """Query total GPU VRAM currently allocated across CUDA/WDDM via nvidia-smi."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        total_mib = sum(float(line.strip()) for line in output.strip().splitlines() if line.strip())
        return int(total_mib * 1024 * 1024)
    except Exception:
        return 0


def query_process_host_bytes(process_filter: str) -> int:
    """Sum resident host memory (RSS) in bytes for processes matching process_filter."""
    try:
        import psutil
    except ImportError:
        return 0

    filter_lower = process_filter.lower()
    total_rss_bytes = 0
    # Step 1: Enumerate process names first (0.03s vs 14.5s eager memory_info across 270+ Windows processes).
    for proc in psutil.process_iter(["name"]):
        try:
            proc_name = (proc.info["name"] or "").lower()
            matched = filter_lower in proc_name
            if not matched:
                cmd_line = " ".join(proc.cmdline() or []).lower()
                matched = filter_lower in cmd_line
            if matched:
                total_rss_bytes += int(proc.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    return total_rss_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description="Print server memory footprint in bytes.")
    parser.add_argument("process_filter", nargs="?", default="llama-server", help="Substring to match target server.")
    parser.add_argument("--mode", choices=["total", "host", "vram"], default="total")
    args = parser.parse_args()

    gpu_bytes = query_gpu_used_bytes() if args.mode in ("total", "vram") else 0
    host_bytes = query_process_host_bytes(args.process_filter) if args.mode in ("total", "host") else 0
    print(gpu_bytes + host_bytes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
