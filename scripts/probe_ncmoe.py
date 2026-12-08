#!/usr/bin/env python3
"""Find the minimum safe -ncmoe (CPU-offloaded MoE layers) that fits inside 6 GB VRAM."""
import argparse
import json
import os
import re
import subprocess
import sys


def probe_single_ncmoe(
    completion_bin: str,
    model_path: str,
    ctx: int,
    ncmoe: int,
    ctk: str,
    ctv: str,
    ubatch: int,
    no_op_offload: bool,
    load_mode: str,
) -> dict:
    """Run a 1-token llama-completion load probe and parse CUDA0 + Host buffer footprints."""
    # Step 1: Assemble probe command with explicit -fit off so allocation behavior is deterministic.
    child_env = os.environ.copy()
    child_env["PATH"] = f"{os.path.dirname(completion_bin)};" + child_env.get("PATH", "")
    cmd = [
        completion_bin,
        "-m", model_path,
        "-c", str(ctx),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", ctk,
        "-ctv", ctv,
        "-b", "512",
        "-ub", str(ubatch),
        "-fit", "off",
        "-lm", load_mode,
        "-n", "1",
        "-p", "Hello",
        "--no-conversation",
        "--verbose",
    ]
    if ncmoe > 0:
        cmd.extend(["-ncmoe", str(ncmoe)])
    if no_op_offload:
        cmd.append("--no-op-offload")

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=child_env, timeout=180)
    combined_log = proc.stdout + "\n" + proc.stderr

    # Step 2: Parse VRAM breakdown emitted by llama.cpp at teardown.
    offload_match = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", combined_log)
    cuda_model_match = re.search(r"CUDA0\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", combined_log)
    kv_matches = re.findall(r"CUDA0\s+KV\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", combined_log)
    compute_match = re.search(r"sched_reserve:\s*CUDA0\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", combined_log)
    breakdown_match = re.search(r"CUDA0\s*\([^)]+\)\s*\|\s*(\d+)\s*=\s*(\d+)\s*\+\s*\(\s*(\d+)\s*=", combined_log)

    model_mib = float(cuda_model_match.group(1)) if cuda_model_match else 0.0
    kv_mib = sum(float(x) for x in kv_matches)
    compute_mib = float(compute_match.group(1)) if compute_match else 0.0
    free_mib = int(breakdown_match.group(2)) if breakdown_match else None
    self_mib = int(breakdown_match.group(3)) if breakdown_match else round(model_mib + kv_mib + compute_mib)

    return {
        "ncmoe": ncmoe,
        "rc": proc.returncode,
        "ok": proc.returncode == 0,
        "offload": offload_match.group(0) if offload_match else "unknown",
        "cuda_model_mib": round(model_mib, 1),
        "cuda_kv_mib": round(kv_mib, 1),
        "cuda_compute_mib": round(compute_mib, 1),
        "cuda_self_mib": self_mib,
        "cuda_free_mib": free_mib,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep -ncmoe to find minimum CPU offload fitting VRAM.")
    parser.add_argument("--bin", default=r"D:\tools\llama-cpp-mainline\llama-completion.exe")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--ctk", default="q8_0")
    parser.add_argument("--ctv", default="q8_0")
    parser.add_argument("--ubatch", type=int, default=256)
    parser.add_argument("--no-op-offload", action="store_true")
    parser.add_argument("--load-mode", default="none")
    parser.add_argument("--candidates", default="10,12,14,16,18")
    args = parser.parse_args()

    results = []
    for raw_val in args.candidates.split(","):
        ncmoe = int(raw_val.strip())
        row = probe_single_ncmoe(
            args.bin, args.model, args.ctx, ncmoe, args.ctk, args.ctv, args.ubatch, args.no_op_offload, args.load_mode
        )
        results.append(row)
        print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
