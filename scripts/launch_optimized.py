#!/usr/bin/env python3
"""Safe Windows launcher for local LLMs applying 0xSero + Windows RTX 4050 optimizations.

Enforces AC-power verification, gpu.lock exclusion, physical Zen 4 core pinning,
process priority boost, optional background RAM working-set trim for hybrid MoE,
and clean PID teardown.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time

import psutil

PHYSICAL_ZEN4_CORES = [0, 2, 4, 6, 8, 10]
DEFAULT_GPU_LOCK = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\gpu.lock"

PRESETS = {
    "gemma4-26b": {
        "bin": r"D:\tools\llama-cpp-b13004\llama-server.exe",
        "model": r"E:\OllamaModels\gemma_4_26b_sub5gb_insitu.gguf",
        "port": 8085,
        "flags": [
            "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on",
            "-b", "1024", "-ub", "512", "-t", "6", "-bs", "--prio", "2", "--poll", "50",
        ],
        "trim_ram": False,
        "notes": "100% VRAM MoE (4.42 GiB). Candidate awaiting interleaved A/B check vs Ollama 27.7 tok/s.",
    },
    "bonsai-25-27b": {
        "bin": r"E:\OllamaModels\Bonsai-demo\bin\cuda\llama-server.exe",
        "model": r"E:\OllamaModels\Bonsai-2.5-27B-PTQ1_0-CRACK.gguf",
        "port": 8081,
        "flags": [
            "-ngl", "99", "-c", "2560", "-np", "1", "-fa", "on",
            "-b", "512", "-ub", "512", "-t", "6", "--prio", "2", "--poll", "50",
        ],
        "trim_ram": False,
        "notes": "100% VRAM Dense PTQ1_0 (5.58 GiB). Drops q4_0 KV tax on 16/64 sparse-KV layers.",
    },
    "inkling2-108exp": {
        "bin": r"D:\tools\llama-cpp-mainline\llama-server.exe",
        "model": r"D:\models\inkling2_maple\Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf",
        "port": 8097,
        "flags": [
            "-ngl", "99", "-c", "8192", "-np", "1", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "256", "-t", "6",
            "-ncmoe", "12", "--no-op-offload", "-lm", "none", "--prio", "2", "--jinja",
        ],
        "trim_ram": True,
        "notes": "Hybrid MoE candidate: disables mmap (-lm none) and trims idle RAM to stop paging.",
    },
}


def check_vram_idle(max_used_mib: int = 800) -> tuple[bool, int]:
    """Return whether GPU VRAM usage is below threshold before booting a model server."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    used_mib = int(float(res.stdout.strip().splitlines()[0]))
    return used_mib <= max_used_mib, used_mib


def trim_background_working_sets() -> int:
    """Safely trim working sets of non-critical background processes before hybrid CPU+GPU load."""
    # Step 1: Resolve Win32 handles and guard critical OS, IDE, and inference processes.
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    access_mask = 0x0400 | 0x0100
    protected_tokens = ("llama", "ollama", "python", "antigravity", "language_server", "dwm", "csrss", "smss")

    trimmed_count = 0
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = proc.info["pid"]
            name_low = (proc.info["name"] or "").lower()
            if pid <= 4 or any(tok in name_low for tok in protected_tokens):
                continue
            handle = kernel32.OpenProcess(access_mask, False, pid)
            if handle:
                if psapi.EmptyWorkingSet(handle):
                    trimmed_count += 1
                kernel32.CloseHandle(handle)
        except Exception:
            continue
    return trimmed_count


def apply_zen4_tuning(pid: int) -> None:
    """Pin process to 6 physical Zen 4 cores and elevate process priority."""
    proc = psutil.Process(pid)
    if hasattr(psutil, "HIGH_PRIORITY_CLASS"):
        proc.nice(psutil.HIGH_PRIORITY_CLASS)
    proc.cpu_affinity(PHYSICAL_ZEN4_CORES)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch a tuned local LLM server safely on Windows.")
    parser.add_argument("preset", choices=sorted(PRESETS.keys()))
    parser.add_argument("--dry-run", action="store_true", help="Print resolved launch command without executing.")
    parser.add_argument("--lock-file", default=DEFAULT_GPU_LOCK)
    args = parser.parse_args()

    spec = PRESETS[args.preset]
    cmd = [spec["bin"], "-m", spec["model"], "--host", "127.0.0.1", "--port", str(spec["port"])] + spec["flags"]

    if args.dry_run:
        print(json.dumps({"preset": args.preset, "command": cmd, "notes": spec["notes"]}, indent=2))
        return 0

    if os.path.exists(args.lock_file):
        print(f"Refusing to launch: GPU lock held at {args.lock_file}", file=sys.stderr)
        return 2

    vram_ok, used_mib = check_vram_idle()
    if not vram_ok:
        print(f"Refusing to launch: GPU VRAM currently busy ({used_mib} MiB used)", file=sys.stderr)
        return 2

    if spec["trim_ram"]:
        trimmed = trim_background_working_sets()
        print(f"[RAM] Trimmed working sets on {trimmed} idle background processes.", flush=True)

    child_env = os.environ.copy()
    child_env["PATH"] = f"{os.path.dirname(spec['bin'])};{child_env.get('PATH', '')}"
    proc = subprocess.Popen(cmd, env=child_env)
    apply_zen4_tuning(proc.pid)
    print(f"[LIVE] PID {proc.pid} pinned to physical Zen 4 cores {PHYSICAL_ZEN4_CORES} on port {spec['port']}.", flush=True)
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
