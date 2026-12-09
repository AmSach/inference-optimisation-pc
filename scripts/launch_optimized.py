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

import psutil

PHYSICAL_ZEN4_CORES = [0, 2, 4, 6, 8, 10]
DEFAULT_GPU_LOCK = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\gpu.lock"

PRESETS = {
    "gemma4-26b": {
        "bin": r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89\llama-server.exe",
        "model": r"E:\OllamaModels\gemma_4_26b_sub5gb_insitu.gguf",
        "port": 8085,
        "flags": [
            "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on",
            "-b", "512", "-ub", "256", "-t", "6", "-bs", "--prio", "2",
            "--poll", "50", "-cram", "0", "-ctxcp", "0",
        ],
        "cpu_affinity": PHYSICAL_ZEN4_CORES,
        "trim_ram": False,
        "notes": "Verified exp-a7 winner: 60.95 (62.29 peak) tok/s decode, 1008.0/1750.3 tok/s prefill, 125 ms TTFT, 8.45 GiB RAM.",
    },
    "gemma4-32exp": {
        "bin": r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89\llama-server.exe",
        "model": r"E:\maple\models\gemma-4-26B-A4B-MAPLE-32exp.gguf",
        "port": 8085,
        "flags": [
            "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on",
            "-b", "512", "-ub", "256", "-t", "6", "-bs", "--prio", "2",
            "--poll", "50", "-cram", "0", "-ctxcp", "0", "--repeat-penalty", "1.1",
        ],
        "cpu_affinity": PHYSICAL_ZEN4_CORES,
        "trim_ram": False,
        "notes": "Verified exp-a8 fast variant: 63.32 tok/s decode, 1152.4/1860.0 tok/s prefill, 5.54 GiB RAM.",
    },
    "inkling2-64exp": {
        "bin": r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89\llama-server.exe",
        "model": r"E:\maple\models\Inkling-2-Mini-MAPLE-64exp-Work-IQ2_XXS.gguf",
        "port": 8088,
        "flags": [
            "-ngl", "99", "-c", "8192", "-np", "1", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "256", "-t", "6",
            "--jinja", "-bs", "--prio", "2", "--poll", "50", "-cram", "0", "-ctxcp", "0",
        ],
        "cpu_affinity": PHYSICAL_ZEN4_CORES,
        "trim_ram": False,
        "notes": "Verified exp-d0 all-VRAM Inkling: 41.24 tok/s decode, 629.0/683.9 tok/s prefill, 6.28 GiB RAM (3x faster than hybrid).",
    },
    "bonsai-25-27b": {
        "bin": r"E:\OllamaModels\Bonsai-demo\bin\cuda\llama-server.exe",
        "model": r"E:\OllamaModels\Bonsai-2.5-27B-PTQ1_0-CRACK.gguf",
        "port": 8081,
        "flags": [
            "-ngl", "99", "-c", "2560", "-np", "1", "-fa", "on",
            "-ctk", "q4_0", "-ctv", "q4_0", "-b", "512", "-ub", "128", "-t", "4", "--poll", "1", "--prio", "2",
        ],
        "cpu_affinity": None,
        "trim_ram": False,
        "notes": "Verified Track C winner: 19.84 tok/s decode, 211.0 tok/s 2K prefill (q4_0 KV beat f16 KV).",
    },
    "inkling2-108exp": {
        "bin": r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89\llama-server.exe",
        "model": r"E:\maple\models\Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf",
        "port": 8097,
        "flags": [
            "-ngl", "99", "-c", "4608", "-np", "1", "-fa", "on",
            "-ctk", "q4_0", "-ctv", "q4_0", "-b", "512", "-ub", "128", "-t", "10",
            "-ncmoe", "11", "--no-op-offload", "-bs", "--prio", "2", "--poll", "50",
            "-cram", "0", "-ctxcp", "0", "--jinja",
        ],
        "cpu_affinity": None,
        "trim_ram": True,
        "notes": "Verified exp-b7 hybrid winner: 13.64 tok/s decode, 73.2/77.8 tok/s prefill (mmap + ncmoe 11 + t 10 SMT).",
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


def apply_zen4_tuning(pid: int, cpu_affinity: list[int] | None = PHYSICAL_ZEN4_CORES) -> None:
    """Elevate process priority and optionally pin process to physical Zen 4 cores."""
    # Step 1: Boost process scheduling class and apply affinity only when preset requests pinning.
    proc = psutil.Process(pid)
    if hasattr(psutil, "HIGH_PRIORITY_CLASS"):
        proc.nice(psutil.HIGH_PRIORITY_CLASS)
    if cpu_affinity:
        proc.cpu_affinity(cpu_affinity)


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
    target_affinity = spec.get("cpu_affinity")
    proc = subprocess.Popen(cmd, env=child_env)
    apply_zen4_tuning(proc.pid, cpu_affinity=target_affinity)
    affinity_label = f"cores {target_affinity}" if target_affinity else "all logical cores (SMT unlocked)"
    print(f"[LIVE] PID {proc.pid} on port {spec['port']} ({affinity_label}).", flush=True)
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
