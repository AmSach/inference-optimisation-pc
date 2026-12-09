#!/usr/bin/env python3
"""Check PC readiness before running an inference benchmark or hill-climb."""
import ctypes
import json
import os
import subprocess
import sys

import psutil


def check_ac_power() -> dict:
    """Read Windows AC line status and battery percentage."""
    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    status = SystemPowerStatus()
    ok = bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)))
    return {
        "ok": ok,
        "on_ac": status.ACLineStatus == 1,
        "battery_pct": int(status.BatteryLifePercent),
        "battery_saver": status.SystemStatusFlag == 1,
    }


def check_power_plan() -> str:
    """Query active Windows power scheme."""
    res = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5)
    return res.stdout.strip()


def check_gpu_state() -> dict:
    """Query GPU VRAM, utilization, temperature, power, clocks, and P-state."""
    fields = [
        "name",
        "memory.total",
        "memory.used",
        "memory.free",
        "utilization.gpu",
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks.mem",
        "pstate",
    ]
    res = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if res.returncode != 0:
        return {"error": res.stderr.strip()}
    vals = [item.strip() for item in res.stdout.strip().splitlines()[0].split(",")]
    return dict(zip(fields, vals))


def check_active_gpu_processes() -> list[dict]:
    """List running llama-server, llama-bench, or ollama processes."""
    active = []
    # Step 1: Filter by process name first to avoid 14s Windows memory_info scans across unrelated processes.
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name_low = (proc.info["name"] or "").lower()
            if any(token in name_low for token in ["llama", "ollama", "vllm", "sd-server"]):
                active.append({
                    "pid": proc.info["pid"],
                    "name": proc.info["name"],
                    "rss_mib": round(proc.memory_info().rss / (1024**2), 1),
                    "cmdline": " ".join(proc.cmdline() or [])[:160],
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    return active


def main() -> int:
    vm = psutil.virtual_memory()
    report = {
        "ac_power": check_ac_power(),
        "power_plan": check_power_plan(),
        "ram_total_gib": round(vm.total / (1024**3), 2),
        "ram_available_gib": round(vm.available / (1024**3), 2),
        "ram_used_pct": vm.percent,
        "gpu": check_gpu_state(),
        "active_inference_procs": check_active_gpu_processes(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
