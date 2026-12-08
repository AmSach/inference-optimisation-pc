#!/usr/bin/env python3
"""Generate controlled A/B experiment configs for Gemma4-26B, Inkling-2-Mini, and Bonsai-2.5."""
import json
import os


def make_common_fields(name: str, port: int, prefill_lengths: list[int], launch_daemon: list[str], high_prio: bool = False, phys_cores: bool = False) -> dict:
    """Build standardized bench.py config payload with Windows memory watchdog and AC guard."""
    cfg = {
        "name": name,
        "base_url": f"http://127.0.0.1:{port}",
        "model": "default",
        "launch_daemon": launch_daemon,
        "stop_after_run": True,
        "health_timeout_s": 180,
        "concurrency": 1,
        "prefill_lengths": prefill_lengths,
        "temperature": 0.6,
        "memory": {
            "cap_gib": 14.5,
            "probe": ["python", "scripts/mem.py", "llama-server.exe"],
            "interval_s": 2,
        },
        "require_ac": True,
    }
    if high_prio:
        cfg["high_priority"] = True
    if phys_cores:
        cfg["cpu_affinity"] = [0, 2, 4, 6, 8, 10]
    return cfg


def main() -> None:
    workbench = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    configs_dir = os.path.join(workbench, "configs")
    os.makedirs(configs_dir, exist_ok=True)

    b13004 = r"D:\tools\llama-cpp-b13004\llama-server.exe"
    mainline = r"D:\tools\llama-cpp-mainline\llama-server.exe"
    bonsai_bin = r"E:\OllamaModels\Bonsai-demo\bin\cuda\llama-server.exe"

    gemma_model = r"E:\OllamaModels\gemma_4_26b_sub5gb_insitu.gguf"
    inkling_model = r"D:\models\inkling2_maple\Inkling-2-Mini-MAPLE-108exp-TechAgent-UD-Q2_K_XL.gguf"
    bonsai_model = r"E:\OllamaModels\Bonsai-2.5-27B-PTQ1_0-CRACK.gguf"

    # Track A: Gemma4-26B-A4B (100% VRAM MoE)
    gemma_base = [
        b13004, "-m", gemma_model, "--host", "127.0.0.1", "--port", "8085",
        "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on", "-b", "512", "-ub", "256", "-t", "6",
    ]
    track_a = {
        "exp-a0-gemma4-ctl": make_common_fields("exp-a0-gemma4-ctl", 8085, [1024, 2048], gemma_base),
        "exp-a1-gemma4-bs": make_common_fields("exp-a1-gemma4-bs", 8085, [1024, 2048], gemma_base + ["-bs"]),
        "exp-a2-gemma4-ub512": make_common_fields(
            "exp-a2-gemma4-ub512", 8085, [1024, 2048],
            [b13004, "-m", gemma_model, "--host", "127.0.0.1", "--port", "8085",
             "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on", "-b", "1024", "-ub", "512", "-t", "6", "-bs"],
        ),
        "exp-a3-gemma4-prio-aff": make_common_fields(
            "exp-a3-gemma4-prio-aff", 8085, [1024, 2048],
            gemma_base + ["-bs", "--prio", "2", "--poll", "50"], high_prio=True, phys_cores=True,
        ),
        "exp-a4-gemma4-ngram": make_common_fields(
            "exp-a4-gemma4-ngram", 8085, [1024, 2048],
            gemma_base + ["-bs", "--spec-type", "ngram-mod"],
        ),
    }

    # Track B: Inkling-2-Mini-108exp (Hybrid CPU+GPU MoE)
    track_b = {
        "exp-b0-inkling-ctl": make_common_fields(
            "exp-b0-inkling-ctl", 8086, [1024, 4096],
            [mainline, "-m", inkling_model, "--host", "127.0.0.1", "--port", "8086",
             "-c", "8192", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
             "-b", "512", "-ub", "256", "-np", "1", "-t", "4", "-ncmoe", "18", "--no-op-offload"],
        ),
        "exp-b1-inkling-nommap": make_common_fields(
            "exp-b1-inkling-nommap", 8086, [1024, 4096],
            [mainline, "-m", inkling_model, "--host", "127.0.0.1", "--port", "8086",
             "-c", "8192", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
             "-b", "512", "-ub", "256", "-np", "1", "-t", "4", "-ncmoe", "18", "--no-op-offload", "-lm", "none"],
        ),
        "exp-b2-inkling-ncmoe12": make_common_fields(
            "exp-b2-inkling-ncmoe12", 8086, [1024, 4096],
            [mainline, "-m", inkling_model, "--host", "127.0.0.1", "--port", "8086",
             "-c", "8192", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
             "-b", "512", "-ub", "256", "-np", "1", "-t", "6", "-ncmoe", "12", "--no-op-offload", "-lm", "none"],
            high_prio=True, phys_cores=True,
        ),
    }

    # Track C: Bonsai-2.5-27B-PTQ1_0 (100% VRAM Dense Hybrid)
    track_c = {
        "exp-c0-bonsai-ctl": make_common_fields(
            "exp-c0-bonsai-ctl", 8087, [1024, 2048],
            [bonsai_bin, "-m", bonsai_model, "--host", "127.0.0.1", "--port", "8087",
             "-ngl", "99", "-c", "2560", "-np", "1", "-fa", "on",
             "-ctk", "q4_0", "-ctv", "q4_0", "-b", "512", "-ub", "128", "-t", "4", "--poll", "1", "--prio", "2"],
        ),
        "exp-c1-bonsai-f16kv": make_common_fields(
            "exp-c1-bonsai-f16kv", 8087, [1024, 2048],
            [bonsai_bin, "-m", bonsai_model, "--host", "127.0.0.1", "--port", "8087",
             "-ngl", "99", "-c", "2560", "-np", "1", "-fa", "on",
             "-b", "512", "-ub", "128", "-t", "4", "--poll", "1", "--prio", "2"],
        ),
        "exp-c2-bonsai-ub512-t6": make_common_fields(
            "exp-c2-bonsai-ub512-t6", 8087, [1024, 2048],
            [bonsai_bin, "-m", bonsai_model, "--host", "127.0.0.1", "--port", "8087",
             "-ngl", "99", "-c", "2560", "-np", "1", "-fa", "on",
             "-b", "512", "-ub", "512", "-t", "6", "--poll", "50", "--prio", "2"],
            high_prio=True, phys_cores=True,
        ),
        "exp-c3-bonsai-ngram": make_common_fields(
            "exp-c3-bonsai-ngram", 8087, [1024, 2048],
            [bonsai_bin, "-m", bonsai_model, "--host", "127.0.0.1", "--port", "8087",
             "-ngl", "99", "-c", "2560", "-np", "1", "-fa", "on",
             "-b", "512", "-ub", "512", "-t", "6", "--poll", "50", "--prio", "2", "--spec-type", "ngram-simple"],
            high_prio=True, phys_cores=True,
        ),
    }

    for mapping in (track_a, track_b, track_c):
        for cfg_name, payload in mapping.items():
            out_path = os.path.join(configs_dir, f"{cfg_name}.json")
            with open(out_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            print("WROTE:", out_path)


if __name__ == "__main__":
    main()
