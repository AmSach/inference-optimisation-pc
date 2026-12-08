#!/usr/bin/env python3
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server.

Supports vLLM, SGLang, llama.cpp server, TabbyAPI, MLX-LM server, LM Studio, and Ollama /v1.
Standard library only (plus optional psutil for Windows CPU affinity/priority tuning).

  python bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6]
  python bench.py show [ledger.jsonl]
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import glob
import json
import os
import random
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
FILLER_WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def log(*messages) -> None:
    """Print timestamped log lines flushed immediately for background queue monitoring."""
    print(time.strftime("%H:%M:%S"), *messages, flush=True)


class OpenAIServerClient:
    """Minimal HTTP client for streaming chat completions from OpenAI-compatible servers."""

    def __init__(self, config: dict):
        self.config = config
        self.base_url = config.get("base_url", "http://127.0.0.1:8000").rstrip("/")

    def get_json(self, path: str, timeout_s: float = 5.0) -> dict:
        """Issue a GET request and parse the JSON response."""
        with urllib.request.urlopen(self.base_url + path, timeout=timeout_s) as response:
            return json.loads(response.read() or b"{}")

    def is_healthy(self) -> bool:
        """Verify server readiness via /v1/models (or /health fallback)."""
        try:
            models_payload = self.get_json("/v1/models")
            if models_payload.get("data") or models_payload.get("models"):
                return True
        except Exception:
            pass
        try:
            health_payload = self.get_json("/health")
            return health_payload.get("status") == "ok"
        except Exception:
            return False

    def chat_stream(self, prompt_text: str, max_tokens: int, temperature=None, timeout_s: int = 7200) -> dict:
        """Stream one chat completion and compute TTFT and decode tok/s from server usage."""
        # Step 1: Build request payload preserving model, temperature, and extra_body overrides.
        resolved_temp = self.config.get("temperature", 0.6) if temperature is None else temperature
        request_body = {
            "model": self.config["model"],
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": resolved_temp,
        }
        request_body.update(self.config.get("extra_body", {}))
        request_obj = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        # Step 2: Stream SSE events and track exact first-token timestamp and usage stats.
        start_time = time.monotonic()
        first_token_time = None
        output_chunks = []
        usage_stats = {}
        timings_stats = {}

        with urllib.request.urlopen(request_obj, timeout=timeout_s) as response:
            for raw_line in response:
                decoded_line = raw_line.decode("utf-8", "replace").strip()
                if not decoded_line.startswith("data:"):
                    continue
                payload_str = decoded_line[5:].strip()
                if payload_str == "[DONE]":
                    break
                event_obj = json.loads(payload_str)
                if event_obj.get("usage"):
                    usage_stats = event_obj["usage"]
                if event_obj.get("timings"):
                    timings_stats = event_obj["timings"]
                for choice in event_obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text_piece = (delta.get("content") or "") + (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if text_piece:
                        if first_token_time is None:
                            first_token_time = time.monotonic()
                        output_chunks.append(text_piece)

        end_time = time.monotonic()
        if first_token_time is None:
            first_token_time = end_time

        # Step 3: Extract authoritative token counts from usage (fallback to llama.cpp timings).
        completion_tokens = usage_stats.get("completion_tokens")
        prompt_tokens = usage_stats.get("prompt_tokens")
        if completion_tokens is None and timings_stats:
            completion_tokens = timings_stats.get("predicted_n")
        if prompt_tokens is None and timings_stats:
            prompt_tokens = timings_stats.get("prompt_n")

        decode_tps = None
        if completion_tokens and completion_tokens > 1 and end_time > first_token_time:
            decode_tps = (completion_tokens - 1) / (end_time - first_token_time)

        return {
            "ttft": first_token_time - start_time,
            "decode": decode_tps,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "wall": end_time - start_time,
            "t0": start_time,
            "t_end": end_time,
            "text": "".join(output_chunks),
            "cached_tokens": (usage_stats.get("prompt_tokens_details") or {}).get("cached_tokens"),
        }


def is_looping_output(text: str, ngram_size: int = 8, repeat_threshold: float = 0.5) -> bool:
    """Detect degenerate looping output using repeated word n-gram share."""
    words = text.split()
    ngrams = [tuple(words[idx : idx + ngram_size]) for idx in range(max(0, len(words) - ngram_size))]
    return len(ngrams) > 50 and (1.0 - len(set(ngrams)) / len(ngrams)) > repeat_threshold


def build_needle_document(target_tokens: int, seed: int, needle_count: int = 3) -> tuple[str, list[str]]:
    """Generate a unique filler document with spread secret codes to verify context retrieval."""
    rng = random.Random(seed)
    approx_word_count = int(target_tokens / 1.6)
    word_list = [rng.choice(FILLER_WORDS) for _ in range(approx_word_count)]
    secret_codes = [
        "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        for _ in range(needle_count)
    ]
    for index, code in enumerate(secret_codes):
        insert_pos = int(approx_word_count * (index + 1) / (needle_count + 1))
        word_list.insert(insert_pos, f". The secret code number {index + 1} is {code}. ")
    unique_header = f"[doc {seed}-{time.time_ns()}] "
    question = (
        "\n\nList every secret code number and its value that appears in the document above. "
        "Answer only with the codes."
    )
    return unique_header + " ".join(word_list) + question, secret_codes


def is_on_ac_power() -> bool:
    """Check AC mains power across Windows, macOS, and Linux."""
    try:
        if sys.platform == "win32":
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
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
                return status.ACLineStatus == 1
            return True
        if sys.platform == "darwin":
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
            return "AC Power" in out
        online_paths = glob.glob("/sys/class/power_supply/*/online")
        values = [open(path_item, encoding="utf-8").read().strip() for path_item in online_paths]
        return not values or "1" in values
    except Exception:
        return True


def read_windows_power_plan() -> str | None:
    """Return active Windows power scheme line for drift auditing."""
    if sys.platform != "win32":
        return None
    try:
        res = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5)
        return res.stdout.strip()
    except Exception:
        return None


class MemoryWatchdog(threading.Thread):
    """Background thread polling memory probe command and tripping on cap breach."""

    def __init__(self, memory_cfg: dict, on_trip_callback):
        super().__init__(daemon=True)
        self.memory_cfg = memory_cfg
        self.on_trip_callback = on_trip_callback
        self.peak_bytes = 0
        self.tripped = False
        self.stop_event = threading.Event()

    def run(self) -> None:
        cap_bytes = self.memory_cfg.get("cap_gib", 1e9) * (2**30)
        interval_s = self.memory_cfg.get("interval_s", 3)
        while not self.stop_event.wait(interval_s):
            try:
                raw_out = subprocess.run(
                    self.memory_cfg["probe"], capture_output=True, text=True, timeout=30
                ).stdout.strip()
                used_bytes = int(raw_out or 0)
            except Exception:
                continue
            self.peak_bytes = max(self.peak_bytes, used_bytes)
            if used_bytes > cap_bytes and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {used_bytes / 2**30:.2f} GiB > {cap_bytes / 2**30:.2f} GiB")
                self.on_trip_callback()


def run_benchmark(config_path: str, long_ctx: int | None = None, skip_cn: bool = False, reps: int = 6) -> dict:
    """Execute one controlled benchmark run and append results to ledger.jsonl."""
    config = json.load(open(config_path, encoding="utf-8"))
    server = OpenAIServerClient(config)
    result = {"name": config["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    flags = []

    if config.get("require_ac") and not is_on_ac_power():
        sys.exit("refusing to run on battery (require_ac)")

    power_plan = read_windows_power_plan()
    if power_plan:
        result["power_plan"] = power_plan
        if "balanced" in power_plan.lower():
            flags.append("POWER_BALANCED")

    daemon_proc = None
    daemon_log_handle = None

    def stop_server() -> None:
        nonlocal daemon_proc, daemon_log_handle
        if config.get("stop"):
            subprocess.run(config["stop"], capture_output=True)
        if daemon_proc is not None and daemon_proc.poll() is None:
            daemon_proc.terminate()
            try:
                daemon_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                daemon_proc.kill()
        if daemon_log_handle is not None:
            try:
                daemon_log_handle.close()
            except Exception:
                pass
            daemon_log_handle = None

    memory_cfg = config.get("memory", {})
    watchdog = MemoryWatchdog(memory_cfg, stop_server) if memory_cfg.get("probe") else None

    # Step 1: Launch server (either container/background command or foreground daemon binary).
    if config.get("launch") or config.get("launch_daemon"):
        stop_server()
        launch_start = time.monotonic()
        child_env = os.environ.copy()
        for env_key, env_val in (config.get("env") or {}).items():
            if env_key.upper() == "PATH":
                child_env["PATH"] = f"{env_val}{os.pathsep}" + child_env.get("PATH", "")
            else:
                child_env[env_key] = str(env_val)

        if config.get("launch"):
            subprocess.run(config["launch"], check=True, capture_output=True, env=child_env)
        else:
            daemon_log_path = f"server-{config['name']}.log"
            daemon_log_handle = open(daemon_log_path, "w", encoding="utf-8", errors="replace")
            daemon_proc = subprocess.Popen(
                config["launch_daemon"],
                stdout=daemon_log_handle,
                stderr=subprocess.STDOUT,
                env=child_env,
            )
            apply_process_tuning(daemon_proc.pid, config)

        if watchdog:
            watchdog.start()

        deadline = launch_start + config.get("health_timeout_s", 900)
        while not server.is_healthy():
            daemon_exited = daemon_proc is not None and daemon_proc.poll() is not None
            if daemon_exited or time.monotonic() > deadline or (watchdog and watchdog.tripped):
                result.update(ok=False, error="server did not become healthy")
                stop_server()
                return finalize_result(result, flags, watchdog)
            time.sleep(1.0)
        result["startup_s"] = round(time.monotonic() - launch_start, 1)
        log("healthy after", result["startup_s"], "s")
    else:
        if not server.is_healthy():
            sys.exit("server not reachable and no launch command given")
        if watchdog:
            watchdog.start()

    # Step 2: Execute warm-up, short TTFT, c1 decode median, cN aggregate, cold prefill, and needle gate.
    try:
        server.chat_stream("Say hello.", 16)
        ttft_run = server.chat_stream("Reply with the single word: ready", 8)
        result["ttft_short_ms"] = round(ttft_run["ttft"] * 1000.0, 1)

        decode_samples = []
        for idx in range(reps):
            run_out = server.chat_stream(PROMPTS[idx % len(PROMPTS)], 512)
            if run_out["decode"]:
                decode_samples.append(round(run_out["decode"], 2))
            if is_looping_output(run_out["text"]):
                flags.append("LOOP")
        result["c1_decode"] = round(statistics.median(decode_samples), 2) if decode_samples else None
        result["c1_all"] = decode_samples
        log("c1 median", result["c1_decode"], decode_samples)

        concurrency = int(config.get("concurrency", 4))
        if concurrency > 1 and not skip_cn:
            with ThreadPoolExecutor(concurrency) as executor:
                concurrent_runs = list(
                    executor.map(lambda idx: server.chat_stream(PROMPTS[idx % len(PROMPTS)], 512), range(concurrency))
                )
            total_tokens = sum((item["completion_tokens"] or 0) for item in concurrent_runs)
            wall_seconds = max(item["t_end"] for item in concurrent_runs) - min(item["t0"] for item in concurrent_runs)
            result[f"c{concurrency}_aggregate"] = round(total_tokens / wall_seconds, 2)
            result[f"c{concurrency}_per_stream"] = [round(item["decode"] or 0, 2) for item in concurrent_runs]
            log(f"c{concurrency} aggregate", result[f"c{concurrency}_aggregate"])

        for prefill_len in config.get("prefill_lengths", [4096, 32768]):
            prompt_doc, _ = build_needle_document(prefill_len, seed=prefill_len)
            pre_run = server.chat_stream(prompt_doc, 1, temperature=0.0)
            prompt_toks = pre_run["prompt_tokens"]
            result[f"prefill_{prefill_len}"] = round(prompt_toks / pre_run["ttft"], 1) if prompt_toks else None
            result[f"prefill_{prefill_len}_tokens"] = prompt_toks
            log(f"prefill ~{prefill_len}", result[f"prefill_{prefill_len}"], "tok/s over", prompt_toks, "tokens")

        if long_ctx:
            long_prompt, codes = build_needle_document(long_ctx, seed=7)
            long_run = server.chat_stream(long_prompt, 256, temperature=0.0)
            long_pt = long_run["prompt_tokens"]
            hits = sum(code in long_run["text"] for code in codes)
            result["long"] = {
                "prompt_tokens": long_pt,
                "ttft_s": round(long_run["ttft"], 1),
                "prefill": round(long_pt / long_run["ttft"], 1) if long_pt else None,
                "decode": round(long_run["decode"], 2) if long_run["decode"] else None,
                "retrieval": f"{hits}/{len(codes)}",
            }
            log("long", result["long"])

        result["ok"] = True
    except Exception as exc:
        result.update(ok=False, error=repr(exc))
        flags.append("REQ_FAIL")
    finally:
        if config.get("stop_after_run") and (config.get("launch_daemon") or config.get("stop")):
            stop_server()

    return finalize_result(result, flags, watchdog)


def apply_process_tuning(pid: int, config: dict) -> None:
    """Optionally set process priority and CPU core affinity on launched daemon."""
    try:
        import psutil
        proc = psutil.Process(pid)
        if config.get("high_priority") and hasattr(psutil, "HIGH_PRIORITY_CLASS"):
            proc.nice(psutil.HIGH_PRIORITY_CLASS)
        if config.get("cpu_affinity"):
            proc.cpu_affinity(list(config["cpu_affinity"]))
    except Exception:
        pass


def finalize_result(result: dict, flags: list[str], watchdog: MemoryWatchdog | None) -> dict:
    """Stop memory watchdog, verify AC power after run, append to ledger.jsonl, and print summary."""
    if watchdog:
        watchdog.stop_event.set()
        result["mem_peak_gib"] = round(watchdog.peak_bytes / (2**30), 2)
        if watchdog.tripped:
            flags.append("MEM_CAP")
            result["ok"] = False
    if not is_on_ac_power():
        flags.append("ON_BATTERY")
        result["ok"] = False
    result["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=1))
    return result


def show_ledger(path: str = "ledger.jsonl") -> None:
    """Render a compact summary table from ledger.jsonl."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    agg_cols = sorted({k for row in rows for k in row if k.startswith("c") and k.endswith("_aggregate")})
    pre_cols = sorted(
        {k for row in rows for k in row if k.startswith("prefill_") and k[8:].isdigit()},
        key=lambda col: int(col[8:]),
    )
    keys = ["c1_decode", *agg_cols, *pre_cols, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    print("name".ljust(26) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for row in rows:
        print(
            row["name"][:26].ljust(26)
            + "".join(str(row.get(k, "-"))[:13].rjust(14) for k in keys)
            + "  "
            + ",".join(row.get("flags", []))
        )


if __name__ == "__main__":
    cli_args = sys.argv[1:]
    if not cli_args or cli_args[0] not in ("run", "show"):
        sys.exit(__doc__)
    if cli_args[0] == "show":
        show_ledger(*(cli_args[1:2]))
    else:
        opt = lambda flag, default=None: cli_args[cli_args.index(flag) + 1] if flag in cli_args else default
        long_arg = int(opt("--long")) if opt("--long") else None
        run_benchmark(
            cli_args[1],
            long_ctx=long_arg,
            skip_cn="--skip-cN" in cli_args,
            reps=int(opt("--reps", 6)),
        )
