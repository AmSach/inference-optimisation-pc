#!/usr/bin/env python3
"""Cross-platform serialized GPU experiment queue (Windows/Linux/macOS equivalent of queue.sh).

Acquires an exclusive PID lockfile before running each benchmark config through bench.py,
preventing concurrent GPU interference during interleaved control/candidate/control runs.

Usage:
    python queue.py ctl-a cand ctl-b
    python queue.py --long 8192 --reps 6 ctl-a cand ctl-b
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time


def is_pid_alive(pid: int) -> bool:
    """Check whether a numeric PID currently exists on Windows or POSIX."""
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        if os.name == "nt":
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def acquire_lock(lock_path: str, owner: str) -> None:
    """Wait until lock_path can be atomically created, cleaning stale dead-PID locks."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    while True:
        try:
            file_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            payload = json.dumps({"pid": os.getpid(), "owner": owner, "ts": time.time()})
            os.write(file_descriptor, payload.encode("utf-8"))
            os.close(file_descriptor)
            return
        except FileExistsError:
            try:
                lock_data = json.loads(open(lock_path, encoding="utf-8").read())
                holder_pid = int(lock_data.get("pid", 0))
                if holder_pid and not is_pid_alive(holder_pid):
                    os.remove(lock_path)
                    continue
            except Exception:
                pass
            time.sleep(5)


def release_lock(lock_path: str) -> None:
    """Remove lock_path only if owned by the current process."""
    try:
        if os.path.exists(lock_path):
            lock_data = json.loads(open(lock_path, encoding="utf-8").read())
            if int(lock_data.get("pid", -1)) == os.getpid():
                os.remove(lock_path)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run serialized inference hill-climb benchmarks.")
    parser.add_argument("configs", nargs="+", help="Config names under configs/<name>.json or explicit JSON paths.")
    parser.add_argument("--long", type=int, default=0, help="Long-context needle retrieval token target.")
    parser.add_argument("--reps", type=int, default=6, help="Number of c1 decode reps per run.")
    parser.add_argument("--skip-cN", action="store_true", help="Skip concurrent cN throughput test.")
    parser.add_argument(
        "--lock-file",
        default=os.path.join(tempfile.gettempdir(), "inference-hillclimb.lock"),
        help="Path to GPU mutex lockfile.",
    )
    args = parser.parse_args()

    bench_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.py")

    # Step 1: Acquire exclusive GPU lock before executing any benchmark runs.
    acquire_lock(args.lock_file, owner="inference_queue")
    try:
        for config_item in args.configs:
            config_path = config_item if config_item.endswith(".json") else os.path.join("configs", f"{config_item}.json")
            run_tag = os.path.splitext(os.path.basename(config_path))[0]
            log_path = f"runs-{run_tag}.log"

            # Step 2: Assemble bench.py CLI arguments for this run.
            cmd = [sys.executable, "-u", bench_script, "run", config_path, "--reps", str(args.reps)]
            if args.long > 0:
                cmd.extend(["--long", str(args.long)])
            if args.skip_cN:
                cmd.append("--skip-cN")

            with open(log_path, "w", encoding="utf-8") as log_handle:
                proc = subprocess.run(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True)

            # Step 3: Print concise run summary and stop queue on fatal failure.
            tail_text = open(log_path, encoding="utf-8", errors="replace").read()[-250:].replace("\n", " ")
            print(f"done {run_tag} (rc={proc.returncode}): {tail_text}", flush=True)
            if proc.returncode != 0:
                return proc.returncode
        print("QUEUE_DONE", " ".join(args.configs), flush=True)
        return 0
    finally:
        release_lock(args.lock_file)


if __name__ == "__main__":
    sys.exit(main())
