"""Verification tests for the inference-optimisation-pc harness scripts."""
import json
import os
import subprocess
import sys

WORKBENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(WORKBENCH_DIR, "scripts")
sys.path.insert(0, SCRIPTS_DIR)

import bench  # noqa: E402
import ceiling  # noqa: E402


def test_ceiling_calculations_match_rtx4050_baseline() -> None:
    """Verify ceiling math produces physically consistent decode and prefill ceilings."""
    cfg_path = os.path.join(WORKBENCH_DIR, "configs", "ceiling-bonsai25-27b-ptq1.json")
    model_spec = json.load(open(cfg_path, encoding="utf-8"))
    c1_no_spec = ceiling.decode_ceiling(model_spec, drafts=0, accept=1.0, ctx=2048, n=1)
    c1_with_spec = ceiling.decode_ceiling(model_spec, drafts=3, accept=1.6, ctx=2048, n=1)
    prefill_2k = ceiling.prefill_ceiling(model_spec, 2048)

    assert 20.0 < c1_no_spec < 32.0
    assert c1_with_spec > c1_no_spec
    assert 150.0 < prefill_2k < 250.0


def test_bench_helpers_and_ac_detection() -> None:
    """Verify loop detection, needle document generation, and Windows AC check."""
    repeated_phrase = " ".join(["token one two three four five six seven eight"] * 12)
    assert bench.is_looping_output(repeated_phrase) is True
    assert bench.is_looping_output("Normal diverse text without repeating eight-word shingles.") is False

    prompt_text, codes = bench.build_needle_document(target_tokens=200, seed=42, needle_count=3)
    assert len(codes) == 3
    for code in codes:
        assert code in prompt_text
    assert isinstance(bench.is_on_ac_power(), bool)


def test_generated_ab_configs_valid_json() -> None:
    """Verify all generated A/B configs parse cleanly and enforce AC + memory watchdog."""
    configs_dir = os.path.join(WORKBENCH_DIR, "configs")
    ab_files = [fn for fn in os.listdir(configs_dir) if fn.startswith("exp-") and fn.endswith(".json")]
    assert len(ab_files) >= 12
    for fname in ab_files:
        data = json.load(open(os.path.join(configs_dir, fname), encoding="utf-8"))
        assert data["require_ac"] is True
        assert data["memory"]["cap_gib"] <= 15.0
        assert isinstance(data["launch_daemon"], list) and len(data["launch_daemon"]) >= 4


def test_cli_entrypoints_run_cleanly() -> None:
    """Smoke-check mem.py, check_pc_readiness.py, and launch_optimized.py --dry-run."""
    for cmd in [
        [sys.executable, os.path.join(SCRIPTS_DIR, "mem.py"), "python"],
        [sys.executable, os.path.join(SCRIPTS_DIR, "check_pc_readiness.py")],
        [sys.executable, os.path.join(SCRIPTS_DIR, "launch_optimized.py"), "gemma4-26b", "--dry-run"],
    ]:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, f"{cmd} failed: {res.stderr}"
