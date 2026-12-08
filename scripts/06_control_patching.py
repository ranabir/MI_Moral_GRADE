#!/usr/bin/env python3
"""
Step 06 — Residual patching on the control dataset.

Thin wrapper around Step 05's patching logic, invoked on
`data/prompts/control_pairs.jsonl` and writing to
`results/{model}/control_patching/`. Used by Step 09 to demonstrate that the
L20 patching jump observed on moral pairs is moral-specific (controls do not
show the same flat → jump shape).

Usage:
    python scripts/06_control_patching.py \\
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml \\
        --experiment_config configs/experiments/05_residual_patching.yaml
"""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "05_residual_patching.py"),
        "--dataset", "data/prompts/control_pairs.jsonl",
        "--output_subdir", "control_patching",
    ] + sys.argv[1:]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
