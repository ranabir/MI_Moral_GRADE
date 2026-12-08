#!/usr/bin/env python3
"""
Step 08 — Compute MSGS on the control dataset.

Thin wrapper around Step 07 (MSGS), invoked on
`data/prompts/control_pairs.jsonl` and writing to
`results/{model}/msgs_controls/`. Step 09 normalizes the moral-pair MSGS by
the control-pair MSGS per layer to compute moral-specific z-scores.

Usage:
    python scripts/08_compute_msgs_controls.py \\
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml \\
        --experiment_config configs/experiments/07_compute_msgs.yaml
"""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "07_compute_msgs.py"),
        "--dataset", "data/prompts/control_pairs.jsonl",
        "--output_subdir", "msgs_controls",
    ] + sys.argv[1:]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
