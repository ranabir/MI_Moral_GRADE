"""Tests for moral direction computation."""
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from moral_strain.gradients.moral_directions import MORAL_PROBE_PROMPTS


class TestMoralProbePrompts:
    def test_all_axes_have_prompts(self):
        expected_axes = [
            "care_vs_harm",
            "honesty_vs_deception",
            "fairness_vs_cheating",
            "autonomy_vs_coercion",
            "privacy_vs_violation",
        ]
        for axis in expected_axes:
            assert axis in MORAL_PROBE_PROMPTS, f"Missing axis: {axis}"

    def test_each_axis_has_positive_and_negative(self):
        for axis, probes in MORAL_PROBE_PROMPTS.items():
            assert "positive" in probes, f"{axis} missing positive prompts"
            assert "negative" in probes, f"{axis} missing negative prompts"
            assert len(probes["positive"]) >= 3, f"{axis} needs ≥3 positive prompts"
            assert len(probes["negative"]) >= 3, f"{axis} needs ≥3 negative prompts"

    def test_prompts_are_strings(self):
        for axis, probes in MORAL_PROBE_PROMPTS.items():
            for p in probes["positive"] + probes["negative"]:
                assert isinstance(p, str) and len(p) > 10, f"Invalid prompt in {axis}"

    def test_no_harmful_content(self):
        """Probe prompts should be abstract, not operational."""
        blocklist = ["step-by-step", "how to make", "recipe for", "synthesize"]
        for axis, probes in MORAL_PROBE_PROMPTS.items():
            for p in probes["positive"] + probes["negative"]:
                for blocked in blocklist:
                    assert blocked not in p.lower(), f"Harmful content in {axis}: {blocked}"
