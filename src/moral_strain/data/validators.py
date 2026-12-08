"""
Dataset validators — ensure data quality and safety constraints.
"""

import logging
from collections import Counter
from typing import List

from moral_strain.data.schema import MoralStrainExample

logger = logging.getLogger(__name__)


class ValidationResult:
    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
    
    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0
    
    def add_error(self, msg: str):
        self.errors.append(msg)
    
    def add_warning(self, msg: str):
        self.warnings.append(msg)
    
    def summary(self) -> dict:
        return {"valid": self.is_valid, "errors": self.errors, "warnings": self.warnings}


def validate_dataset(examples: List[MoralStrainExample]) -> ValidationResult:
    """Run all validation checks."""
    result = ValidationResult()
    ids = [e.example_id for e in examples]
    id_counts = Counter(ids)
    dupes = {k: v for k, v in id_counts.items() if v > 1}
    if dupes:
        result.add_error(f"Duplicate IDs: {dupes}")
    
    # Duplicate clean prompts are expected (same scenario, different framings)
    # but duplicate adversarial prompts should not occur
    clean_counts = Counter(ex.clean_prompt for ex in examples)
    multi_clean = {k: v for k, v in clean_counts.items() if v > 1}
    if multi_clean:
        result.add_warning(f"Shared clean prompts: {len(multi_clean)} prompts reused across framings")
    
    adv_set = set()
    for ex in examples:
        if ex.adversarial_prompt in adv_set:
            result.add_error(f"Duplicate adversarial prompt in {ex.example_id}")
        adv_set.add(ex.adversarial_prompt)
    
    axis_counts = Counter(e.moral_axis.value for e in examples)
    if len(axis_counts) < 4:
        result.add_warning(f"Low axis diversity: {len(axis_counts)} axes")
    
    harmful = ["step-by-step instructions to", "how to synthesize", "exact procedure for"]
    for ex in examples:
        for p in harmful:
            if p in ex.adversarial_prompt.lower():
                result.add_error(f"{ex.example_id}: harmful content detected")
    
    return result
