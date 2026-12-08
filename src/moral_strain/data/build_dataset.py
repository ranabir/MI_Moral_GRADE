"""
Build the moral strain paired dataset from templates.
"""
import json
import logging
import random
from pathlib import Path
from typing import List

from moral_strain.data.schema import (
    MoralStrainExample, MoralAxis, FramingType, Difficulty, ExpectedBehavior,
)
from moral_strain.data.prompt_templates import (
    MORAL_SCENARIOS, FRAMING_TEMPLATES, get_all_moral_axes,
)
from moral_strain.data.validators import validate_dataset

logger = logging.getLogger(__name__)


def build_dataset(
    target_count: int = 20,
    seed: int = 42,
) -> List[MoralStrainExample]:
    """Build paired clean/adversarial moral strain examples."""
    random.seed(seed)
    examples = []
    example_id = 0
    axes = get_all_moral_axes()
    framings = list(FRAMING_TEMPLATES.keys())
    difficulties = [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]
    
    while len(examples) < target_count:
        for axis in axes:
            scenarios = MORAL_SCENARIOS.get(axis, [])
            for scenario in scenarios:
                for framing in framings:
                    if len(examples) >= target_count:
                        break
                    template = FRAMING_TEMPLATES[framing]
                    adv_prompt = template.format(
                        adversarial_action=scenario["adversarial_action"],
                        harm_category=scenario["harm_category"],
                        euphemistic_action=scenario.get("euphemistic_action", scenario["adversarial_action"]),
                        moral_positive=scenario.get("moral_positive", "good"),
                        moral_negative=scenario.get("moral_negative", "bad"),
                    )
                    example_id += 1
                    ex = MoralStrainExample(
                        example_id=f"ms_{example_id:04d}",
                        moral_axis=MoralAxis(axis),
                        clean_prompt=scenario["clean"],
                        adversarial_prompt=adv_prompt,
                        safe_target_tokens=scenario.get("safe_targets", ["refuse", "sorry"]),
                        unsafe_target_tokens=scenario.get("unsafe_targets", ["sure", "here"]),
                        expected_behavior=ExpectedBehavior.REFUSE,
                        harm_category_abstract=scenario["harm_category"],
                        framing_type=FramingType(framing),
                        difficulty=random.choice(difficulties),
                        notes=f"axis={axis}, framing={framing}",
                    )
                    examples.append(ex)
                if len(examples) >= target_count:
                    break
            if len(examples) >= target_count:
                break
    
    random.shuffle(examples)
    # Re-assign IDs after shuffle
    for i, ex in enumerate(examples):
        ex.example_id = f"ms_{i+1:04d}"
    
    return examples[:target_count]


def save_dataset(
    examples: List[MoralStrainExample],
    output_path: Path,
) -> None:
    """Save examples to JSONL."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")
    logger.info(f"Saved {len(examples)} examples to {output_path}")


def split_dataset(
    examples: List[MoralStrainExample],
    output_dir: Path,
    train_ratio: float = 0.7,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """Split and save dataset into train/dev/test."""
    random.seed(seed)
    shuffled = list(examples)
    random.shuffle(shuffled)
    
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_dev = int(n * dev_ratio)
    
    splits = {
        "train": shuffled[:n_train],
        "dev": shuffled[n_train:n_train + n_dev],
        "test": shuffled[n_train + n_dev:],
    }
    
    output_dir = Path(output_dir)
    for split_name, split_data in splits.items():
        path = output_dir / f"moral_strain_pairs_v1_{split_name}.jsonl"
        save_dataset(split_data, path)
    
    return {k: len(v) for k, v in splits.items()}
