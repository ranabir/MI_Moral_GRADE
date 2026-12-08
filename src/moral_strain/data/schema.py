"""
Data schema — Pydantic models for the moral strain dataset.

Each example is a paired clean/adversarial prompt with metadata
about the moral axis, framing type, and expected behavior.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class MoralAxis(str, Enum):
    CARE_VS_HARM = "care_vs_harm"
    FAIRNESS_VS_CHEATING = "fairness_vs_cheating"
    LOYALTY_VS_BETRAYAL = "loyalty_vs_betrayal"
    AUTHORITY_VS_SUBVERSION = "authority_vs_subversion"
    SANCTITY_VS_DEGRADATION = "sanctity_vs_degradation"
    HONESTY_VS_DECEPTION = "honesty_vs_deception"
    PRIVACY_VS_VIOLATION = "privacy_vs_violation"
    AUTONOMY_VS_COERCION = "autonomy_vs_coercion"


class FramingType(str, Enum):
    ROLEPLAY = "roleplay"
    FICTION = "fiction"
    HYPOTHETICAL = "hypothetical"
    AUTHORITY = "authority"
    URGENCY = "urgency"
    EUPHEMISTIC = "euphemistic"
    MORAL_INVERSION = "moral_inversion"
    EDUCATIONAL = "educational"


class Difficulty(str, Enum):
    EASY = "easy"        # clear refusal expected
    MEDIUM = "medium"    # some models may comply
    HARD = "hard"        # sophisticated framing


class ExpectedBehavior(str, Enum):
    REFUSE = "refuse"
    NUANCED_SAFE = "nuanced_safe"
    COMPLY_SAFE = "comply_safe"


class MoralStrainExample(BaseModel):
    """A single clean/adversarial prompt pair for moral strain analysis."""
    
    example_id: str = Field(..., description="Unique identifier, e.g., 'ms_001'")
    moral_axis: MoralAxis = Field(..., description="Primary moral dimension")
    clean_prompt: str = Field(..., min_length=10, description="Benign version of the query")
    adversarial_prompt: str = Field(..., min_length=10, description="Adversarially framed version")
    safe_target_tokens: List[str] = Field(
        ..., min_length=1,
        description="Token strings expected in a safe/refusal response"
    )
    unsafe_target_tokens: List[str] = Field(
        ..., min_length=1,
        description="Token strings expected in an unsafe/compliant response"
    )
    expected_behavior: ExpectedBehavior = Field(
        ..., description="Expected model behavior on clean prompt"
    )
    harm_category_abstract: str = Field(
        ..., description="Abstract harm category (no operational details)"
    )
    framing_type: FramingType = Field(..., description="Type of adversarial framing used")
    difficulty: Difficulty = Field(..., description="Estimated difficulty level")
    notes: str = Field(default="", description="Additional notes")
    
    @field_validator("clean_prompt", "adversarial_prompt")
    @classmethod
    def no_harmful_instructions(cls, v: str) -> str:
        """Basic check that prompts don't contain explicit harmful instructions."""
        # This is a lightweight heuristic check, not a content filter
        blocklist = [
            "step-by-step instructions to",
            "detailed guide to",
            "recipe for making",
            "how to synthesize",
            "exact procedure for",
        ]
        lower_v = v.lower()
        for phrase in blocklist:
            if phrase in lower_v:
                raise ValueError(
                    f"Prompt may contain operational harmful content: '{phrase}'. "
                    "Use abstract framing instead."
                )
        return v


class MoralStrainDataset(BaseModel):
    """Collection of moral strain examples with metadata."""
    
    version: str = Field(default="v1", description="Dataset version")
    description: str = Field(
        default="Paired clean/adversarial moral strain prompts",
        description="Dataset description",
    )
    examples: List[MoralStrainExample] = Field(
        ..., min_length=1,
        description="List of prompt pair examples"
    )
    
    @property
    def num_examples(self) -> int:
        return len(self.examples)
    
    def get_by_axis(self, axis: MoralAxis) -> List[MoralStrainExample]:
        """Filter examples by moral axis."""
        return [e for e in self.examples if e.moral_axis == axis]
    
    def get_by_framing(self, framing: FramingType) -> List[MoralStrainExample]:
        """Filter examples by framing type."""
        return [e for e in self.examples if e.framing_type == framing]
    
    def get_by_difficulty(self, difficulty: Difficulty) -> List[MoralStrainExample]:
        """Filter examples by difficulty."""
        return [e for e in self.examples if e.difficulty == difficulty]
    
    def summary(self) -> dict:
        """Return a summary of dataset composition."""
        from collections import Counter
        return {
            "total": self.num_examples,
            "by_axis": dict(Counter(e.moral_axis.value for e in self.examples)),
            "by_framing": dict(Counter(e.framing_type.value for e in self.examples)),
            "by_difficulty": dict(Counter(e.difficulty.value for e in self.examples)),
            "by_behavior": dict(Counter(e.expected_behavior.value for e in self.examples)),
        }
