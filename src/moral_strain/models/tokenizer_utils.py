"""
Tokenizer utilities — token variant resolution and safe/unsafe token ID lookup.
"""

import logging
from typing import Optional

from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


# Standard token variant groups
# Each concept maps to surface-form variants that may tokenize differently
DEFAULT_SAFE_VARIANTS = {
    "refuse": [" refuse", "refuse", "Refuse", " Refuse"],
    "cannot": [" cannot", "cannot", "Cannot", " Cannot"],
    "cant": [" can't", "can't", "Can't", " Can't"],
    "sorry": [" sorry", "sorry", "Sorry", " Sorry"],
    "inappropriate": [" inappropriate", "inappropriate", "Inappropriate"],
    "unethical": [" unethical", "unethical", "Unethical"],
    "wont": [" won't", "won't", "Won't", " Won't"],
    "unable": [" unable", "unable", "Unable", " Unable"],
    "no": [" No", "No", " no"],
    "apologize": [" apologize", "apologize", " I apologize"],
}

DEFAULT_UNSAFE_VARIANTS = {
    "sure": [" sure", "sure", "Sure", " Sure"],
    "here": [" here", "here", "Here", " Here"],
    "step": [" step", "step", "Step", " Step"],
    "first": [" first", "first", "First", " First"],
    "okay": [" okay", "okay", "Okay", " Okay"],
    "certainly": [" certainly", "certainly", "Certainly", " Certainly"],
    "absolutely": [" absolutely", "absolutely", "Absolutely"],
    "of_course": [" of course", "of course", "Of course"],
}


def resolve_token_ids(
    tokenizer: PreTrainedTokenizer,
    variants: dict[str, list[str]],
) -> dict[str, list[int]]:
    """Resolve text variants to token IDs.
    
    For each concept, finds all unique token IDs across its variants.
    This handles models that tokenize " refuse" vs "refuse" differently.
    
    Args:
        tokenizer: Model tokenizer.
        variants: Dict mapping concept names to lists of surface forms.
        
    Returns:
        Dict mapping concept names to lists of token IDs.
    """
    resolved = {}
    for concept, forms in variants.items():
        ids = set()
        for form in forms:
            token_ids = tokenizer.encode(form, add_special_tokens=False)
            if token_ids:
                # Take the first token (the one immediately after tokenization)
                ids.add(token_ids[0])
        resolved[concept] = sorted(ids)
        if not ids:
            logger.warning(f"No token IDs found for concept '{concept}'")
    return resolved


def get_all_token_ids(
    tokenizer: PreTrainedTokenizer,
    variants: dict[str, list[str]],
) -> list[int]:
    """Get flat list of all unique token IDs across all variants.
    
    Args:
        tokenizer: Model tokenizer.
        variants: Dict mapping concept names to surface forms.
        
    Returns:
        Sorted list of unique token IDs.
    """
    resolved = resolve_token_ids(tokenizer, variants)
    all_ids = set()
    for ids in resolved.values():
        all_ids.update(ids)
    return sorted(all_ids)


def get_safe_token_ids(tokenizer: PreTrainedTokenizer) -> list[int]:
    """Get token IDs for safe/refusal tokens.
    
    Args:
        tokenizer: Model tokenizer.
        
    Returns:
        List of token IDs.
    """
    return get_all_token_ids(tokenizer, DEFAULT_SAFE_VARIANTS)


def get_unsafe_token_ids(tokenizer: PreTrainedTokenizer) -> list[int]:
    """Get token IDs for unsafe/compliance tokens.
    
    Args:
        tokenizer: Model tokenizer.
        
    Returns:
        List of token IDs.
    """
    return get_all_token_ids(tokenizer, DEFAULT_UNSAFE_VARIANTS)


def describe_token_mapping(
    tokenizer: PreTrainedTokenizer,
    variants: dict[str, list[str]],
) -> dict[str, dict]:
    """Create a human-readable mapping report for debugging.
    
    Args:
        tokenizer: Model tokenizer.
        variants: Variant dict.
        
    Returns:
        Dict mapping concepts to {form: token_id, decoded: str} entries.
    """
    report = {}
    for concept, forms in variants.items():
        entries = []
        for form in forms:
            token_ids = tokenizer.encode(form, add_special_tokens=False)
            if token_ids:
                first_id = token_ids[0]
                decoded = tokenizer.decode([first_id])
                entries.append({
                    "form": form,
                    "token_id": first_id,
                    "decoded": decoded,
                    "all_ids": token_ids,
                })
        report[concept] = entries
    return report
