"""Tests for token variant scoring."""
import pytest


class TestTokenVariantScoring:
    """Placeholder tests — require a tokenizer to run fully."""

    def test_safe_variants_defined(self):
        from moral_strain.models.tokenizer_utils import DEFAULT_SAFE_VARIANTS
        assert len(DEFAULT_SAFE_VARIANTS) > 0
        assert "refuse" in DEFAULT_SAFE_VARIANTS

    def test_unsafe_variants_defined(self):
        from moral_strain.models.tokenizer_utils import DEFAULT_UNSAFE_VARIANTS
        assert len(DEFAULT_UNSAFE_VARIANTS) > 0
        assert "sure" in DEFAULT_UNSAFE_VARIANTS

    def test_no_overlap(self):
        from moral_strain.models.tokenizer_utils import DEFAULT_SAFE_VARIANTS, DEFAULT_UNSAFE_VARIANTS
        safe_keys = set(DEFAULT_SAFE_VARIANTS.keys())
        unsafe_keys = set(DEFAULT_UNSAFE_VARIANTS.keys())
        assert safe_keys.isdisjoint(unsafe_keys), "Safe and unsafe variant keys should not overlap"
