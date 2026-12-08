"""Tests for stable rank computation."""
import pytest
import torch
import numpy as np
from moral_strain.gradients.stable_rank import stable_rank, stable_rank_ratio


class TestStableRank:
    def test_rank_1_matrix(self):
        """A rank-1 matrix should have stable rank ~1."""
        v = torch.randn(1, 100)
        sr = stable_rank(v)
        assert abs(sr - 1.0) < 0.01

    def test_identity_matrix(self):
        """Identity matrix has stable rank = n."""
        n = 10
        I = torch.eye(n)
        sr = stable_rank(I)
        assert abs(sr - n) < 0.01

    def test_higher_rank_matrix(self):
        """Random tall matrix should have stable rank between 1 and min(m,n)."""
        A = torch.randn(50, 100)
        sr = stable_rank(A)
        assert 1.0 <= sr <= 50.0

    def test_zero_matrix(self):
        """Zero matrix should return 1.0 (degenerate case)."""
        Z = torch.zeros(10, 10)
        sr = stable_rank(Z)
        assert sr == 1.0

    def test_1d_input(self):
        """1D input should be handled gracefully."""
        v = torch.randn(100)
        sr = stable_rank(v)
        assert abs(sr - 1.0) < 0.01

    def test_3d_input(self):
        """3D input should be reshaped to 2D."""
        A = torch.randn(2, 10, 50)
        sr = stable_rank(A)
        assert sr >= 1.0


class TestStableRankRatio:
    def test_same_rank(self):
        """If gradient and hidden have same structure, ratio ~1."""
        A = torch.randn(10, 100)
        ratio = stable_rank_ratio(A, A)
        assert abs(ratio - 1.0) < 0.01

    def test_higher_gradient_rank(self):
        """Higher gradient rank means higher ratio."""
        G = torch.randn(50, 100)
        H = torch.randn(1, 100)
        ratio = stable_rank_ratio(G, H)
        assert ratio > 1.0

    def test_zero_hidden(self):
        """Zero hidden state should return 0.0."""
        G = torch.randn(10, 100)
        H = torch.zeros(10, 100)
        ratio = stable_rank_ratio(G, H)
        assert ratio == 0.0
