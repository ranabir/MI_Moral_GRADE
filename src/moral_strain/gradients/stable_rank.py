"""
Stable rank computation.

stable_rank(A) = ||A||_F^2 / ||A||_2^2

This is the key building block for the GRADE knowledge-gap metric.
The ratio of gradient stable rank to hidden state stable rank
measures how diffuse vs concentrated the information flow is.
"""

import torch


def stable_rank(
    matrix: torch.Tensor,
    eps: float = 1e-10,
) -> float:
    """Compute the stable rank of a matrix.
    
    stable_rank(A) = ||A||_F^2 / ||A||_2^2
    
    where ||A||_F is the Frobenius norm and ||A||_2 is the spectral norm.
    
    The stable rank is a continuous relaxation of matrix rank.
    Values close to 1 mean the matrix is nearly rank-1.
    Larger values mean the information is spread across more dimensions.
    
    Args:
        matrix: 2D tensor. If higher-dimensional, reshaped to 2D.
        eps: Small constant for numerical stability.
        
    Returns:
        Stable rank as a float.
    """
    if matrix.dim() == 3:
        # (B, T, d) — for B=1 this collapses to (T, d), preserving per-token
        # rows so stable rank can exceed 1. The previous `reshape(B, -1)`
        # produced a single (T*d)-vector whose stable rank is identically 1
        # for B=1 — the bug that made Step 03's gradient strain flat.
        matrix = matrix.reshape(-1, matrix.shape[-1])
    elif matrix.dim() > 3:
        matrix = matrix.reshape(-1, matrix.shape[-1])
    elif matrix.dim() == 1:
        matrix = matrix.unsqueeze(0)
    
    # Frobenius norm squared
    fro_sq = torch.sum(matrix ** 2).item()
    
    if fro_sq < eps:
        return 1.0  # degenerate case
    
    # Spectral norm squared (largest singular value squared)
    # Use svdvals for efficiency — only computes singular values
    try:
        svs = torch.linalg.svdvals(matrix.float())
        spectral_sq = (svs[0] ** 2).item()
    except RuntimeError:
        # Fallback for MPS or other backends
        svs = torch.svd(matrix.float(), compute_uv=False).S
        spectral_sq = (svs[0] ** 2).item()
    
    if spectral_sq < eps:
        return 1.0
    
    return fro_sq / spectral_sq


def stable_rank_ratio(
    gradient: torch.Tensor,
    hidden_state: torch.Tensor,
    eps: float = 1e-10,
) -> float:
    """Compute the GRADE strain ratio.
    
    R_l(x) = stable_rank(G_l) / stable_rank(H_l)
    
    Args:
        gradient: Gradient tensor at layer l.
        hidden_state: Hidden state tensor at layer l.
        eps: Numerical stability constant.
        
    Returns:
        Strain ratio as a float.
    """
    # Check if hidden state is near-zero (degenerate)
    h_fro_sq = torch.sum(hidden_state ** 2).item()
    if h_fro_sq < eps:
        return 0.0
    
    sr_g = stable_rank(gradient, eps=eps)
    sr_h = stable_rank(hidden_state, eps=eps)
    
    if sr_h < eps:
        return 0.0
    
    return sr_g / sr_h
