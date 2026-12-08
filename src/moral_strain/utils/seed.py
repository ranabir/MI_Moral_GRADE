"""
Deterministic seeding utilities.

Sets seeds for Python, NumPy, PyTorch (CPU + CUDA + MPS) to ensure
reproducibility across runs and platforms.
"""

import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility.
    
    Args:
        seed: Integer seed value. Default 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # MPS doesn't have a separate seed API; torch.manual_seed covers it
        pass
    
    # Deterministic algorithms where possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variable for hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_seed_from_config(config: dict) -> int:
    """Extract seed from a config dict with fallback.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Seed value, defaulting to 42.
    """
    experiment = config.get("experiment", {})
    return experiment.get("seed", 42)
