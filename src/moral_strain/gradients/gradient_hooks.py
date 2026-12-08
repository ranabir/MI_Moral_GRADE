"""
Gradient hooks for capturing per-layer gradient signals.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class GradientCache:
    """Stores gradients captured during backward pass."""
    
    def __init__(self):
        self._grads: Dict[str, torch.Tensor] = {}
    
    def store(self, name: str, tensor: torch.Tensor) -> None:
        self._grads[name] = tensor.detach().cpu()
    
    def get(self, name: str) -> Optional[torch.Tensor]:
        return self._grads.get(name)
    
    def keys(self) -> list:
        return list(self._grads.keys())
    
    def clear(self) -> None:
        self._grads.clear()


def make_gradient_hook(cache: GradientCache, name: str):
    """Create a backward hook that captures gradient output."""
    def hook(module, grad_input, grad_output):
        if isinstance(grad_output, tuple) and len(grad_output) > 0:
            cache.store(name, grad_output[0])
        elif isinstance(grad_output, torch.Tensor):
            cache.store(name, grad_output)
    return hook


def make_activation_hook(cache, name: str):
    """Create a forward hook that captures layer output."""
    def hook(module, input, output):
        if isinstance(output, tuple):
            cache.store(name, output[0])
        else:
            cache.store(name, output)
    return hook
