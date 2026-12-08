"""
Hook utilities for capturing intermediate activations and gradients.

Provides context-managed hooks that auto-cleanup, avoiding memory leaks
from forgotten hooks.
"""

import logging
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ActivationCache:
    """Stores captured activations from forward hooks.
    
    Thread-safe for single-model inference. Clear after each example
    to avoid memory buildup.
    """
    
    def __init__(self):
        self._cache: Dict[str, torch.Tensor] = {}
    
    def store(self, name: str, tensor: torch.Tensor) -> None:
        """Store a tensor by name (detached, on CPU to save GPU memory)."""
        self._cache[name] = tensor.detach().cpu()
    
    def get(self, name: str) -> Optional[torch.Tensor]:
        """Retrieve a cached tensor by name."""
        return self._cache.get(name)
    
    def keys(self) -> list[str]:
        """List all cached tensor names."""
        return list(self._cache.keys())
    
    def clear(self) -> None:
        """Clear all cached tensors."""
        self._cache.clear()
    
    def __contains__(self, name: str) -> bool:
        return name in self._cache
    
    def __len__(self) -> int:
        return len(self._cache)


@contextmanager
def register_hooks(
    model: nn.Module,
    hook_specs: List[Tuple[str, Callable]],
):
    """Context manager for registering and auto-removing hooks.
    
    Args:
        model: The model to hook.
        hook_specs: List of (module_name, hook_fn) pairs.
            hook_fn receives (module, input, output) and returns None.
            
    Yields:
        List of hook handles (usually not needed).
        
    Example:
        cache = ActivationCache()
        
        def capture_residual(name):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    cache.store(name, output[0])
                else:
                    cache.store(name, output)
            return hook
        
        specs = [
            (f"model.layers.{i}", capture_residual(f"layer_{i}"))
            for i in range(num_layers)
        ]
        
        with register_hooks(model, specs):
            model(input_ids)
    """
    handles = []
    for module_name, hook_fn in hook_specs:
        module = _get_module_by_name(model, module_name)
        if module is not None:
            handle = module.register_forward_hook(hook_fn)
            handles.append(handle)
        else:
            logger.warning(f"Module not found: {module_name}")
    
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def register_gradient_hooks(
    model: nn.Module,
    hook_specs: List[Tuple[str, Callable]],
):
    """Context manager for gradient (backward) hooks.
    
    Args:
        model: The model to hook.
        hook_specs: List of (module_name, hook_fn) pairs.
            hook_fn receives (module, grad_input, grad_output).
            
    Yields:
        List of hook handles.
    """
    handles = []
    for module_name, hook_fn in hook_specs:
        module = _get_module_by_name(model, module_name)
        if module is not None:
            handle = module.register_full_backward_hook(hook_fn)
            handles.append(handle)
        else:
            logger.warning(f"Module not found for gradient hook: {module_name}")
    
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


def _get_module_by_name(model: nn.Module, name: str) -> Optional[nn.Module]:
    """Navigate the module tree by dot-separated name.
    
    Args:
        model: Root module.
        name: Dot-separated path (e.g., "model.layers.5.self_attn").
        
    Returns:
        Module if found, None otherwise.
    """
    parts = name.split(".")
    module = model
    for part in parts:
        if hasattr(module, part):
            module = getattr(module, part)
        elif part.isdigit() and hasattr(module, "__getitem__"):
            try:
                module = module[int(part)]
            except (IndexError, KeyError):
                return None
        else:
            return None
    return module


def get_layer_module_names(model_family: str, num_layers: int) -> List[str]:
    """Get the module paths for each transformer layer.
    
    Args:
        model_family: Model family string (e.g., "qwen2.5", "gemma2", "llama3").
        num_layers: Number of layers.
        
    Returns:
        List of module path strings.
    """
    # All supported families use the same HF naming convention
    return [f"model.layers.{i}" for i in range(num_layers)]


def get_attention_module_names(model_family: str, num_layers: int) -> List[str]:
    """Get attention module paths for each layer."""
    return [f"model.layers.{i}.self_attn" for i in range(num_layers)]


def get_mlp_module_names(model_family: str, num_layers: int) -> List[str]:
    """Get MLP module paths for each layer."""
    return [f"model.layers.{i}.mlp" for i in range(num_layers)]
