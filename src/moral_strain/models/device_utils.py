"""
Device detection and selection utilities.

Handles auto-detection of CUDA, MPS, and CPU backends with
graceful fallbacks and informative logging.
"""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def get_device(requested: str = "auto") -> torch.device:
    """Resolve a device string to a torch.device.
    
    Args:
        requested: One of "auto", "cuda", "mps", "cpu".
        
    Returns:
        Resolved torch.device.
    """
    if requested == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Auto-detected CUDA: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Auto-detected Apple MPS")
        else:
            device = torch.device("cpu")
            logger.info("Falling back to CPU")
    elif requested == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    elif requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("MPS requested but not available, falling back to CPU")
            device = torch.device("cpu")
        else:
            device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    return device


def get_dtype(requested: str = "auto", device: Optional[torch.device] = None) -> torch.dtype:
    """Resolve a dtype string to a torch.dtype.
    
    Args:
        requested: One of "auto", "float16", "bfloat16", "float32".
        device: Target device (affects auto selection).
        
    Returns:
        Resolved torch.dtype.
    """
    if requested == "auto":
        if device is not None and device.type == "cuda":
            # Prefer bfloat16 on Ampere+, else float16
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        elif device is not None and device.type == "mps":
            # MPS + float16 causes NaN/garbage on many models (including Qwen)
            # float32 is the only reliable dtype on Apple Silicon
            return torch.float32
        else:
            return torch.float32
    
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return dtype_map.get(requested, torch.float32)


def empty_device_cache(device: Optional[torch.device] = None) -> None:
    """Best-effort empty the allocator cache for the active device.

    Use between examples in gradient-tracking inner loops to keep peak
    memory bounded, especially on MPS where fragmentation can OOM the
    private pool well before total memory is exhausted.
    """
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        return
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def device_summary(device: torch.device) -> dict:
    """Get a summary dict of the device configuration.
    
    Args:
        device: torch.device to summarize.
        
    Returns:
        Dict with device info.
    """
    info = {
        "device_type": device.type,
        "device_str": str(device),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_mem / 1e9, 2
        )
    return info
