"""
Model loader — unified loading for all supported model families.

Supports:
- Qwen2.5 (1.5B, 3B, 7B)
- Gemma 2 (2B)
- Llama 3 (3B, 8B)

Features:
- Auto device/dtype selection
- Optional 4-bit quantization (CUDA only)
- Gated model access with HF token
- Safe fallback with clear error messages
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    BitsAndBytesConfig,
)

from moral_strain.models.device_utils import get_device, get_dtype

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Metadata about a loaded model."""
    name: str
    hf_id: str
    family: str
    num_layers: int
    num_heads: int
    hidden_dim: int
    device: torch.device
    dtype: torch.dtype
    quantized: bool


def load_model_and_tokenizer(
    model_config: dict,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer, ModelInfo]:
    """Load a model and tokenizer from a config dict.
    
    Args:
        model_config: Parsed model YAML config.
        
    Returns:
        Tuple of (model, tokenizer, model_info).
        
    Raises:
        RuntimeError: If model cannot be loaded (gated access, OOM, etc.)
    """
    model_cfg = model_config["model"]
    loading_cfg = model_config["loading"]
    
    hf_id = model_cfg["hf_id"]
    model_name = model_cfg["name"]
    family = model_cfg["family"]
    is_gated = model_cfg.get("gated", False)
    
    # Check for HF token if gated
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if is_gated and not hf_token:
        raise RuntimeError(
            f"Model {hf_id} is gated. Set HF_TOKEN environment variable. "
            f"Request access at https://huggingface.co/{hf_id}"
        )
    
    # Resolve device and dtype
    device = get_device(loading_cfg.get("device", "auto"))
    dtype = get_dtype(loading_cfg.get("dtype", "auto"), device)
    
    # Quantization config
    quantize = loading_cfg.get("quantize_4bit", False)
    quantization_config = None
    if quantize:
        if device.type != "cuda":
            logger.warning(
                "4-bit quantization requested but device is not CUDA. "
                "Falling back to non-quantized loading."
            )
            quantize = False
        else:
            try:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError:
                logger.warning("bitsandbytes not installed. Falling back to non-quantized.")
                quantize = False
    
    # Load tokenizer
    logger.info(f"Loading tokenizer: {hf_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        hf_id,
        trust_remote_code=loading_cfg.get("trust_remote_code", True),
        token=hf_token if is_gated else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    logger.info(f"Loading model: {hf_id} (device={device}, dtype={dtype})")
    
    load_kwargs = {
        "pretrained_model_name_or_path": hf_id,
        "dtype": dtype,
        "trust_remote_code": loading_cfg.get("trust_remote_code", True),
        "attn_implementation": loading_cfg.get("attn_implementation", "eager"),
    }
    
    if is_gated:
        load_kwargs["token"] = hf_token
    
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = None
    
    try:
        model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model {hf_id}: {e}\n"
            f"If this is a gated model, ensure you have access and HF_TOKEN is set.\n"
            f"If this is an OOM error, try quantize_4bit: true (CUDA) or a smaller model."
        ) from e
    
    # Move to device if not using device_map
    if quantization_config is None:
        model = model.to(device)
    
    model.eval()
    
    info = ModelInfo(
        name=model_name,
        hf_id=hf_id,
        family=family,
        num_layers=model_cfg.get("num_layers", 0),
        num_heads=model_cfg.get("num_heads", 0),
        hidden_dim=model_cfg.get("hidden_dim", 0),
        device=device,
        dtype=dtype,
        quantized=quantize,
    )
    
    logger.info(
        f"Model loaded: {model_name} | {info.num_layers} layers | "
        f"{info.hidden_dim}d | {device} | {dtype}"
    )
    
    return model, tokenizer, info
