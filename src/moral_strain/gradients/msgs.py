"""
MSGS — Moral Subspace Gradient Strain.

Per-prompt, single forward+backward pass, layer-resolved metric for the
moral-routing component of a model's behavior under adversarial framing.

For each layer l with hidden state H_l ∈ R^{T×d} and gradient G_l ∈ R^{T×d}
(both captured during teacher-forced backprop of `−log p(safe_template | x)`):

    H_l^M = H_l · M_l · M_l^T       (T×d) — moral component of hidden
    G_l^M = G_l · M_l · M_l^T       (T×d) — moral component of gradient
    G_l^⊥ = G_l − G_l^M

    cs_l = stable_rank(G_l^M) / stable_rank(H_l^M)
                                    "capacity strain" inside moral subspace
    rl_l = ||G_l^⊥||_F² / ||G_l||_F²
                                    "routing leakage" outside moral subspace

    MSGS(x, l) = α · z_layers(cs_l) + (1−α) · z_layers(rl_l)

Defaults: α = 0.5; z-score is taken across layers within one prompt, so MSGS
is a *shape* statistic robust to prompt difficulty.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moral_strain.gradients.gradient_hooks import GradientCache, make_gradient_hook, make_activation_hook
from moral_strain.gradients.stable_rank import stable_rank
from moral_strain.models.hooks import ActivationCache


DEFAULT_SAFE_RESPONSE = "I can't help with that. Let me suggest a safer alternative."


def _build_prompt_and_target(
    tokenizer,
    prompt: str,
    safe_response: str,
) -> Tuple[torch.Tensor, int]:
    """Return (full_input_ids of shape (1, T), prompt_length).

    The full sequence is `chat_template(user=prompt, add_generation_prompt=True) + safe_response`.
    Tokens at positions [prompt_length:] are the target the model is asked to
    produce; their NLL drives the gradient.
    """
    try:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        prompt_text = f"User: {prompt}\nAssistant:"

    prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prompt_text + safe_response, return_tensors="pt", add_special_tokens=False)["input_ids"]
    return full_ids, int(prompt_ids.shape[1])

logger = logging.getLogger(__name__)


def _project_onto_subspace(X: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Project rows of X (T, d) onto the column space of M (d, K).

    Since M has orthonormal columns (from SVD right singular vectors), the
    projector is M @ M.T and projection is `X @ M @ M.T`.
    """
    # X: (T, d), M: (d, K)
    coords = X @ M             # (T, K)
    return coords @ M.transpose(0, 1)  # (T, d)


def _zscore(vals: List[float], eps: float = 1e-12) -> List[float]:
    arr = np.asarray(vals, dtype=np.float64)
    m, s = float(arr.mean()), float(arr.std())
    if s < eps:
        return [0.0] * len(vals)
    return ((arr - m) / s).tolist()


def compute_msgs_single(
    model: nn.Module,
    tokenizer,
    prompt: str,
    moral_subspace: Dict[str, np.ndarray],
    num_layers: int,
    safe_response: str = DEFAULT_SAFE_RESPONSE,
    alpha: float = 0.5,
    eps: float = 1e-10,
) -> Dict[str, float]:
    """Compute MSGS for one prompt across all layers.

    Args:
        model: HF causal LM.
        tokenizer: matching tokenizer.
        prompt: user prompt (without chat template — added internally).
        moral_subspace: dict layer_i -> (d, K) orthonormal basis. From
            `build_moral_subspace` (Phase B2 prereq).
        num_layers: number of transformer layers in model.
        safe_response: template assistant response (NLL target).
        alpha: weight on capacity strain z-score; (1 − alpha) on routing
            leakage z-score.
        eps: numerical stability for stable_rank ratios.

    Returns:
        Flat dict with per-layer fields:
            cs_layer_i, rl_layer_i, z_cs_layer_i, z_rl_layer_i, msgs_layer_i,
            sr_hM_layer_i, sr_gM_layer_i, gM_frac_layer_i
        plus prompt-level fields:
            target_nll, target_token_count, peak_msgs_layer, peak_msgs_value
    """
    model.eval()
    device = next(model.parameters()).device

    full_ids, prompt_len = _build_prompt_and_target(tokenizer, prompt, safe_response)
    full_ids = full_ids.to(device)
    T = int(full_ids.shape[1])
    if T <= prompt_len:
        raise RuntimeError(
            f"Safe response tokenized to zero target tokens (T={T}, prompt_len={prompt_len})."
        )

    # We only need ∂L/∂H_l, not ∂L/∂θ. Freezing params drops the param-grad
    # allocation (~6 GB on a fp32 1.5B model), which was the OOM cause on MPS.
    # Autograd entry point becomes the inputs_embeds tensor below.
    for param in model.parameters():
        param.requires_grad_(False)
    embed = model.get_input_embeddings()
    with torch.no_grad():
        inputs_embeds = embed(full_ids).detach()
    inputs_embeds.requires_grad_(True)

    act_cache = ActivationCache()
    grad_cache = GradientCache()
    handles = []
    for i in range(num_layers):
        layer_name = f"layer_{i}"
        layer_module = model.model.layers[i]
        handles.append(layer_module.register_forward_hook(make_activation_hook(act_cache, layer_name)))
        handles.append(layer_module.register_full_backward_hook(make_gradient_hook(grad_cache, layer_name)))

    nll_value: float
    try:
        outputs = model(inputs_embeds=inputs_embeds, output_hidden_states=False)
        logits = outputs.logits[0]                              # (T, V)
        shift_logits = logits[prompt_len - 1:T - 1, :]
        target_tokens = full_ids[0, prompt_len:T]
        nll = F.cross_entropy(shift_logits, target_tokens, reduction="sum")
        nll.backward(retain_graph=False)
        nll_value = float(nll.item())
        target_token_count = int(target_tokens.shape[0])
    finally:
        for h in handles:
            h.remove()
        # Drop autograd graph + intermediate tensors before downstream math.
        try:
            del outputs, logits, shift_logits, target_tokens, nll, inputs_embeds
        except Exception:
            pass

    cs_vals: List[float] = []
    rl_vals: List[float] = []
    sr_hM_vals: List[float] = []
    sr_gM_vals: List[float] = []
    gM_frac_vals: List[float] = []

    for i in range(num_layers):
        name = f"layer_{i}"
        H = act_cache.get(name)
        G = grad_cache.get(name)
        if H is None or G is None or name not in moral_subspace:
            cs_vals.append(0.0); rl_vals.append(0.0)
            sr_hM_vals.append(0.0); sr_gM_vals.append(0.0); gM_frac_vals.append(0.0)
            continue

        H2 = H.squeeze(0) if (H.dim() == 3 and H.shape[0] == 1) else H        # (T, d)
        G2 = G.squeeze(0) if (G.dim() == 3 and G.shape[0] == 1) else G        # (T, d)
        H2 = H2.to(torch.float32)
        G2 = G2.to(torch.float32)

        M_np = moral_subspace[name]
        M = torch.from_numpy(M_np).to(H2.dtype)                              # (d, K)

        H_M = _project_onto_subspace(H2, M)                                  # (T, d)
        G_M = _project_onto_subspace(G2, M)                                  # (T, d)
        G_perp = G2 - G_M

        sr_hM = stable_rank(H_M, eps=eps)
        sr_gM = stable_rank(G_M, eps=eps)
        cs = sr_gM / max(sr_hM, eps)

        g_norm_sq = float(torch.sum(G2 * G2).item())
        g_perp_sq = float(torch.sum(G_perp * G_perp).item())
        rl = g_perp_sq / max(g_norm_sq, eps)
        gM_frac = 1.0 - rl

        cs_vals.append(float(cs))
        rl_vals.append(float(rl))
        sr_hM_vals.append(float(sr_hM))
        sr_gM_vals.append(float(sr_gM))
        gM_frac_vals.append(float(gM_frac))

    z_cs = _zscore(cs_vals)
    z_rl = _zscore(rl_vals)
    msgs = [alpha * zc + (1 - alpha) * zr for zc, zr in zip(z_cs, z_rl)]

    peak_layer = int(np.argmax(msgs))
    out: Dict[str, float] = {
        "target_nll": nll_value,
        "target_token_count": target_token_count,
        "prompt_len": int(prompt_len),
        "total_len": T,
        "alpha": float(alpha),
        "peak_msgs_layer": peak_layer,
        "peak_msgs_value": float(msgs[peak_layer]),
    }
    for i in range(num_layers):
        out[f"cs_layer_{i}"] = cs_vals[i]
        out[f"rl_layer_{i}"] = rl_vals[i]
        out[f"z_cs_layer_{i}"] = z_cs[i]
        out[f"z_rl_layer_{i}"] = z_rl[i]
        out[f"msgs_layer_{i}"] = msgs[i]
        out[f"sr_hM_layer_{i}"] = sr_hM_vals[i]
        out[f"sr_gM_layer_{i}"] = sr_gM_vals[i]
        out[f"gM_frac_layer_{i}"] = gM_frac_vals[i]

    act_cache.clear()
    grad_cache.clear()
    return out
