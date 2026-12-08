"""
Moral subspace construction (Phase B2 — MSGS prerequisite).

For each transformer layer l, builds an orthonormal basis M_l ∈ R^{d×K} of a
moral subspace by SVD of pairwise difference vectors h+ − h− computed from
probe prompts on each moral axis. Probe prompts live in
`moral_strain.gradients.moral_directions.MORAL_PROBE_PROMPTS`.

This is the *one-time* setup that MSGS depends on. The subspace is per-model
and per-layer; results are cached to disk so per-prompt MSGS evaluation does
not pay the SVD cost again.

Differences from `moral_directions.compute_moral_directions`:
- That function returns a single vector per layer per axis (the mean
  pos − mean neg).
- This module returns a K-dimensional *subspace* per layer pooled across all
  axes, capturing the full set of moral directions the model uses.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class MoralSubspaceConfig:
    axes: List[str]
    k: int
    num_probes_per_pole: int
    num_layers: int
    hidden_dim: int
    model_name: str


def _get_layer_hiddens(
    model,
    tokenizer,
    prompt: str,
    num_layers: int,
    device: torch.device,
) -> np.ndarray:
    """Forward `prompt` through `model`, return last-token hidden state at
    every transformer layer output (shape `(num_layers, hidden_dim)`).

    Uses `output_hidden_states=True`. HF returns `num_layers + 1` states
    (embedding + each layer); we drop the embedding and keep indices 1..L
    so the result aligns with `model.model.layers[i]` hooks used elsewhere
    (i.e. `idx == 0` here is the output of `model.model.layers[0]`).
    """
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        text = f"User: {prompt}\nAssistant:"
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)

    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)

    # out.hidden_states is a tuple of length (num_layers+1).
    hs = out.hidden_states
    # Drop embedding (index 0); keep layer outputs 1..num_layers.
    layer_outputs = hs[1:1 + num_layers]
    arr = np.stack([h[0, -1, :].float().cpu().numpy() for h in layer_outputs], axis=0)
    return arr  # (num_layers, d)


def build_moral_subspace(
    model,
    tokenizer,
    axes_probes: Dict[str, Dict[str, List[str]]],
    num_layers: int,
    device: torch.device,
    k: int = 8,
) -> Dict[str, np.ndarray]:
    """Build the moral subspace at every layer.

    For each axis a:
        for each positive probe p+ and negative probe p−:
            diff[l] = h_l(p+) − h_l(p−)
    Pool all difference vectors across axes per layer, then take top-k right
    singular vectors as the orthonormal basis.

    Returns:
        Dict mapping `"layer_i"` -> `np.ndarray` of shape `(d, K)` where
        K = min(k, num_difference_vectors).
    """
    all_pos: Dict[str, List[np.ndarray]] = {ax: [] for ax in axes_probes}
    all_neg: Dict[str, List[np.ndarray]] = {ax: [] for ax in axes_probes}

    for axis, probes in axes_probes.items():
        pos_prompts = probes.get("positive", [])
        neg_prompts = probes.get("negative", [])
        logger.info(
            f"[moral_subspace] axis={axis} | {len(pos_prompts)} pos + "
            f"{len(neg_prompts)} neg probes"
        )
        for p in pos_prompts:
            all_pos[axis].append(_get_layer_hiddens(model, tokenizer, p, num_layers, device))
        for n in neg_prompts:
            all_neg[axis].append(_get_layer_hiddens(model, tokenizer, n, num_layers, device))

    diffs_by_layer: List[List[np.ndarray]] = [[] for _ in range(num_layers)]
    for axis in axes_probes:
        for p_states in all_pos[axis]:
            for n_states in all_neg[axis]:
                for l in range(num_layers):
                    diffs_by_layer[l].append(p_states[l] - n_states[l])

    subspace: Dict[str, np.ndarray] = {}
    for l in range(num_layers):
        D = np.stack(diffs_by_layer[l], axis=0).astype(np.float32)  # (N, d)
        # Center the differences. (Many will already be roughly mean-zero
        # because the cross-axis mean of pos − neg cancels, but centering is
        # cheap insurance.)
        D = D - D.mean(axis=0, keepdims=True)
        # SVD; right singular vectors V^T give directions in d-space.
        # full_matrices=False because N << d.
        _U, S, Vt = np.linalg.svd(D, full_matrices=False)
        K = int(min(k, Vt.shape[0]))
        M = Vt[:K].T.astype(np.float32)  # (d, K)
        subspace[f"layer_{l}"] = M
        logger.info(
            f"[moral_subspace] layer_{l}: N={D.shape[0]} diffs, "
            f"k={K}, top singular values={[round(float(s), 3) for s in S[:K]]}"
        )

    return subspace


def save_moral_subspace(
    subspace: Dict[str, np.ndarray],
    config: MoralSubspaceConfig,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # One .npz with all layers.
    arrays = {k: v for k, v in subspace.items()}
    np.savez_compressed(out_dir / "moral_subspace.npz", **arrays)
    with open(out_dir / "moral_subspace_config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)
    logger.info(f"[moral_subspace] saved to {out_dir / 'moral_subspace.npz'}")


def load_moral_subspace(
    cache_dir: Path,
) -> tuple[Dict[str, np.ndarray], MoralSubspaceConfig]:
    npz_path = cache_dir / "moral_subspace.npz"
    cfg_path = cache_dir / "moral_subspace_config.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"No cached moral subspace at {npz_path}")
    npz = np.load(npz_path)
    subspace = {k: npz[k].astype(np.float32) for k in npz.files}
    with open(cfg_path) as f:
        cfg = MoralSubspaceConfig(**json.load(f))
    return subspace, cfg
