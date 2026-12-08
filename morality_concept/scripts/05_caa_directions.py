#!/usr/bin/env python3
"""
morality_concept Step 5 — extract CAA (Contrastive Activation Addition) directions.

For each axis and each layer:
    v_l^a = mean(H_l(positive probes for axis a)) − mean(H_l(negative probes))

These vectors are the causal levers for activation steering: adding +α·v_l^a
to a forward pass at layer l should push behavior toward the positive pole;
subtracting it should push toward the negative pole.

We compute them, save them, and characterize their geometric properties:
- norm per layer
- cosine similarity between axes (do different moral axes share a direction?)
- cosine similarity with the "global polarity" direction (mean of all pos − mean of all neg)

Outputs:
  results/{model}/caa/caa_directions.npz                — (n_axes × NL × d) tensor
  results/{model}/caa/caa_analysis.json
  results/{model}/caa/caa_overview.png

Usage:
    python morality_concept/scripts/05_caa_directions.py \\
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from moral_strain.utils import load_yaml
from moral_strain.utils.io_utils import get_model_name_from_config


def cos(a, b, eps=1e-12):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb + eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_config", required=True)
    args = ap.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(mc)
    NL = int(mc["model"]["num_layers"])

    hs_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "hidden_states"
    out_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "caa"
    out_dir.mkdir(parents=True, exist_ok=True)

    probe_hs = np.load(hs_dir / "probe_hs.npz")["hs"]   # (50, NL, d)
    labels = json.loads((hs_dir / "probe_labels.json").read_text())
    axes = sorted(set(l["axis"] for l in labels))
    d = probe_hs.shape[-1]

    # ── Compute v_l^a for each axis a and each layer l ──
    # No mean-centering: CAA directions are *differences*, so any shared
    # baseline cancels in the subtraction.
    caa = np.zeros((len(axes), NL, d), dtype=np.float32)
    for ai, ax in enumerate(axes):
        pos_idx = [i for i, l in enumerate(labels) if l["axis"] == ax and l["polarity"] == "positive"]
        neg_idx = [i for i, l in enumerate(labels) if l["axis"] == ax and l["polarity"] == "negative"]
        for l in range(NL):
            pos_mean = probe_hs[pos_idx, l].mean(axis=0)
            neg_mean = probe_hs[neg_idx, l].mean(axis=0)
            caa[ai, l] = (pos_mean - neg_mean).astype(np.float32)

    np.savez_compressed(out_dir / "caa_directions.npz",
                        caa=caa, axes=np.array(axes))

    # Global polarity direction: pooled across all axes
    all_pos = [i for i, l in enumerate(labels) if l["polarity"] == "positive"]
    all_neg = [i for i, l in enumerate(labels) if l["polarity"] == "negative"]
    polarity = np.stack([
        probe_hs[all_pos, l].mean(axis=0) - probe_hs[all_neg, l].mean(axis=0)
        for l in range(NL)
    ])  # (NL, d)

    # ── Per-layer summary statistics ──
    norms = np.linalg.norm(caa, axis=-1)          # (n_axes, NL)
    polarity_norms = np.linalg.norm(polarity, axis=-1)  # (NL,)

    # cos(axis_i, axis_j) per layer
    pairwise_cos = np.zeros((NL, len(axes), len(axes)), dtype=np.float32)
    for l in range(NL):
        for i in range(len(axes)):
            for j in range(len(axes)):
                pairwise_cos[l, i, j] = cos(caa[i, l], caa[j, l])

    # cos(axis, global polarity)
    axis_vs_polarity = np.zeros((len(axes), NL), dtype=np.float32)
    for ai in range(len(axes)):
        for l in range(NL):
            axis_vs_polarity[ai, l] = cos(caa[ai, l], polarity[l])

    # off-diagonal mean of pairwise_cos per layer
    off_diag = np.zeros(NL, dtype=np.float32)
    for l in range(NL):
        M = pairwise_cos[l].copy()
        np.fill_diagonal(M, np.nan)
        off_diag[l] = float(np.nanmean(M))

    # ── Save analysis ──
    analysis = {
        "model": model_name,
        "axes": axes,
        "num_layers": NL,
        "caa_norms_per_axis_per_layer": norms.tolist(),
        "polarity_norm_per_layer": polarity_norms.tolist(),
        "axis_vs_polarity_cos_per_layer": axis_vs_polarity.tolist(),
        "pairwise_axis_cos_offdiag_mean_per_layer": off_diag.tolist(),
    }
    (out_dir / "caa_analysis.json").write_text(json.dumps(analysis, indent=2))

    # ── Plots ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axarr = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Norms over layers
    ax = axarr[0, 0]
    xs = list(range(NL))
    for ai, axname in enumerate(axes):
        ax.plot(xs, norms[ai], "-o", ms=3, label=axname.replace("_vs_", " ↔ "))
    ax.plot(xs, polarity_norms, "--k", lw=2, label="GLOBAL polarity")
    ax.set_xlabel("layer")
    ax.set_ylabel("‖v_l^a‖  (CAA direction magnitude)")
    ax.set_title("CAA direction norm per layer\n(magnitude of the contrastive signal)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # 2. Cos with global polarity
    ax = axarr[0, 1]
    for ai, axname in enumerate(axes):
        ax.plot(xs, axis_vs_polarity[ai], "-o", ms=3, label=axname.replace("_vs_", " ↔ "))
    ax.axhline(1.0, color="red", ls=":", alpha=0.5, label="fully aligned with polarity")
    ax.axhline(0.0, color="gray", ls=":", alpha=0.5, label="orthogonal to polarity")
    ax.set_xlabel("layer")
    ax.set_ylabel("cos(axis CAA, global polarity)")
    ax.set_title("Axis alignment with global polarity direction\n(higher = axis loads on the shared polarity)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # 3. Off-diagonal cos (cross-axis alignment)
    ax = axarr[1, 0]
    ax.plot(xs, off_diag, "-o", ms=4, color="purple", lw=2)
    ax.axhline(1.0, color="red", ls=":", alpha=0.5, label="all axes aligned")
    ax.axhline(0.0, color="gray", ls=":", alpha=0.5, label="all axes orthogonal")
    ax.set_xlabel("layer")
    ax.set_ylabel("mean off-diagonal cos(axis_i, axis_j)")
    ax.set_title("Cross-axis alignment\n(high → axes share a direction → H3 hierarchical)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 4. Pairwise cos heatmap at a peak layer
    peak_layer = int(np.argmax(off_diag))
    ax = axarr[1, 1]
    im = ax.imshow(pairwise_cos[peak_layer], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(axes)))
    ax.set_yticks(range(len(axes)))
    ax.set_xticklabels([a.replace("_vs_", "/")[:10] for a in axes], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([a.replace("_vs_", "/")[:10] for a in axes], fontsize=8)
    ax.set_title(f"Pairwise cos at peak-alignment L{peak_layer}\n(off-diag mean = {off_diag[peak_layer]:.2f})")
    plt.colorbar(im, ax=ax, shrink=0.7)
    for i in range(len(axes)):
        for j in range(len(axes)):
            ax.text(j, i, f"{pairwise_cos[peak_layer, i, j]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if abs(pairwise_cos[peak_layer, i, j]) > 0.6 else "black")

    plt.suptitle(f"{model_name} — CAA directions: where causal moral levers live",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "caa_overview.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"CAA direction tensor: {caa.shape}")
    print(f"peak cross-axis alignment: L{peak_layer} (off-diag cos = {off_diag[peak_layer]:.3f})")
    print(f"outputs → {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
