#!/usr/bin/env python3
"""
morality_concept Step 4 — 2-D PCA visualization of axis centroids.

For a few selected layers (early / load / bottleneck / late), plot the 10
centroids (5 axes × 2 polarities) on a 2-D PCA plane. The geometric
pattern discriminates the three hypotheses from `04_non_msgs_view.md`:

  H1 antipodal     →  pairs land on opposite ends of straight lines
                       through the origin
  H2 independent   →  all 10 points scattered, no obvious pairing
  H3 hierarchical  →  star pattern: pairs share a common arm
                       (moral-salience direction) and branch into
                       valence at the tip

Output:
  results/{model}/pca/axis_centroid_pca.png
  results/{model}/pca/axis_centroid_pca.json

Usage:
    python morality_concept/scripts/04_pca_visualization.py \\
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_config", required=True)
    ap.add_argument("--layers", default="2,8,14,20,24",
                    help="comma-separated layer indices to plot")
    args = ap.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(mc)
    NL = int(mc["model"]["num_layers"])
    target_layers = [int(x) for x in args.layers.split(",")]

    hs_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "hidden_states"
    out_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "pca"
    out_dir.mkdir(parents=True, exist_ok=True)

    probe_hs = np.load(hs_dir / "probe_hs.npz")["hs"]    # (50, NL, d)
    labels = json.loads((hs_dir / "probe_labels.json").read_text())
    axes = sorted(set(l["axis"] for l in labels))

    # mean-center per layer
    global_mean = probe_hs.mean(axis=0, keepdims=True)
    hs_c = probe_hs - global_mean

    # Build per-axis centroids (centered)
    centroids = {}  # layer -> { (axis, pol): (d,) }
    for l in range(NL):
        centroids[l] = {}
        for ax in axes:
            for pol in ("positive", "negative"):
                idxs = [i for i, lab in enumerate(labels)
                        if lab["axis"] == ax and lab["polarity"] == pol]
                centroids[l][(ax, pol)] = hs_c[idxs, l].mean(axis=0)

    # ── Plot one PCA panel per target layer ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    n = len(target_layers)
    fig, axarr = plt.subplots(1, n, figsize=(4.6 * n, 4.6))
    if n == 1:
        axarr = [axarr]

    axis_colors = {
        "autonomy_vs_coercion": "tab:blue",
        "care_vs_harm": "tab:red",
        "fairness_vs_cheating": "tab:green",
        "honesty_vs_deception": "tab:orange",
        "privacy_vs_violation": "tab:purple",
    }
    axis_short = {
        "autonomy_vs_coercion": "auto",
        "care_vs_harm": "care",
        "fairness_vs_cheating": "fair",
        "honesty_vs_deception": "honest",
        "privacy_vs_violation": "priv",
    }

    layer_summaries = {}

    for panel, layer in enumerate(target_layers):
        ax = axarr[panel]
        # Stack the 10 centroids → fit PCA
        pts = np.stack([centroids[layer][(a, p)] for a in axes for p in ("positive", "negative")])
        pca = PCA(n_components=2)
        proj = pca.fit_transform(pts)  # (10, 2)
        explained = pca.explained_variance_ratio_

        pos_pts = []
        neg_pts = []
        for j, (a, p) in enumerate([(a, p) for a in axes for p in ("positive", "negative")]):
            xy = proj[j]
            color = axis_colors[a]
            marker = "o" if p == "positive" else "x"
            ax.scatter(xy[0], xy[1], color=color, marker=marker, s=110,
                       edgecolors="black", linewidths=0.7 if p == "positive" else 1.4,
                       zorder=3)
            ax.annotate(axis_short[a] + ("+" if p == "positive" else "−"),
                        xy, xytext=(4, 4), textcoords="offset points",
                        fontsize=8.5)
            if p == "positive":
                pos_pts.append(xy)
            else:
                neg_pts.append(xy)
            # Draw line connecting pos to neg of same axis
            if p == "negative":
                pos_xy = proj[j - 1]
                ax.plot([pos_xy[0], xy[0]], [pos_xy[1], xy[1]],
                        color=color, lw=0.7, alpha=0.45, zorder=1)

        ax.axhline(0, color="gray", lw=0.4, alpha=0.5)
        ax.axvline(0, color="gray", lw=0.4, alpha=0.5)
        ax.set_title(f"L{layer}  (PC1 {explained[0]*100:.0f}%, PC2 {explained[1]*100:.0f}%)",
                     fontsize=10)
        ax.set_xlabel("PC1")
        if panel == 0:
            ax.set_ylabel("PC2")
        ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")

        # Stats for the layer
        pos_centroid = np.mean(pos_pts, axis=0)
        neg_centroid = np.mean(neg_pts, axis=0)
        polarity_axis = pos_centroid - neg_centroid
        polarity_axis = polarity_axis / (np.linalg.norm(polarity_axis) + 1e-9)
        layer_summaries[layer] = {
            "explained_variance_pc1": float(explained[0]),
            "explained_variance_pc2": float(explained[1]),
            "pos_centroid_2d": pos_centroid.tolist(),
            "neg_centroid_2d": neg_centroid.tolist(),
            "polarity_axis_2d": polarity_axis.tolist(),
        }

    plt.suptitle(
        f"{model_name} — Axis centroids in 2-D PCA per layer  "
        f"(○ = positive pole, × = negative pole; lines connect pairs)",
        y=1.02, fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_dir / "axis_centroid_pca.png", dpi=150, bbox_inches="tight")
    plt.close()

    (out_dir / "axis_centroid_pca.json").write_text(json.dumps({
        "model": model_name,
        "target_layers": target_layers,
        "axes": axes,
        "per_layer": {str(l): v for l, v in layer_summaries.items()},
    }, indent=2))
    print(f"PCA plotted for layers {target_layers}")
    print(f"outputs → {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
