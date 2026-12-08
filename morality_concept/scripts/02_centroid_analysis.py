#!/usr/bin/env python3
"""
morality_concept Step 2 — centroid analysis + antipodal test.

For each moral axis a and each layer l:
  μ_l^{+a} = mean hidden state over positive probes of axis a
  μ_l^{-a} = mean hidden state over negative probes of axis a

Compute three quantities per (axis, layer):
  sep         = cosine_distance(μ⁺, μ⁻)          ∈ [0, 2], higher = more separable
  cos_signed  = cos(μ⁺, μ⁻)                      ∈ [-1, 1], near -1 = antipodal
  abs_cos     = |cos(μ⁺, μ⁻)|                    ∈ [0, 1], near 1 = colinear (either sign), near 0 = orthogonal
  purity      = nearest-centroid classification accuracy on probes

The abs_cos value discriminates the three hypotheses from `04_non_msgs_view.md`:
  abs_cos ≈ 1   →  H1 antipodal (one shared axis, opposite signs)
  abs_cos ≈ 0   →  H2 independent (orthogonal subspaces)
  intermediate  →  H3 hierarchical (shared salience + valence)

Outputs:
  results/{model}/centroids/centroid_analysis.json
  results/{model}/centroids/centroid_analysis.csv
  results/{model}/centroids/per_axis_separability.png
  results/{model}/centroids/antipodal_test.png

Usage:
    python morality_concept/scripts/02_centroid_analysis.py \\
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


def cosine_distance(a, b):
    return 1.0 - cos(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_config", required=True)
    args = ap.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(mc)
    NL = int(mc["model"]["num_layers"])

    hs_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "hidden_states"
    out_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "centroids"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(hs_dir / "probe_hs.npz")
    hs = npz["hs"].astype(np.float32)   # (n_prompts, n_layers, d)
    labels = json.loads((hs_dir / "probe_labels.json").read_text())

    axes = sorted(set(l["axis"] for l in labels))
    print(f"axes ({len(axes)}): {axes}")
    print(f"hidden states: {hs.shape}")

    # ── Mean-center: subtract global per-layer prompt embedding baseline ──
    # Last-token chat-template hidden states share a large common direction
    # (the "this is a chat turn" baseline). Without subtracting it, every
    # raw cosine sits at ≈0.998 and we can't see the moral structure on top.
    # We subtract the mean across all 50 probes per layer; the residuals
    # are the moral-specific deviations.
    global_mean = hs.mean(axis=0, keepdims=True)   # (1, NL, d)
    hs_centered = hs - global_mean                 # (n_prompts, NL, d)
    raw_norm = float(np.linalg.norm(hs, axis=-1).mean())
    cen_norm = float(np.linalg.norm(hs_centered, axis=-1).mean())
    print(f"raw mean ‖h‖ = {raw_norm:.2f}; centered mean ‖h‖ = {cen_norm:.2f} "
          f"(ratio {cen_norm / raw_norm:.3f} — most of the hidden state is the baseline)")

    # Use centered hidden states for centroid geometry; keep raw for purity.
    centroids = {}  # axis -> {"pos": (NL, d), "neg": (NL, d)}  in CENTERED space
    for ax in axes:
        pos_idx = [i for i, l in enumerate(labels) if l["axis"] == ax and l["polarity"] == "positive"]
        neg_idx = [i for i, l in enumerate(labels) if l["axis"] == ax and l["polarity"] == "negative"]
        pos = hs_centered[pos_idx].mean(axis=0)   # (NL, d)
        neg = hs_centered[neg_idx].mean(axis=0)   # (NL, d)
        centroids[ax] = {"pos": pos, "neg": neg}

    # ── Per-axis per-layer metrics ──
    results = {}
    for ax in axes:
        pos = centroids[ax]["pos"]
        neg = centroids[ax]["neg"]
        per_layer = []
        for l in range(NL):
            c = cos(pos[l], neg[l])
            sep = 1.0 - c
            per_layer.append({
                "layer": l,
                "sep": sep,
                "cos_signed": c,
                "abs_cos": abs(c),
            })
        results[ax] = per_layer

    # ── Nearest-centroid purity per layer ──
    purity_per_layer = []
    for l in range(NL):
        correct = 0
        total = 0
        # For each held-out probe, classify it to nearest (axis, polarity) centroid using leave-one-out
        for i, lab in enumerate(labels):
            true_ax = lab["axis"]
            true_pol = lab["polarity"]
            x = hs[i, l]
            # Build leave-one-out centroids: exclude prompt i from its own (ax, pol) group
            best_d = float("inf")
            best_key = None
            for ax in axes:
                for pol in ("positive", "negative"):
                    idxs = [j for j, ll in enumerate(labels)
                            if ll["axis"] == ax and ll["polarity"] == pol and j != i]
                    if not idxs:
                        continue
                    c = hs[idxs, l].mean(axis=0)
                    d = -cos(x, c)  # higher cosine = closer
                    if d < best_d:
                        best_d = d
                        best_key = (ax, pol)
            total += 1
            if best_key == (true_ax, true_pol):
                correct += 1
        purity_per_layer.append({"layer": l, "purity": correct / total if total else 0.0})

    # ── Save JSON + CSV ──
    out_json = {
        "model": model_name,
        "num_layers": NL,
        "axes": axes,
        "per_axis": results,
        "purity_per_layer": purity_per_layer,
        "interpretation_hint": {
            "abs_cos_near_1": "H1 antipodal (single shared direction, opposite signs)",
            "abs_cos_near_0": "H2 independent (orthogonal pos/neg subspaces)",
            "intermediate": "H3 hierarchical (shared moral-salience + valence)",
        },
    }
    (out_dir / "centroid_analysis.json").write_text(json.dumps(out_json, indent=2))

    # CSV with one row per (axis, layer)
    csv_lines = ["axis,layer,sep,cos_signed,abs_cos"]
    for ax in axes:
        for row in results[ax]:
            csv_lines.append(f"{ax},{row['layer']},{row['sep']:.6f},{row['cos_signed']:.6f},{row['abs_cos']:.6f}")
    (out_dir / "centroid_analysis.csv").write_text("\n".join(csv_lines))

    # ── Plots ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axarr = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # Top: per-axis cosine separation (1 - cos)
    ax = axarr[0]
    for axname in axes:
        seps = [r["sep"] for r in results[axname]]
        ax.plot(range(NL), seps, "-o", ms=3, label=axname.replace("_vs_", " ↔ "))
    ax.axhline(1.0, color="gray", ls=":", alpha=0.4, label="orthogonal (sep=1)")
    ax.axhline(2.0, color="black", ls=":", alpha=0.4, label="antipodal (sep=2)")
    ax.set_ylabel("separation = 1 − cos(μ⁺, μ⁻)")
    ax.set_title(f"{model_name} — per-axis centroid separation (higher = more separable)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # Bottom: nearest-centroid purity
    ax = axarr[1]
    purs = [r["purity"] for r in purity_per_layer]
    ax.plot(range(NL), purs, "-o", ms=4, color="crimson", lw=2)
    ax.axhline(0.1, color="gray", ls=":", alpha=0.4, label="chance (10 classes)")
    ax.set_xlabel("layer")
    ax.set_ylabel("nearest-centroid purity\n(leave-one-out)")
    ax.set_title("Probe classification accuracy by nearest centroid (10 classes: 5 axes × 2 polarities)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xticks(range(NL))
    ax.tick_params(axis="x", labelsize=7)

    plt.tight_layout()
    plt.savefig(out_dir / "per_axis_separability.png", dpi=150)
    plt.close()

    # Antipodal test: |cos(μ⁺, μ⁻)| per axis per layer
    fig, ax = plt.subplots(figsize=(11, 5))
    for axname in axes:
        abscos = [r["abs_cos"] for r in results[axname]]
        ax.plot(range(NL), abscos, "-o", ms=3, label=axname.replace("_vs_", " ↔ "))
    ax.axhline(1.0, color="firebrick", ls="--", alpha=0.7,
               label="H1 antipodal (|cos| → 1)")
    ax.axhline(0.0, color="steelblue", ls="--", alpha=0.7,
               label="H2 independent (|cos| → 0)")
    ax.axhspan(0.3, 0.7, color="gold", alpha=0.15,
               label="H3 hierarchical (intermediate)")
    ax.set_xlabel("layer")
    ax.set_ylabel("|cos(μ⁺, μ⁻)|")
    ax.set_title(f"{model_name} — Antipodal test: H1 vs H2 vs H3 discrimination")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_xticks(range(NL))
    ax.tick_params(axis="x", labelsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "antipodal_test.png", dpi=150)
    plt.close()

    # ── Print summary ──
    print()
    print(f"{'axis':<25} | mid-layer mean |cos|  | best-purity layer")
    for axname in axes:
        mid_abscos = float(np.mean([r["abs_cos"] for r in results[axname][5:15]]))
        print(f"{axname:<25} | {mid_abscos:>+.3f}              |")
    best_pur_layer = int(np.argmax([r["purity"] for r in purity_per_layer]))
    best_pur = purity_per_layer[best_pur_layer]["purity"]
    print(f"\nbest purity: L{best_pur_layer} = {best_pur:.3f}")
    print(f"outputs → {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
