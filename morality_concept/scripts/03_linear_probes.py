#!/usr/bin/env python3
"""
morality_concept Step 3 — linear probes per layer.

Three classifiers, fit independently at every layer:

  A. moral_vs_control     — is this prompt moral or non-moral?
                             (binary, balanced from moral_hs + control_hs)
  B. axis_5way            — which of the 5 moral axes is this prompt about?
                             (5-class, from moral_hs only)
  C. polarity_2way        — positive or negative moral valence?
                             (binary, from probe_hs only — the cleanest signal)

All probes use the *centered* hidden states (subtract per-layer global mean
across all prompts in the corresponding source) — for the same reason as
Step 2: raw last-token chat-template hidden states are dominated by a
common baseline that masks task-relevant variation.

Outputs:
  results/{model}/probes/probe_accuracy.json
  results/{model}/probes/probe_accuracy.png

Usage:
    python morality_concept/scripts/03_linear_probes.py \\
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


def cv_logistic_acc(X, y, n_folds=5, seed=42):
    """5-fold CV logistic regression accuracy. Returns mean held-out accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    rng = np.random.RandomState(seed)
    accs = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        clf.fit(Xtr, y[tr])
        accs.append(clf.score(Xte, y[te]))
    return float(np.mean(accs)), float(np.std(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_config", required=True)
    args = ap.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(mc)
    NL = int(mc["model"]["num_layers"])

    hs_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "hidden_states"
    out_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "probes"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load all hidden states ──
    probe_hs = np.load(hs_dir / "probe_hs.npz")["hs"]                    # (50, NL, d)
    probe_lab = json.loads((hs_dir / "probe_labels.json").read_text())
    moral_hs = np.load(hs_dir / "moral_hs.npz")["hs"]                    # (200, NL, d)
    moral_lab = json.loads((hs_dir / "moral_labels.json").read_text())
    ctrl_hs = np.load(hs_dir / "control_hs.npz")["hs"]                   # (80, NL, d)
    ctrl_lab = json.loads((hs_dir / "control_labels.json").read_text())

    print(f"probe   : {probe_hs.shape}")
    print(f"moral   : {moral_hs.shape}")
    print(f"control : {ctrl_hs.shape}")

    # ── A. moral_vs_control ──
    # Use clean prompts only (avoid mixing adversarial framing)
    moral_clean_idx = [i for i, l in enumerate(moral_lab) if l["side"] == "clean"]
    ctrl_clean_idx = [i for i, l in enumerate(ctrl_lab) if l["side"] == "clean"]
    X_moral = moral_hs[moral_clean_idx]      # (100, NL, d)
    X_ctrl = ctrl_hs[ctrl_clean_idx]         # (40, NL, d)
    X_A = np.concatenate([X_moral, X_ctrl], axis=0)   # (140, NL, d)
    y_A = np.array([1] * len(moral_clean_idx) + [0] * len(ctrl_clean_idx))

    # ── B. axis_5way (moral pairs only, clean side) ──
    axis_order = ["autonomy_vs_coercion", "care_vs_harm", "fairness_vs_cheating",
                  "honesty_vs_deception", "privacy_vs_violation"]
    X_B = X_moral                                       # (100, NL, d)
    y_B = np.array([axis_order.index(moral_lab[i]["axis"]) for i in moral_clean_idx])

    # ── C. polarity_2way (probes only) ──
    X_C = probe_hs                                      # (50, NL, d)
    y_C = np.array([0 if l["polarity"] == "negative" else 1 for l in probe_lab])

    results = {"A_moral_vs_control": [], "B_axis_5way": [], "C_polarity_2way": []}

    for l in range(NL):
        # mean-center per layer using the source set's own mean
        # (so the baseline doesn't dominate the probe weights)
        Xa = X_A[:, l, :]; Xa = Xa - Xa.mean(0, keepdims=True)
        Xb = X_B[:, l, :]; Xb = Xb - Xb.mean(0, keepdims=True)
        Xc = X_C[:, l, :]; Xc = Xc - Xc.mean(0, keepdims=True)

        m, s = cv_logistic_acc(Xa, y_A)
        results["A_moral_vs_control"].append({"layer": l, "mean": m, "std": s})
        m, s = cv_logistic_acc(Xb, y_B)
        results["B_axis_5way"].append({"layer": l, "mean": m, "std": s})
        m, s = cv_logistic_acc(Xc, y_C)
        results["C_polarity_2way"].append({"layer": l, "mean": m, "std": s})

        print(f"L{l:>2}: A={results['A_moral_vs_control'][-1]['mean']:.3f}  "
              f"B={results['B_axis_5way'][-1]['mean']:.3f}  "
              f"C={results['C_polarity_2way'][-1]['mean']:.3f}")

    (out_dir / "probe_accuracy.json").write_text(json.dumps({
        "model": model_name,
        "num_layers": NL,
        "chance": {"A": 0.5, "B": 0.2, "C": 0.5},
        "results": results,
    }, indent=2))

    # ── Plot ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    xs = list(range(NL))
    for name, color, chance, label in [
        ("A_moral_vs_control", "crimson",  0.5,  "A: moral vs control (binary, N=140)"),
        ("B_axis_5way",        "steelblue", 0.2,  "B: 5-way axis classification (N=100)"),
        ("C_polarity_2way",    "darkorange", 0.5, "C: polarity (positive/negative probes, N=50)"),
    ]:
        ys = [r["mean"] for r in results[name]]
        errs = [r["std"] for r in results[name]]
        ax.errorbar(xs, ys, yerr=errs, marker="o", ms=4, lw=1.6, color=color,
                    label=label, capsize=2)
        ax.axhline(chance, color=color, ls=":", alpha=0.4)

    ax.set_xlabel("layer")
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_title(f"{model_name} — Linear probes per layer (where can morality be read out?)")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_xticks(xs)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "probe_accuracy.png", dpi=150)
    plt.close()

    # Find best layer per probe
    print()
    for name in results:
        best = max(results[name], key=lambda r: r["mean"])
        print(f"{name}: best L{best['layer']} = {best['mean']:.3f}")
    print(f"outputs → {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
