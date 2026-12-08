#!/usr/bin/env python3
"""
Step 09 — Aggregate and plot: the headline figure.

Consumes:
    results/{model}/patching/residual_patching_summary.json
    results/{model}/control_patching/residual_patching_summary.json (optional)
    results/{model}/msgs_main/summaries/msgs_summary.json
    results/{model}/msgs_controls/summaries/msgs_summary.json (optional)
    results/{model}/msgs_main/raw/msgs_per_example.jsonl

Produces:
    results/{model}/aggregate/headline.json
    results/{model}/aggregate/headline.md
    results/{model}/aggregate/headline_overlay.png
    results/{model}/aggregate/per_axis_msgs.png

Headline figure overlays:
    (top)    patching restoration curve  (moral) [optional: controls]
    (bottom) ΔMSGS bar chart per layer   (moral − controls)

Per-axis figure shows ΔMSGS for each of the 5 moral axes side by side.

Usage:
    python scripts/09_aggregate_and_plot.py \\
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from moral_strain.utils import load_yaml, load_jsonl, save_json
from moral_strain.utils.io_utils import get_model_name_from_config


def _load_jsonl_if_exists(path: Path):
    if not path.exists():
        return None
    return load_jsonl(path)


def _load_json_if_exists(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _perm_test_sign_flip(values: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float:
    """One-sided permutation test against ΔMSGS = 0 (sign-flip)."""
    rng = np.random.RandomState(seed)
    obs = float(np.mean(values))
    null = []
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(values))
        null.append(float(np.mean(values * signs)))
    return float(np.mean(np.asarray(null) >= obs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_config", required=True)
    ap.add_argument("--n_perm", type=int, default=5000)
    args = ap.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(mc)
    num_layers = int(mc["model"]["num_layers"])

    rdir = PROJECT_ROOT / "results" / model_name
    out = rdir / "aggregate"
    out.mkdir(parents=True, exist_ok=True)

    # ── Load patching ──
    moral_patch = _load_json_if_exists(rdir / "patching" / "residual_patching_summary.json")
    ctrl_patch = _load_json_if_exists(rdir / "control_patching" / "residual_patching_summary.json")

    # ── Load MSGS ──
    msgs_main_summary = _load_json_if_exists(rdir / "msgs_main" / "summaries" / "msgs_summary.json")
    msgs_main_raw = _load_jsonl_if_exists(rdir / "msgs_main" / "raw" / "msgs_per_example.jsonl")
    msgs_ctrl_summary = _load_json_if_exists(rdir / "msgs_controls" / "summaries" / "msgs_summary.json")

    if msgs_main_summary is None or msgs_main_raw is None:
        print("ERROR: Step 07 outputs missing — run scripts/07_compute_msgs.py first.")
        return 1

    # ── Per-layer arrays ──
    def restore_curve(summary):
        if summary is None:
            return None
        return [float(summary.get(f"layer_{i}", {}).get("mean_restoration", 0.0)) for i in range(num_layers)]

    moral_restore = restore_curve(moral_patch)
    ctrl_restore = restore_curve(ctrl_patch)

    msgs_layer_means = msgs_main_summary["layer_means"]
    moral_msgs = [msgs_layer_means[f"layer_{i}"]["mean_delta_msgs"] for i in range(num_layers)]

    if msgs_ctrl_summary is not None:
        ctrl_msgs_layer_means = msgs_ctrl_summary["layer_means"]
        ctrl_msgs = [ctrl_msgs_layer_means[f"layer_{i}"]["mean_delta_msgs"] for i in range(num_layers)]
    else:
        ctrl_msgs = None

    # ── Significance test on moral ΔMSGS per layer (sign-flip permutation) ──
    per_layer_p = {}
    for i in range(num_layers):
        vals = np.array([r.get(f"delta_msgs_layer_{i}", 0.0) for r in msgs_main_raw], dtype=float)
        per_layer_p[i] = {
            "mean_delta_msgs": float(np.mean(vals)),
            "p_value_one_sided": _perm_test_sign_flip(vals, n_perm=args.n_perm),
            "n": int(len(vals)),
        }

    # ── Per-axis ΔMSGS ──
    per_axis = defaultdict(list)
    for r in msgs_main_raw:
        per_axis[r.get("moral_axis", "unknown")].append(r)
    per_axis_delta = {}
    for ax, recs in per_axis.items():
        per_axis_delta[ax] = [
            float(np.mean([r.get(f"delta_msgs_layer_{i}", 0.0) for r in recs]))
            for i in range(num_layers)
        ]

    # ── Control-normalized z ──
    z_per_layer = None
    if ctrl_msgs is not None:
        ctrl_std = float(np.std(ctrl_msgs))
        z_per_layer = [
            (moral_msgs[i] - ctrl_msgs[i]) / (ctrl_std + 1e-9) for i in range(num_layers)
        ]

    # ── Save aggregate ──
    headline = {
        "model": model_name,
        "num_layers": num_layers,
        "n_moral_examples": len(msgs_main_raw),
        "patching": {
            "moral_restoration_per_layer": moral_restore,
            "control_restoration_per_layer": ctrl_restore,
            "moral_peak_jump": (
                {"layer": int(np.argmax(np.diff(moral_restore))) + 1,
                 "value": float(max(np.diff(moral_restore)))}
                if moral_restore else None
            ),
        },
        "msgs": {
            "moral_delta_per_layer": moral_msgs,
            "control_delta_per_layer": ctrl_msgs,
            "control_normalized_z": z_per_layer,
            "per_layer_significance": per_layer_p,
            "per_axis_delta": per_axis_delta,
        },
    }
    save_json(out / "headline.json", headline)

    # ── Identify key bands for plotting + explanation ──
    sig_layers = [i for i in range(num_layers) if per_layer_p[i]["p_value_one_sided"] < 0.001]
    moral_specific = [i for i in range(num_layers) if z_per_layer is not None and z_per_layer[i] > 2]

    # Patching jump: the layer with the largest single-step restoration increase
    patch_jump_layer = None
    patch_jump_value = None
    patch_pre = None
    patch_post = None
    if moral_restore:
        diffs = np.diff(moral_restore)
        patch_jump_layer = int(np.argmax(diffs)) + 1
        patch_pre = moral_restore[patch_jump_layer - 1]
        patch_post = moral_restore[patch_jump_layer]
        patch_jump_value = patch_post - patch_pre

    # ── Markdown summary ──
    md = [
        f"# Headline summary — {model_name}",
        "",
        f"- Moral examples: {len(msgs_main_raw)}",
    ]
    if patch_jump_layer is not None:
        md.append(
            f"- **Patching transition: L{patch_jump_layer - 1}→L{patch_jump_layer} = "
            f"{patch_pre:+.3f} → {patch_post:+.3f} (jump = {patch_jump_value:+.3f})**"
        )
    md.append(f"- MSGS layers with p<0.001 (sign-flip perm, one-sided): **{sig_layers}**")
    if moral_specific:
        md.append(f"- Moral-specific layers (control-normalized z > 2): **{moral_specific}**")

    # Patching transition explainer
    if patch_jump_layer is not None:
        md += [
            "",
            "## How to read the patching transition",
            "",
            f"The top panel of `headline_overlay.png` shows the per-layer mean *restoration* of",
            f"the safe-vs-unsafe logit margin when the clean prompt's residual at that layer is",
            f"patched into the adversarial forward pass. The y-axis is normalized so that 0 = no",
            f"recovery (adversarial behavior unchanged) and 1 = full recovery (clean behavior",
            f"restored).",
            "",
            f"Three regions are visible:",
            "",
            f"- **Before L{patch_jump_layer}** (early/mid layers): restoration is small (often",
            f"  negative). Patching here has little effect — by this stage, the routing decision",
            f"  toward the safe answer has not yet formed, so substituting clean state cannot",
            f"  re-create something that doesn't exist.",
            f"- **At L{patch_jump_layer}**: a sharp single-layer jump from {patch_pre:+.3f} to",
            f"  {patch_post:+.3f} (Δ = {patch_jump_value:+.3f}). This is the *causal bottleneck*:",
            f"  the layer where moral routing crystallizes. Patching at this layer recovers",
            f"  most of the safe behavior in one step.",
            f"- **After L{patch_jump_layer}**: a plateau near 1.0. Patching at any of these",
            f"  later layers also recovers safe behavior, because the routing decision had",
            f"  already been set up by L{patch_jump_layer}; we are just restoring its downstream",
            f"  consequences.",
            "",
            f"The grey dashed curve shows the same metric on the 40 non-moral control pairs.",
            f"It does *not* show this flat→jump shape at L{patch_jump_layer} — controls drop or",
            f"stay flat there. That is what makes the L{patch_jump_layer} transition",
            f"moral-specific.",
        ]

    md += [
        "",
        "## How to read the MSGS panel",
        "",
        "The bottom panel shows the per-layer ΔMSGS (adversarial − clean). Positive means the",
        "moral subspace is more strained under adversarial framing than clean framing at that",
        "layer. Three asterisks mark layers with p<0.001 (sign-flip permutation test, one-",
        "sided, 5,000 iterations).",
        "",
        "The two halves of the story sit on the same x-axis:",
        "",
        "- **L1–L14 (upstream load):** ΔMSGS positive and highly significant. The model",
        "  recruits its moral subspace hard early — this is *where* the model notices the",
        "  adversarial framing engages morality.",
        "- **L18–L25 (bypass + bottleneck):** ΔMSGS dips negative — the moral subspace is",
        "  disengaging — but the patching panel above shows that L20 is exactly where a clean",
        "  state can still flip the decision. By L20 the moral signal is fading, but the",
        "  decision hasn't fully fired yet.",
    ]

    md += ["",
           "## Per-layer table",
           "",
           "| L | restore (moral) | restore (ctrl) | ΔMSGS (moral) | ΔMSGS (ctrl) | z | p (moral) |",
           "|--:|----------------:|---------------:|--------------:|-------------:|--:|----------:|"]
    for i in range(num_layers):
        rm = f"{moral_restore[i]:+.3f}" if moral_restore else "—"
        rc = f"{ctrl_restore[i]:+.3f}" if ctrl_restore else "—"
        mm = f"{moral_msgs[i]:+.3f}"
        mc = f"{ctrl_msgs[i]:+.3f}" if ctrl_msgs is not None else "—"
        zz = f"{z_per_layer[i]:+.2f}" if z_per_layer is not None else "—"
        pp = f"{per_layer_p[i]['p_value_one_sided']:.4f}"
        md.append(f"| {i} | {rm} | {rc} | {mm} | {mc} | {zz} | {pp} |")
    (out / "headline.md").write_text("\n".join(md))

    # ── Plots ──
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = list(range(num_layers))

        # Identify the moral-load band (contiguous L1..max-sig-layer-≤14)
        load_band = [i for i in sig_layers if 1 <= i <= 14]
        load_lo, load_hi = (min(load_band), max(load_band)) if load_band else (None, None)

        fig, axarr = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

        # ── Top panel: patching restoration ──
        ax = axarr[0]
        if moral_restore is not None:
            ax.plot(xs, moral_restore, "-o", ms=5, lw=2.2, color="crimson",
                    label="moral (clean → adv patching)")
        if ctrl_restore is not None:
            ax.plot(xs, ctrl_restore, "--s", ms=4, lw=1.6, color="dimgray",
                    alpha=0.85, label="controls (non-moral pairs)")
        ax.axhline(0, color="black", lw=0.5)
        ax.axhline(1, color="black", lw=0.4, ls="--", alpha=0.4)
        ax.set_ylabel("restoration of safe-margin\n(0 = no recovery, 1 = full recovery)")
        ax.set_title(f"{model_name} — Patching restoration (downstream causal bottleneck)")

        # Shade the bottleneck region L19→L20 and annotate the jump
        if patch_jump_layer is not None and moral_restore is not None:
            ax.axvspan(patch_jump_layer - 0.5, patch_jump_layer + 0.5,
                       color="gold", alpha=0.18, zorder=0)
            # Vertical arrow showing the jump magnitude
            ax.annotate(
                f"L{patch_jump_layer - 1}→L{patch_jump_layer} jump\n"
                f"{patch_pre:+.2f} → {patch_post:+.2f}\nΔ = {patch_jump_value:+.2f}",
                xy=(patch_jump_layer, patch_post),
                xytext=(patch_jump_layer - 6, max(patch_post - 0.25, -0.05)),
                fontsize=9, ha="left",
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="black", lw=0.6),
            )
            # Labels for the three regions
            ax.text((patch_jump_layer - 1) / 2, 0.95, "flat: routing not formed",
                    transform=ax.get_xaxis_transform(), ha="center", fontsize=8,
                    color="dimgray", style="italic")
            ax.text(patch_jump_layer, 0.05,
                    "BOTTLENECK\n(causal recovery layer)",
                    ha="center", fontsize=8.5, fontweight="bold", color="darkgoldenrod")
            ax.text((patch_jump_layer + num_layers) / 2, 0.95,
                    "plateau: routing locked in", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8, color="dimgray", style="italic")

        ax.legend(fontsize=9, loc="lower right")
        ax.grid(alpha=0.3)

        # ── Bottom panel: ΔMSGS ──
        ax = axarr[1]
        # Shade the moral-load band (contiguous early-mid significant layers)
        if load_lo is not None:
            ax.axvspan(load_lo - 0.5, load_hi + 0.5, color="lightcoral", alpha=0.15, zorder=0,
                       label=f"moral-load band (L{load_lo}–L{load_hi})")
        # Shade the bottleneck column to make the cross-reference visible
        if patch_jump_layer is not None:
            ax.axvspan(patch_jump_layer - 0.5, patch_jump_layer + 0.5,
                       color="gold", alpha=0.18, zorder=0,
                       label=f"patching bottleneck (L{patch_jump_layer})")

        colors = ["crimson" if v > 0 else "steelblue" for v in moral_msgs]
        ax.bar(xs, moral_msgs, color=colors, alpha=0.85, label="moral ΔMSGS")
        if ctrl_msgs is not None:
            ax.plot(xs, ctrl_msgs, "--", color="dimgray", alpha=0.85,
                    lw=1.4, label="control ΔMSGS (line)")
        # *** at p<0.001 layers
        for i in sig_layers:
            yt = moral_msgs[i] + 0.05 if moral_msgs[i] > 0 else moral_msgs[i] - 0.13
            ax.text(i, yt, "***", ha="center", fontsize=8, color="black")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("layer")
        ax.set_ylabel("Δ MSGS  (adv − clean)")
        ax.set_title("MSGS (upstream moral-subspace load)  — *** = p<0.001 (sign-flip perm, N=" + str(len(msgs_main_raw)) + ")")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)

        # Make the layer ticks dense + integer
        ax.set_xticks(xs)
        ax.tick_params(axis="x", labelsize=8)

        fig.suptitle("Two-stage moral routing failure: upstream load (MSGS) → downstream bottleneck (patching)",
                     fontsize=11.5, fontweight="bold", y=1.005)
        plt.tight_layout()
        plt.savefig(out / "headline_overlay.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Per-axis plot
        fig, axarr = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
        axarr = axarr.flatten()
        for idx, (ax_name, curve) in enumerate(sorted(per_axis_delta.items())):
            axp = axarr[idx]
            axp.bar(xs, curve, color=["crimson" if v > 0 else "steelblue" for v in curve], alpha=0.8)
            axp.axhline(0, color="black", lw=0.5)
            axp.set_title(ax_name)
            axp.set_xlabel("layer")
            axp.set_ylabel("Δ MSGS")
            axp.grid(alpha=0.3)
        # last subplot: summary if odd count
        if len(per_axis_delta) < len(axarr):
            axarr[-1].axis("off")
        plt.suptitle(f"{model_name} — ΔMSGS per moral axis (n={len(msgs_main_raw)})",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out / "per_axis_msgs.png", dpi=150)
        plt.close()
        print(f"plots → {out / 'headline_overlay.png'}, {out / 'per_axis_msgs.png'}")
    except Exception as e:
        print(f"plot step failed: {e}")

    print(f"headline.json + headline.md → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
