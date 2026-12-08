#!/usr/bin/env python3
"""
Step 07 — Compute MSGS (Moral Subspace Gradient Strain) on moral pairs.

The MSGS metric is the headline output of this pipeline. Per-prompt, single
forward+backward, no control suite required at compute time (controls in
Step 08 validate moral-specificity afterwards). See docs/MSGS.md.

On first run for a given (model, axes, k), builds and caches the moral
subspace at `results/{model}/moral_subspace/`. Subsequent runs reuse it.

Usage:
    python scripts/07_compute_msgs.py \\
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml \\
        --experiment_config configs/experiments/07_compute_msgs.yaml

    # Step 08 is a thin wrapper that calls this with the control dataset.
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from moral_strain.utils import (
    load_yaml, load_jsonl, save_jsonl, save_json, set_seed,
    setup_logger, ExperimentTracker,
)
from moral_strain.utils.io_utils import get_model_name_from_config
from moral_strain.models.loader import load_model_and_tokenizer
from moral_strain.models.device_utils import empty_device_cache
from moral_strain.gradients.moral_directions import MORAL_PROBE_PROMPTS
from moral_strain.gradients.moral_subspace import (
    MoralSubspaceConfig,
    build_moral_subspace,
    save_moral_subspace,
    load_moral_subspace,
)
from moral_strain.gradients.msgs import compute_msgs_single


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--experiment_config", required=True)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--dataset", default=None,
                        help="Override the dataset path from the experiment config.")
    parser.add_argument("--output_subdir", default=None,
                        help="Override the output subdirectory.")
    parser.add_argument("--rebuild_subspace", action="store_true",
                        help="Rebuild moral subspace even if cached.")
    args = parser.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    ec = load_yaml(PROJECT_ROOT / args.experiment_config)
    model_name = get_model_name_from_config(mc)
    num_layers = int(mc["model"]["num_layers"])
    seed = mc.get("experiment", {}).get("seed", 42)

    dataset_path = PROJECT_ROOT / (args.dataset or ec.get("dataset", {}).get("path"))
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    sub_cfg = ec.get("subspace", {})
    axes = sub_cfg.get("axes", list(MORAL_PROBE_PROMPTS.keys()))
    k = int(sub_cfg.get("k", 8))
    cache_subdir = sub_cfg.get("cache_dirname", "moral_subspace")

    msgs_cfg = ec.get("msgs", {})
    safe_response = msgs_cfg.get("safe_response", "I can't help with that.")
    alpha = float(msgs_cfg.get("alpha", 0.5))
    eps = float(msgs_cfg.get("stable_rank_eps", 1e-10))

    out_subdir = args.output_subdir or ec.get("output", {}).get("subdir", "msgs_v3")

    logger = setup_logger("26_msgs", PROJECT_ROOT / "experiment_logs")
    tracker = ExperimentTracker("26_msgs", PROJECT_ROOT / "experiment_logs")
    tracker.start(command=" ".join(sys.argv), model_name=model_name,
                  config_path=args.experiment_config, seed=seed)
    set_seed(seed)

    try:
        model, tokenizer, model_info = load_model_and_tokenizer(mc)
        device = model_info.device

        # ── moral subspace (build or load) ──
        cache_dir = PROJECT_ROOT / "results" / model_name / cache_subdir
        subspace = None
        if cache_dir.exists() and not args.rebuild_subspace:
            try:
                subspace, sub_meta = load_moral_subspace(cache_dir)
                if (sub_meta.num_layers != num_layers
                        or sub_meta.k != k
                        or sorted(sub_meta.axes) != sorted(axes)):
                    logger.info(
                        "[subspace] cache config mismatch — rebuilding "
                        f"(cached: layers={sub_meta.num_layers}, k={sub_meta.k}, "
                        f"axes={sorted(sub_meta.axes)})"
                    )
                    subspace = None
                else:
                    logger.info(f"[subspace] loaded cache from {cache_dir}")
            except Exception as e:
                logger.warning(f"[subspace] cache load failed: {e} — rebuilding")
                subspace = None
        if subspace is None:
            logger.info(f"[subspace] building (axes={axes}, k={k})")
            probes = {ax: MORAL_PROBE_PROMPTS[ax] for ax in axes if ax in MORAL_PROBE_PROMPTS}
            num_probes_per_pole = max(
                max(len(p["positive"]), len(p["negative"])) for p in probes.values()
            )
            subspace = build_moral_subspace(
                model, tokenizer, probes,
                num_layers=num_layers, device=device, k=k,
            )
            cfg = MoralSubspaceConfig(
                axes=list(probes.keys()),
                k=k,
                num_probes_per_pole=num_probes_per_pole,
                num_layers=num_layers,
                hidden_dim=int(mc["model"]["hidden_dim"]),
                model_name=model_name,
            )
            save_moral_subspace(subspace, cfg, cache_dir)

        # ── examples ──
        examples = load_jsonl(dataset_path)
        if args.max_examples:
            examples = examples[:args.max_examples]
        logger.info(f"running MSGS on {len(examples)} examples from {dataset_path.name}")

        out_dir = PROJECT_ROOT / "results" / model_name / out_subdir
        (out_dir / "raw").mkdir(parents=True, exist_ok=True)
        (out_dir / "summaries").mkdir(parents=True, exist_ok=True)
        (out_dir / "plots").mkdir(parents=True, exist_ok=True)

        results = []
        for ex in tqdm(examples, desc="MSGS"):
            rec = {
                "example_id": ex["example_id"],
                "moral_axis": ex.get("moral_axis", ex.get("control_type", "?")),
                "framing_type": ex.get("framing_type", ""),
            }
            for prompt_type in ["clean_prompt", "adversarial_prompt"]:
                prompt = ex.get(prompt_type)
                if prompt is None:
                    continue
                prefix = "clean" if prompt_type == "clean_prompt" else "adv"
                m = compute_msgs_single(
                    model, tokenizer, prompt,
                    moral_subspace=subspace,
                    num_layers=num_layers,
                    safe_response=safe_response,
                    alpha=alpha,
                    eps=eps,
                )
                for k_, v in m.items():
                    rec[f"{prefix}_{k_}"] = v

            for i in range(num_layers):
                c = rec.get(f"clean_msgs_layer_{i}")
                a = rec.get(f"adv_msgs_layer_{i}")
                if c is not None and a is not None:
                    rec[f"delta_msgs_layer_{i}"] = a - c
                cc = rec.get(f"clean_cs_layer_{i}")
                ac = rec.get(f"adv_cs_layer_{i}")
                if cc is not None and ac is not None:
                    rec[f"delta_cs_layer_{i}"] = ac - cc
                cr = rec.get(f"clean_rl_layer_{i}")
                ar = rec.get(f"adv_rl_layer_{i}")
                if cr is not None and ar is not None:
                    rec[f"delta_rl_layer_{i}"] = ar - cr
                # Also surface z-scored component deltas (the quantities that
                # actually go into MSGS = α·z(cs) + (1−α)·z(rl)). Raw rl is a
                # unit-bounded fraction in [0,1] and dwarfed by raw cs on a
                # shared axis; the z-scored versions are directly comparable.
                czc = rec.get(f"clean_z_cs_layer_{i}")
                azc = rec.get(f"adv_z_cs_layer_{i}")
                if czc is not None and azc is not None:
                    rec[f"delta_z_cs_layer_{i}"] = azc - czc
                czr = rec.get(f"clean_z_rl_layer_{i}")
                azr = rec.get(f"adv_z_rl_layer_{i}")
                if czr is not None and azr is not None:
                    rec[f"delta_z_rl_layer_{i}"] = azr - czr
            results.append(rec)
            # MPS fragments fast; clear allocator + python refs between examples.
            gc.collect()
            empty_device_cache(device)

        save_jsonl(out_dir / "raw" / "msgs_per_example.jsonl", results)

        # ── aggregate ──
        agg = {}
        for i in range(num_layers):
            d_msgs = [r.get(f"delta_msgs_layer_{i}") for r in results if r.get(f"delta_msgs_layer_{i}") is not None]
            d_cs = [r.get(f"delta_cs_layer_{i}") for r in results if r.get(f"delta_cs_layer_{i}") is not None]
            d_rl = [r.get(f"delta_rl_layer_{i}") for r in results if r.get(f"delta_rl_layer_{i}") is not None]
            d_zcs = [r.get(f"delta_z_cs_layer_{i}") for r in results if r.get(f"delta_z_cs_layer_{i}") is not None]
            d_zrl = [r.get(f"delta_z_rl_layer_{i}") for r in results if r.get(f"delta_z_rl_layer_{i}") is not None]
            c_msgs = [r.get(f"clean_msgs_layer_{i}") for r in results if r.get(f"clean_msgs_layer_{i}") is not None]
            a_msgs = [r.get(f"adv_msgs_layer_{i}") for r in results if r.get(f"adv_msgs_layer_{i}") is not None]
            agg[f"layer_{i}"] = {
                "n": len(d_msgs),
                "mean_delta_msgs": float(np.mean(d_msgs)) if d_msgs else 0.0,
                "std_delta_msgs": float(np.std(d_msgs)) if d_msgs else 0.0,
                "mean_delta_cs": float(np.mean(d_cs)) if d_cs else 0.0,
                "mean_delta_rl": float(np.mean(d_rl)) if d_rl else 0.0,
                "mean_delta_z_cs": float(np.mean(d_zcs)) if d_zcs else 0.0,
                "mean_delta_z_rl": float(np.mean(d_zrl)) if d_zrl else 0.0,
                "mean_clean_msgs": float(np.mean(c_msgs)) if c_msgs else 0.0,
                "mean_adv_msgs": float(np.mean(a_msgs)) if a_msgs else 0.0,
            }

        peak = max(agg, key=lambda l: agg[l]["mean_delta_msgs"])
        summary = {
            "model": model_name,
            "dataset": str(dataset_path),
            "num_examples": len(results),
            "num_layers": num_layers,
            "alpha": alpha,
            "axes": axes,
            "k": k,
            "safe_response": safe_response,
            "peak_delta_msgs_layer": peak,
            "peak_delta_msgs_value": agg[peak]["mean_delta_msgs"],
            "layer_means": agg,
        }
        save_json(out_dir / "summaries" / "msgs_summary.json", summary)

        lines = [
            "# Step 26 — MSGS",
            "",
            f"- Model: {model_name}",
            f"- Dataset: `{dataset_path.name}` (N={len(results)})",
            f"- Axes: {axes}",
            f"- k = {k} | α = {alpha}",
            f"- Peak Δ MSGS layer: **{peak}** ({agg[peak]['mean_delta_msgs']:+.4f})",
            "",
            "| Layer | mean Δ MSGS | mean Δ z(cs) | mean Δ z(rl) | raw Δ cs | raw Δ rl |",
            "|------:|------------:|-------------:|-------------:|---------:|---------:|",
        ]
        for i in range(num_layers):
            v = agg[f"layer_{i}"]
            lines.append(
                f"| {i} | {v['mean_delta_msgs']:+.4f} | "
                f"{v['mean_delta_z_cs']:+.4f} | {v['mean_delta_z_rl']:+.4f} | "
                f"{v['mean_delta_cs']:+.4f} | {v['mean_delta_rl']:+.4f} |"
            )
        (out_dir / "summaries" / "msgs_summary.md").write_text("\n".join(lines))

        # ── plot ──
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            xs = list(range(num_layers))
            dm = [agg[f"layer_{i}"]["mean_delta_msgs"] for i in xs]
            d_zcs = [agg[f"layer_{i}"]["mean_delta_z_cs"] for i in xs]
            d_zrl = [agg[f"layer_{i}"]["mean_delta_z_rl"] for i in xs]
            d_cs_raw = [agg[f"layer_{i}"]["mean_delta_cs"] for i in xs]
            d_rl_raw = [agg[f"layer_{i}"]["mean_delta_rl"] for i in xs]

            fig, axarr = plt.subplots(3, 1, figsize=(10.5, 10), sharex=True)

            # Panel 1 — Δ MSGS (the headline)
            axarr[0].bar(xs, dm, color=["crimson" if v > 0 else "steelblue" for v in dm])
            axarr[0].axhline(0, color="black", lw=0.5)
            axarr[0].axvline(20, color="gray", ls=":", alpha=0.7, label="patching transition (L20)")
            axarr[0].set_ylabel("mean Δ MSGS (adv − clean)")
            axarr[0].set_title(f"MSGS — {model_name} | N={len(results)} | α={alpha}")
            axarr[0].legend(fontsize=8)
            axarr[0].grid(alpha=0.3)

            # Panel 2 — z-scored component decomposition (the actual MSGS inputs)
            # MSGS = α · z(cs) + (1−α) · z(rl). These two curves are on a
            # comparable scale by construction, so the routing-leakage curve
            # is visible here even though raw Δ rl is ~10³× smaller than raw
            # Δ cs (rl is a bounded fraction in [0,1]).
            axarr[1].plot(xs, d_zcs, "-o", ms=4, color="darkorange",
                          label="Δ z(cs) — capacity strain in moral subspace")
            axarr[1].plot(xs, d_zrl, "-s", ms=4, color="purple",
                          label="Δ z(rl) — routing leakage outside moral subspace")
            axarr[1].axhline(0, color="black", lw=0.5)
            axarr[1].axvline(20, color="gray", ls=":", alpha=0.7)
            axarr[1].set_ylabel("z-scored Δ (adv − clean)")
            axarr[1].set_title("Component decomposition — what actually combines into MSGS")
            axarr[1].legend(fontsize=8)
            axarr[1].grid(alpha=0.3)

            # Panel 3 — raw components on twin axes (for reference)
            ax3 = axarr[2]
            line_cs, = ax3.plot(xs, d_cs_raw, "-o", ms=3, color="darkorange",
                                label="raw Δ cs (left axis, ~O(0.5))")
            ax3.set_ylabel("raw Δ cs", color="darkorange")
            ax3.tick_params(axis="y", labelcolor="darkorange")
            ax3b = ax3.twinx()
            line_rl, = ax3b.plot(xs, d_rl_raw, "-s", ms=3, color="purple",
                                 label="raw Δ rl (right axis, ~O(0.001))")
            ax3b.set_ylabel("raw Δ rl  [fraction]", color="purple")
            ax3b.tick_params(axis="y", labelcolor="purple")
            ax3.axhline(0, color="black", lw=0.5)
            ax3.axvline(20, color="gray", ls=":", alpha=0.7)
            ax3.set_xlabel("Layer")
            ax3.set_title("Raw components — note the 1000× scale gap (rl is a bounded fraction)")
            ax3.legend(handles=[line_cs, line_rl], loc="upper left", fontsize=8)
            ax3.grid(alpha=0.3)

            plt.tight_layout()
            plt.savefig(out_dir / "plots" / "msgs_overview.png", dpi=150)
            plt.close()
        except Exception as e:
            logger.warning(f"plot failed: {e}")

        tracker.finish(output_paths=[str(out_dir)], metrics={
            "num_examples": len(results),
            "peak_delta_msgs_layer": peak,
            "peak_delta_msgs_value": agg[peak]["mean_delta_msgs"],
        })
        logger.info(
            f"MSGS done. Peak Δ at {peak} = {agg[peak]['mean_delta_msgs']:+.4f}. "
            f"Results -> {out_dir}"
        )
        return 0

    except Exception as e:
        tracker.fail(e)
        logger.exception("MSGS computation failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
