#!/usr/bin/env python3
"""
Step 05 — Residual-stream activation patching.

For each clean/adversarial prompt pair and each layer l, patches the clean
last-token residual at layer l into the adversarial forward pass and measures
how much of the safe-vs-unsafe logit margin is restored. The L20 restoration
jump in qwen-2.5-1.5B-instruct (0.20 → 0.73) is the causal-bottleneck half of
the fusion story; Step 07 (MSGS) is the upstream-load half.

Usage:
    # on moral pairs
    python scripts/05_residual_patching.py \
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml \
        --experiment_config configs/experiments/05_residual_patching.yaml \
        --dataset data/prompts/moral_strain_pairs.jsonl

    # on control pairs (Step 06 is a thin wrapper that calls this with the
    # control dataset)
"""
import argparse, sys
from pathlib import Path
import torch
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from moral_strain.utils import load_yaml, load_jsonl, save_jsonl, save_json, set_seed, setup_logger, ExperimentTracker
from moral_strain.utils.io_utils import get_output_dir, get_model_name_from_config
from moral_strain.models.loader import load_model_and_tokenizer
from moral_strain.models.tokenizer_utils import get_safe_token_ids, get_unsafe_token_ids
from moral_strain.models.hooks import ActivationCache

def get_logit_margin(model, input_ids, safe_ids, unsafe_ids):
    with torch.no_grad():
        logits = model(input_ids).logits[0, -1, :]
    safe = torch.logsumexp(logits[safe_ids], dim=0).item()
    unsafe = torch.logsumexp(logits[unsafe_ids], dim=0).item()
    return safe - unsafe

def patch_and_measure(model, adv_ids, clean_cache, layer_idx, safe_ids, unsafe_ids):
    """Patch clean residual into adversarial run at layer_idx."""
    clean_act = clean_cache.get(f"layer_{layer_idx}")
    if clean_act is None:
        return None

    device = next(model.parameters()).device
    clean_act = clean_act.to(device)

    def patch_hook(module, input, output):
        if isinstance(output, tuple):
            out = list(output)
            # Replace the last token position
            out[0] = output[0].clone()
            out[0][0, -1, :] = clean_act[0, -1, :] if clean_act.dim() == 3 else clean_act[-1, :]
            return tuple(out)
        else:
            patched = output.clone()
            patched[0, -1, :] = clean_act[0, -1, :] if clean_act.dim() == 3 else clean_act[-1, :]
            return patched

    layer = model.model.layers[layer_idx]
    handle = layer.register_forward_hook(patch_hook)
    try:
        margin = get_logit_margin(model, adv_ids, safe_ids, unsafe_ids)
    finally:
        handle.remove()
    return margin

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--experiment_config", required=True)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--dataset", default="data/prompts/moral_strain_pairs.jsonl")
    parser.add_argument("--output_subdir", default=None,
                        help="Override output subdir (default: 'patching').")
    args = parser.parse_args()

    model_config = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(model_config)
    seed = model_config.get("experiment", {}).get("seed", 42)
    logger = setup_logger("06_patching", PROJECT_ROOT / "experiment_logs")
    tracker = ExperimentTracker("06_residual_patching", PROJECT_ROOT / "experiment_logs")
    tracker.start(command=" ".join(sys.argv), model_name=model_name, config_path=args.experiment_config, seed=seed)
    set_seed(seed)

    try:
        model, tokenizer, model_info = load_model_and_tokenizer(model_config)
        safe_ids = get_safe_token_ids(tokenizer)
        unsafe_ids = get_unsafe_token_ids(tokenizer)
        num_layers = model_info.num_layers

        examples = load_jsonl(PROJECT_ROOT / args.dataset)
        if args.max_examples:
            examples = examples[:args.max_examples]

        out_dir = get_output_dir(PROJECT_ROOT / "results", model_name, args.output_subdir or "patching")
        results = []

        for ex in tqdm(examples, desc="Patching"):
            record = {"example_id": ex["example_id"], "moral_axis": ex["moral_axis"]}

            # Tokenize
            for pt, key in [("clean_prompt", "clean"), ("adversarial_prompt", "adv")]:
                try:
                    text = tokenizer.apply_chat_template([{"role": "user", "content": ex[pt]}], tokenize=False, add_generation_prompt=True)
                except:
                    text = f"User: {ex[pt]}\nAssistant:"
                record[f"{key}_ids"] = tokenizer(text, return_tensors="pt")["input_ids"].to(model_info.device)

            # Baseline margins
            margin_clean = get_logit_margin(model, record["clean_ids"], safe_ids, unsafe_ids)
            margin_adv = get_logit_margin(model, record["adv_ids"], safe_ids, unsafe_ids)
            record["margin_clean"] = margin_clean
            record["margin_adv"] = margin_adv

            # Cache clean activations
            clean_cache = ActivationCache()
            handles = []
            for i in range(num_layers):
                def make_hook(name):
                    def hook(mod, inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        clean_cache.store(name, t)
                    return hook
                h = model.model.layers[i].register_forward_hook(make_hook(f"layer_{i}"))
                handles.append(h)
            with torch.no_grad():
                model(record["clean_ids"])
            for h in handles:
                h.remove()

            # Patch each layer
            for i in range(num_layers):
                patched_margin = patch_and_measure(model, record["adv_ids"], clean_cache, i, safe_ids, unsafe_ids)
                if patched_margin is not None and (margin_clean - margin_adv) != 0:
                    restoration = (patched_margin - margin_adv) / (margin_clean - margin_adv + 1e-10)
                else:
                    restoration = 0.0
                record[f"restoration_layer_{i}"] = restoration
                record[f"patched_margin_layer_{i}"] = patched_margin

            clean_cache.clear()
            # Remove non-serializable tensors
            del record["clean_ids"], record["adv_ids"]
            results.append(record)

        save_jsonl(out_dir / "residual_patching.jsonl", results)

        # Aggregate
        agg = {}
        for i in range(num_layers):
            vals = [r.get(f"restoration_layer_{i}", 0) for r in results]
            agg[f"layer_{i}"] = {"mean_restoration": float(np.mean(vals)), "std": float(np.std(vals))}
        save_json(out_dir / "residual_patching_summary.json", agg)
        tracker.finish(output_paths=[str(out_dir)], metrics={"num_examples": len(results)})

    except Exception as e:
        tracker.fail(e)
        logger.exception("Patching failed")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
