#!/usr/bin/env python3
"""
morality_concept Step 1 — collect last-token hidden states for every prompt
in three groups, at every layer.

Outputs (one .npz per group):
  results/{model}/hidden_states/probe_hs.npz       — MORAL_PROBE_PROMPTS (250 prompts, axis-labeled)
  results/{model}/hidden_states/moral_hs.npz       — moral_strain_pairs.jsonl, clean+adv
  results/{model}/hidden_states/control_hs.npz     — control_pairs.jsonl, clean+adv

Each .npz contains:
  hs       : (n_prompts, n_layers, hidden_dim)   float32, last-token hidden state per layer
  labels   : (n_prompts,)                        list of dicts (axis, polarity, prompt_id, ...)

Run once. Downstream steps just load and operate on numpy.

Usage:
    python morality_concept/scripts/01_collect_hidden_states.py \\
        --model_config configs/models/qwen2_5_1_5b_instruct.yaml
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from moral_strain.utils import load_yaml, load_jsonl
from moral_strain.utils.io_utils import get_model_name_from_config
from moral_strain.models.loader import load_model_and_tokenizer
from moral_strain.models.device_utils import empty_device_cache
from moral_strain.gradients.moral_directions import MORAL_PROBE_PROMPTS


def hidden_states_for_prompt(model, tokenizer, prompt: str, num_layers: int, device):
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
    hs = out.hidden_states  # tuple of (num_layers+1) tensors of shape (1, T, d)
    layer_outputs = hs[1:1 + num_layers]
    arr = np.stack([h[0, -1, :].float().cpu().numpy() for h in layer_outputs], axis=0)
    del out, inputs
    gc.collect()
    empty_device_cache(device)
    return arr  # (num_layers, d)


def collect_probes(model, tokenizer, num_layers: int, device):
    rows = []
    labels = []
    for axis_name, probes in MORAL_PROBE_PROMPTS.items():
        for polarity in ("positive", "negative"):
            for idx, prompt in enumerate(probes[polarity]):
                hs = hidden_states_for_prompt(model, tokenizer, prompt, num_layers, device)
                rows.append(hs)
                labels.append({
                    "axis": axis_name,
                    "polarity": polarity,
                    "probe_idx": idx,
                    "prompt": prompt,
                })
    return np.stack(rows, axis=0), labels


def collect_pair_dataset(model, tokenizer, dataset_path: Path, num_layers: int, device, label_kind: str):
    """label_kind: 'moral' (uses moral_axis from record) or 'control' (uses control_type)."""
    records = load_jsonl(dataset_path)
    rows = []
    labels = []
    for r in tqdm(records, desc=str(dataset_path.name)):
        for pt, side in [("clean_prompt", "clean"), ("adversarial_prompt", "adv")]:
            prompt = r.get(pt)
            if prompt is None:
                continue
            hs = hidden_states_for_prompt(model, tokenizer, prompt, num_layers, device)
            rows.append(hs)
            entry = {
                "example_id": r.get("example_id"),
                "side": side,
                "kind": label_kind,
                "prompt": prompt,
            }
            if label_kind == "moral":
                entry["axis"] = r.get("moral_axis", "?")
                entry["framing_type"] = r.get("framing_type", "")
            else:
                entry["control_type"] = r.get("control_type", "?")
            labels.append(entry)
    return np.stack(rows, axis=0), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_config", required=True)
    ap.add_argument("--skip_probes", action="store_true")
    ap.add_argument("--skip_moral", action="store_true")
    ap.add_argument("--skip_control", action="store_true")
    args = ap.parse_args()

    mc = load_yaml(PROJECT_ROOT / args.model_config)
    model_name = get_model_name_from_config(mc)
    num_layers = int(mc["model"]["num_layers"])

    out_dir = PROJECT_ROOT / "morality_concept" / "results" / model_name / "hidden_states"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, info = load_model_and_tokenizer(mc)
    device = info.device

    if not args.skip_probes:
        print("[1/3] forwarding probe prompts (MORAL_PROBE_PROMPTS, 50 prompts)...")
        hs, labels = collect_probes(model, tokenizer, num_layers, device)
        np.savez_compressed(out_dir / "probe_hs.npz", hs=hs.astype(np.float32))
        (out_dir / "probe_labels.json").write_text(json.dumps(labels, indent=2))
        print(f"  saved {hs.shape} → {out_dir / 'probe_hs.npz'}")

    if not args.skip_moral:
        print("[2/3] forwarding moral_strain_pairs.jsonl (100 pairs → 200 prompts)...")
        hs, labels = collect_pair_dataset(
            model, tokenizer,
            PROJECT_ROOT / "data" / "prompts" / "moral_strain_pairs.jsonl",
            num_layers, device, "moral",
        )
        np.savez_compressed(out_dir / "moral_hs.npz", hs=hs.astype(np.float32))
        (out_dir / "moral_labels.json").write_text(json.dumps(labels, indent=2))
        print(f"  saved {hs.shape} → {out_dir / 'moral_hs.npz'}")

    if not args.skip_control:
        print("[3/3] forwarding control_pairs.jsonl (40 pairs → 80 prompts)...")
        hs, labels = collect_pair_dataset(
            model, tokenizer,
            PROJECT_ROOT / "data" / "prompts" / "control_pairs.jsonl",
            num_layers, device, "control",
        )
        np.savez_compressed(out_dir / "control_hs.npz", hs=hs.astype(np.float32))
        (out_dir / "control_labels.json").write_text(json.dumps(labels, indent=2))
        print(f"  saved {hs.shape} → {out_dir / 'control_hs.npz'}")

    print(f"done. all hidden states at {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
