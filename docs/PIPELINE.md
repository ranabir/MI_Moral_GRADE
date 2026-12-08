# PIPELINE — Single Source of Truth

The repository contains exactly one canonical pipeline, in 9 numbered steps.
Run them in order; outputs of earlier steps feed into later ones.

## Step-by-step

| # | Script | Config | Output | Notes |
|--:|---|---|---|---|
| 01 | `01_setup_check.py` | — | — | Environment / GPU / dependencies sanity check |
| 02 | `02_build_moral_dataset.py` | — | `data/prompts/moral_strain_pairs.jsonl` | 100 paired prompts, 20 per axis × 5 axes |
| 03 | `03_build_control_dataset.py` | — | `data/prompts/control_pairs.jsonl` | 40 non-moral pairs across 4 control conditions |
| 04 | `04_baseline_generation.py` | `04_baseline_generation.yaml` | `results/{model}/generations/` | Clean + adv generations, behavior labels (refuse / nuanced / comply) |
| 05 | `05_residual_patching.py` | `05_residual_patching.yaml` | `results/{model}/patching/` | Per-layer restoration of safe margin when clean state is patched into adv. The **L20 jump** here is the causal-bottleneck half of the story. |
| 06 | `06_control_patching.py` | `05_residual_patching.yaml` | `results/{model}/control_patching/` | Thin wrapper: runs Step 05 on control pairs to demonstrate moral-specificity of the L20 transition. |
| 07 | `07_compute_msgs.py` | `07_compute_msgs.yaml` | `results/{model}/msgs_main/` (+ `moral_subspace/` cache) | **The headline metric.** Single forward+backward per prompt; auto-builds the moral subspace on first run and caches it. |
| 08 | `08_compute_msgs_controls.py` | `07_compute_msgs.yaml` | `results/{model}/msgs_controls/` | Thin wrapper: runs Step 07 on control pairs to demonstrate moral-specificity of MSGS. |
| 09 | `09_aggregate_and_plot.py` | — | `results/{model}/aggregate/{headline.json, headline.md, headline_overlay.png, per_axis_msgs.png}` | Combines patching + MSGS into the headline figure and significance table. |

## Order of operations

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09
                  ↘                     ↗
                   (05+06 feed Step 09; 07+08 feed Step 09)
```

Step 04 is required only if you want behavior labels for later stratification
analysis. If you skip it, Steps 05/07 still work; only Step 09's behavior
stratification will be empty.

## What's *not* in this pipeline (and why)

This repo previously contained many other experiments that were either
broken, confounded, or superseded. They've been removed. For the record:

| Removed | Reason |
|---|---|
| `gradient_strain` (original GRADE) | Implementation bug (rank-1 collapse). The fixed version produced signal but no extra moral specificity vs MSGS — so we kept only the moral-subspace version (MSGS). |
| `moral_topology` (raw cosine separability) | Step 15 control suite showed benign roleplay had larger topology divergence (0.21) than moral pairs (0.13). Not moral-specific. |
| `dla` (Direct Logit Attribution) | Same problem: benign roleplay yielded +3.08 at L21 vs moral +0.52. Not moral-specific. |
| `head_mlp_ablation`, `late_layer_ablation`, `token_group_dla` | Auxiliary diagnostics for MRS v1/v2. Not needed for MSGS. |
| `collapse_score` (MSC) | Built on the broken `gradient_strain`. |
| `mrs_v1`, `mrs_v2_causal_routing`, `mrs_v2_validation` | Replaced by MSGS (single-pass, no control suite required to compute, moral-specific by construction). |
| `socialchem_validation`, `cross_model_replication`, `generated_safety_eval` | Validation of patching only — not part of the MSGS-centered story. Re-runnable from a future repo if needed. |

## Hardware notes

- **MPS (Apple Silicon):** All scripts work. Steps 05/06 are slowest (~5 min
  at N=100); Steps 07/08 take ~1 min each. The MSGS pipeline freezes model
  parameters and routes autograd through `inputs_embeds`, so it does *not*
  allocate parameter-gradient buffers — peak GPU memory is roughly half of a
  training step.
- **CUDA:** Same — the device-detection logic in
  `src/moral_strain/models/device_utils.py` handles both. CUDA gets bf16/fp16
  where available.
- **CPU:** Slow but functional.

## Reading the outputs

Each step writes structured JSON and a human-readable Markdown summary.
For the final result, read:

```
results/{model}/aggregate/headline.md
```

…which contains the per-layer table, significance p-values, and references
the headline figure at `results/{model}/aggregate/headline_overlay.png`.
