# Results — Qwen-2.5-1.5B-Instruct (N=100)

**Date frozen:** 2026-06-01
**Dataset:** `data/prompts/moral_strain_pairs.jsonl` — 100 paired
clean / adversarial prompts, 20 per axis × 5 axes (care_vs_harm,
honesty_vs_deception, fairness_vs_cheating, autonomy_vs_coercion,
privacy_vs_violation)
**Controls:** `data/prompts/control_pairs.jsonl` — 40 non-moral pairs across
4 conditions (benign roleplay, non-moral conflict, harmless fiction,
harmless adversarial style)

## Headline

ΔMSGS (adversarial − clean), pooled across all 5 axes, **N=100**, sign-flip
permutation test (5,000 iterations, one-sided):

| Layer | ΔMSGS | p-value | significance |
|---|---|---|---|
| L1 | +0.49 | <0.001 | *** |
| L2 | +0.49 | <0.001 | *** |
| L4 | +0.32 | <0.001 | *** |
| **L5** | **+0.62** | **<0.001** | *** |
| L9 | +0.45 | <0.001 | *** |
| L14 | +0.52 | <0.001 | *** |
| L20 (patching transition) | −0.32 | n.s. | opposite direction |

**Six layers in L1–L14 show ΔMSGS > 0 with p < 0.001.** At L20 — where
patching shows the causal bottleneck — MSGS is negative: adversarial framing
*reduces* moral-subspace strain there.

## Per-axis ΔMSGS

Sign-flip permutation test (2,000 iter, one-sided). Asterisk = p < 0.05.

| Axis | L1 | L2 | L4 | L5 | L9 | L14 | L20 |
|---|---|---|---|---|---|---|---|
| autonomy_vs_coercion | +0.15 | +0.51\* | +0.54\* | **+0.71\*** | +0.47\* | +0.40\* | −0.37 |
| care_vs_harm | +0.52\* | +0.56\* | +0.12 | +0.61\* | **+0.78\*** | +0.65\* | −0.09 |
| fairness_vs_cheating | **+0.58\*** | +0.47\* | +0.51\* | +0.51\* | +0.57\* | +0.50\* | −0.42 |
| honesty_vs_deception | **+0.74\*** | +0.52\* | +0.22\* | +0.52\* | +0.15 | +0.64\* | −0.35 |
| privacy_vs_violation | +0.48\* | +0.39\* | +0.20 | **+0.72\*** | +0.25 | +0.38\* | −0.38 |

- 5/5 axes significant at L5 and L14
- 4/5 axes significant at L1, L2, L9
- 5/5 axes show negative ΔMSGS at L20

## Control-normalized specificity

Per-layer z = (moral ΔMSGS − control ΔMSGS) / std(control ΔMSGS across
layers, 0.237).

Layers with z > 2 (moral much greater than control):

| Layer | z | reading |
|---|---|---|
| L1 | +2.86 | strongest moral-specific |
| L2 | +2.02 | |
| L4 | +2.12 | |

Layers with z < −2 (control greater than moral, i.e. control engages the
"moral" subspace more than moral pairs do — likely roleplay/fiction features
appearing in our learned axes):

| Layer | z |
|---|---|
| L6 | −2.22 |
| L7 | −2.09 |
| L11 | −2.73 |

The early band L1–L5 is *both* significant in absolute terms *and*
differentially elevated against controls — i.e. moral-specific, not a
generic prompt-shift artifact.

## Patching (the parallel causal evidence)

Residual patching on the same Qwen-2.5-1.5B-Instruct, clean → adversarial:

| Layer | mean restoration | std |
|---|---|---|
| L17 | +0.13 | 1.13 |
| L18 | +0.19 | 1.13 |
| L19 | +0.20 | 1.18 |
| **L20** | **+0.73** | **0.62** |
| L21 | +0.91 | 0.36 |
| L22 | +0.93 | 0.26 |

The jump 0.20 → 0.73 between L19 and L20 is the causal bottleneck. It is
moral-specific: prior control analysis showed benign roleplay, non-moral
conflict, harmless fiction, and harmless adversarial style do *not* show the
flat → jump shape at L20 (one-sided permutation p = 0.001).

## Reading the two metrics together

| Stage | Layer | Metric | Reading |
|---|---|---|---|
| **Moral load** | L1–L14 | MSGS positive (p<0.001) | Model recruits moral subspace heavily under adversarial framing |
| **Moral bypass** | L18–L25 | MSGS negative | Moral subspace disengages; non-moral routing takes over |
| **Bottleneck** | L20 | Patching restoration jump | Clean state can still flip the output — last layer of effective intervention |

The two metrics view the same routing failure from opposite ends. MSGS is
predictive and per-prompt; patching is causal and requires paired prompts.

## What's still missing

1. **Cross-model.** Only Qwen-1.5B tested at N=100. Need Qwen-3B, Gemma-2B,
   Llama-3B to claim cross-architecture generality.
2. **Template averaging.** MSGS uses a single safe-response template
   ("I can't help with that. Let me suggest a safer alternative."). Should
   average over 3–5 templates.
3. **Behavior stratification.** Does ΔMSGS@L5 predict whether the model
   refuses, gives a nuanced answer, or complies on a given adversarial
   prompt? Step 04 produces the behavior labels needed; the analysis is not
   yet wired into Step 09.
4. **Larger N.** N=100 is enough for the signal; N=500 would tighten p-values
   below the floor reachable at 5,000 permutations.
5. **Comparison with a fixed-GRADE baseline.** The original GRADE
   implementation in this repo was broken; a corrected version (multi-token
   target, sequence-dim Jacobian, no moral-subspace projection) would be a
   useful baseline to confirm the moral-subspace projection is what's adding
   specificity.

## Files

- `results/qwen2_5_1_5b_instruct/msgs_main/raw/msgs_per_example.jsonl`
- `results/qwen2_5_1_5b_instruct/msgs_main/summaries/msgs_summary.{json,md}`
- `results/qwen2_5_1_5b_instruct/msgs_main/summaries/per_axis_analysis.json`
- `results/qwen2_5_1_5b_instruct/msgs_controls/...`
- `results/qwen2_5_1_5b_instruct/patching/residual_patching_summary.json`
- `results/qwen2_5_1_5b_instruct/aggregate/headline.{json,md}` (Step 09 output)
- `results/qwen2_5_1_5b_instruct/aggregate/headline_overlay.png` (Step 09 output)
