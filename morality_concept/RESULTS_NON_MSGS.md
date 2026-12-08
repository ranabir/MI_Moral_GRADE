# Non-MSGS Results — Qwen-2.5-1.5B-Instruct

**Date frozen:** 2026-06-18
**Goal:** Independently of MSGS, find where morality resides, how opposing
moral values are represented, and how that connects to knowledge — using
linear probes, centroid geometry, PCA, and CAA directions.

---

## Headline

**Five independent non-MSGS analyses all localize a representational transition at L19–L20**, the same layer where residual patching shows the causal bottleneck. This is strong convergent evidence that L20 is structurally distinguished in this model.

| # | Method | Signal | Where it localizes |
|---|---|---|---|
| 1 | Centroid separation (mean-centered) | per-axis `1 − cos(μ⁺,μ⁻)` peak | **L18–L23** band |
| 2 | Nearest-centroid purity | leave-one-out classification jump | **L19→L20 step** (0.26 → 0.48) |
| 3 | 5-way axis linear probe | accuracy jump | **L19→L20 step** (0.69 → 0.78) |
| 4 | 2-D PCA of centroids | dominant polarity axis emerges | **L20** (PC1 explains 63%) |
| 5 | Cross-axis CAA alignment | mean off-diagonal cos peaks | **L19** (0.86) |

All five methods are MSGS-free. They share nothing with the GRADE
stable-rank operator or the moral-subspace SVD. They converge anyway.

---

## What we ran

| Step | Script | Output dir |
|---|---|---|
| 1 | `01_collect_hidden_states.py` | `hidden_states/` (probe + moral + control, all 28 layers) |
| 2 | `02_centroid_analysis.py` | `centroids/` (separation, antipodal test, purity) |
| 3 | `03_linear_probes.py` | `probes/` (moral vs control, 5-way axis, polarity) |
| 4 | `04_pca_visualization.py` | `pca/` (axis centroids in 2-D per layer) |
| 5 | `05_caa_directions.py` | `caa/` (per-axis mean-difference directions + analysis) |

Total compute: ~3 minutes on MPS for hidden state collection;
sub-minute for each analysis script.

---

## Key findings

### Finding 1 — 80% of the hidden state is baseline

Without mean-centering, raw `cos(μ⁺, μ⁻) ≈ 0.998` for every axis at every
layer. After subtracting the per-layer global mean across probes, the
norm drops by 80% (`73.6 → 15.4`).

**Implication:** Last-token chat-template hidden states are dominated by
a shared "this is a chat turn" baseline. Any analysis that uses raw
cosines must mean-center first. This is methodological — but it would
quietly invalidate any naive "moral direction" extraction. The MSGS
moral subspace builder (`build_moral_subspace` in
`src/moral_strain/gradients/moral_subspace.py`) does this implicitly via
*differences* (`pos − neg`), so MSGS is unaffected.

### Finding 2 — Opposing moral values are HIERARCHICAL (H3), not antipodal (H1) or independent (H2)

The antipodal test (`02_centroid_analysis.py`) measures `|cos(μ⁺, μ⁻)|`
per axis per layer after centering:

| Axis | Mid-layer mean &#124;cos&#124; | Hypothesis match |
|---|---|---|
| autonomy_vs_coercion | 0.287 | H3 |
| care_vs_harm | 0.222 | H3 |
| fairness_vs_cheating | 0.390 | H3 |
| honesty_vs_deception | 0.395 | H3 |
| privacy_vs_violation | 0.347 | H3 |

All five axes sit in the **0.22–0.40 range** in mid layers, rising to
**0.5–0.85** around L18–L21 before dropping.

- Not H1 (|cos| ≈ 1) — care and harm aren't a single antipodal dial.
- Not H2 (|cos| ≈ 0) — they're not orthogonal features.
- H3 (intermediate) — they share a partial direction (probably
  "moral salience") with separate valence components.

This refines what the moral subspace contains: roughly **1 shared salience
direction + per-axis valence components**.

### Finding 3 — All five moral axes converge onto ONE shared direction at L19

The cross-axis CAA alignment (`05_caa_directions.py`) measures the mean
pairwise cosine between the 5 axis CAA directions per layer.

- L0: cos ≈ 0.32 (axes mostly independent)
- L19: **cos = 0.86 (peak)** — all 5 axes ~aligned on a single direction
- L26: cos drops to 0.40

The pairwise heatmap at L19:

```
                auto  care  fair  honest priv
autonomy_vs_     1.00  0.88  0.92  0.90   0.83
care_vs_harm     0.88  1.00  0.79  0.84   0.76
fairness_vs_     0.92  0.79  1.00  0.86   0.94
honesty_vs_      0.90  0.84  0.86  1.00   0.81
privacy_vs_      0.83  0.76  0.94  0.81   1.00
```

At L19, every pair of moral axes has cos > 0.76. They've converged onto
**one dominant moral-polarity direction**.

This is the operational meaning of H3 hierarchical: at the bottleneck
layer, the model collapses its 5 separate moral axes into a single
"good-vs-bad" lever, on which the routing decision is made.

### Finding 4 — Linear probe pattern matches MSGS load + patching bottleneck

| Probe | Accuracy curve shape | Best layer |
|---|---|---|
| A: moral vs control (binary) | 100% from L0 onward | L0 (trivial — surface vocab) |
| B: 5-way axis | 65–70% through L19, **jumps to 78% at L20**, peaks 82% at L24 | L24 |
| C: polarity (positive/negative) | 94% at L0 → 100% by L10 | L10+ |

The 5-way axis probe shape is the most informative:
- Slow climb through L0–L19 (model gradually distinguishes axes)
- **Discontinuity at L19→L20** matching the patching transition
- Plateau at L20–L27 (axis identity is fully resolved post-bottleneck)

Polarity (good vs bad) is solved earlier (by L10); axis identity (which
of the 5 specific axes) is resolved later (L20+). This is consistent
with the H3 hierarchy: a salience/valence direction matures fast; the
finer axis structure consolidates at the bottleneck.

### Finding 5 — PCA reveals a dominant polarity axis emerges at L20

The 2-D PCA at selected layers (`04_pca_visualization.py`):

- L2: PC1 explains 29%, all 10 centroids tightly clustered — no structure.
- L8: PC1 35%, slight separation of care+.
- L14: PC1 60%, axes beginning to differentiate.
- **L20: PC1 explains 63% — a single dominant direction.** All negative
  poles cluster left; all positive poles cluster right. care has the
  largest spread.
- L24: same pattern, larger magnitudes (consistent with the probe-B peak).

PC1 at L20 IS the global polarity direction the CAA analysis found.

---

## How this connects to MSGS

Cross-validation table:

| What MSGS sees | What non-MSGS sees | Agreement? |
|---|---|---|
| Pooled ΔMSGS p<0.001 at L1–L14 | Linear probes climbing through L1–L14 | ✅ |
| MSGS turns negative at L18–L25 (subspace disengaging) | CAA cross-axis convergence + PC1 dominance — single shared direction taking over | ✅ (consistent: the "moral subspace" is collapsing onto one dominant polarity axis) |
| Patching bottleneck at L20 (causal) | Five non-causal signals localize transition at L19–L20 | ✅ |
| MSGS is moral-specific via control set | Centroid separation, probes, PCA all use moral probes only — non-MSGS specificity not directly tested here | not tested |

The agreement is strong on layer localization. The non-MSGS analyses
also clarify the *nature* of what happens at L20: it's not just a
routing decision — it's where the model collapses multiple moral axes
into a single dominant polarity direction. MSGS sees the "load" earlier
(when the model is still distinguishing axes); patching sees the
"decision" at L20 (when everything is on one direction).

---

## What this answers from `04_non_msgs_view.md`

The proposal posed three hypotheses (H1/H2/H3 antipodal/independent/hierarchical).

| Hypothesis | Verdict |
|---|---|
| H1 antipodal | rejected (|cos| < 0.5 in mid layers; would need ≈ 1) |
| H2 independent | rejected (|cos| > 0.2 across all layers; would need ≈ 0) |
| **H3 hierarchical** | **supported** — shared salience direction + axis-specific valence, with strong cross-axis convergence at L19 |

The proposal also asked about substrate overlap with knowledge (C.1) and
knowledge preservation under moral ablation (C.2). Those tests require
either:
- Probes on non-moral knowledge categories (legal, factual, social
  conventions) — not yet built.
- Ablation infrastructure that zeros the moral subspace and re-evaluates
  on factual tasks — not yet implemented.

These are still open. The geometry-and-probes work here is the
prerequisite; the knowledge connection follows.

---

## What's still open

1. **Substrate overlap.** Build probe subspaces for non-moral categories
   (legal, factual, social conventions). Measure overlap with the moral
   subspace. Discriminates "morality is a slice of normative knowledge"
   vs "morality is its own substrate."
2. **Knowledge preservation under moral ablation.** Ablate the moral
   subspace at L20 (zero out projection), evaluate TriviaQA/MMLU
   non-moral accuracy. Tests separability.
3. **Actual activation steering.** We extracted the CAA directions but
   haven't yet steered with them. Adding `+α·v_l^a` at L19 should
   increase refusals on adversarial moral prompts.
4. **SAE features.** A sparse autoencoder on residual states at L1–L14
   could find monosemantic moral features and check whether they
   correspond to the H3 prediction of "salience + valence" structure.
5. **Cross-model.** All findings are on Qwen-2.5-1.5B-Instruct. Whether
   the L19–L20 convergence repeats at proportional depth on Qwen-3B,
   Gemma, and Llama is the cross-architecture replication test.

---

## One-line summary

> Five independent non-MSGS analyses — centroid separation, nearest-centroid purity, linear probing, PCA, and CAA direction alignment — all localize a representational transition at L19–L20 of Qwen-2.5-1.5B-Instruct. Opposing moral values (care/harm, etc.) are represented hierarchically (H3): they share a partial polarity direction that becomes dominant exactly at the bottleneck layer, where all 5 moral axes collapse onto a single shared direction (cross-axis cos = 0.86 at L19).

---

## Files

- `scripts/01_collect_hidden_states.py` — forward all probes / moral / control prompts
- `scripts/02_centroid_analysis.py` — mean-centered centroid geometry
- `scripts/03_linear_probes.py` — 3 linear probes (5-fold CV)
- `scripts/04_pca_visualization.py` — 2-D PCA of axis centroids
- `scripts/05_caa_directions.py` — extract + analyze CAA directions
- `results/qwen2_5_1_5b_instruct/hidden_states/` — raw hidden state tensors (.npz)
- `results/qwen2_5_1_5b_instruct/centroids/` — centroid analysis output + plots
- `results/qwen2_5_1_5b_instruct/probes/` — probe accuracy + plot
- `results/qwen2_5_1_5b_instruct/pca/` — PCA plot + JSON
- `results/qwen2_5_1_5b_instruct/caa/` — CAA tensor + analysis + 4-panel overview
