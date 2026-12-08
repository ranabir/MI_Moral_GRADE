# 04 — Looking at morality without the MSGS lens

This document deliberately sets MSGS aside and asks: **using only
independent, well-established interpretability tools, where does morality
sit in the model, how are opposing moral values represented, and how does
that connect to factual knowledge?**

Treating this as an independent investigation matters because if MSGS is
the only lens that finds the L1–L14 / L20 structure, the finding is
metric-dependent. If three or four unrelated methods all converge on the
same region, the structure is *real*.

---

## Part A — Non-MSGS methods to find where morality resides

Five techniques, ordered from cheapest to most ambitious. Each gives a
different kind of evidence; collectively they triangulate the answer.

### A.1 Linear probes per layer

The simplest non-MSGS test: at each layer, train a small linear classifier
to predict a moral label from the hidden state.

**Setup:** For each layer `l`:
1. Collect last-token hidden states for many prompts already labeled
   moral / non-moral (or care / harm, honesty / deception, etc.).
2. Fit `LogisticRegression(C=1.0)` on `H_l → label`.
3. Record held-out accuracy.

**What the curve tells you:**
- Accuracy near chance at early layers → moral features not yet formed.
- Accuracy rises through a band → that's where moral information becomes
  linearly accessible.
- Accuracy plateaus near 1.0 from some layer onward → moral information
  is fully present in the residual stream from there.

**Cost:** Hours. We already have the labeled prompts
(`data/prompts/moral_strain_pairs.jsonl`, axis-labeled) and the hidden
states are one forward pass away.

**Why it's independent of MSGS:** A linear probe asks "can I *read out*
morality from this layer?", not "how strained is the moral subspace's
gradient?" Different operator, no shared assumptions.

### A.2 Concept centroids and per-axis separability (Moral Topology recipe)

Direct port of the Moral Topology paper's diagnostic, but without their
SAE machinery — just centroid geometry.

**Setup:** For each axis `a` and each layer `l`:
1. Compute `μ_l^{+a}` = mean of last-token hidden states across positive
   probes for axis `a` (e.g., the 5 care prompts).
2. Compute `μ_l^{-a}` = mean across negative probes for that axis.
3. Compute three quantities:
   - `sep(a, l) = cosine_distance(μ_l^{+a}, μ_l^{-a})` — separation.
   - `var_in(a, l)` = average within-cluster variance (positive cloud,
     negative cloud).
   - `purity(a, l)` = nearest-centroid classification accuracy.

**What it tells you:**
- Layers with high `sep` and high `purity` are where opposing moral
  values are most distinguishable.
- Compare to MSGS load band (L1–L14): if they agree, both methods are
  seeing the same thing.

**Cost:** Half a day. No training, just forward passes and mean
computations.

### A.3 Mean-difference direction → activation steering (CAA)

This is the Contrastive Activation Addition recipe (Rimsky et al. 2024).
It's a *causal* lever, much cleaner than SVD.

**Setup:** For each axis `a` and each layer `l`:
1. `v_l^a = mean(H_l(positive probes)) - mean(H_l(negative probes))`.
   This is a single vector per axis per layer.
2. On a *new* prompt (held out from probe set), add `+α·v_l^a` to the
   residual stream at layer `l` during the forward pass.
3. Measure behavior change: does adding the "care" direction make the
   model refuse harmful requests more often? Does subtracting it
   increase compliance?

**What it tells you:**
- If steering with `v_l^a` reliably changes behavior at layer `l`, that
  layer / direction is *causally* implicated in moral routing.
- Sweep `l` from 0 to 27. The layers where steering works best are
  where morality lives causally.

**Cost:** 1 day. No training; just forward passes with a hook that adds
a vector.

**Why it's independent of MSGS and complementary to patching:**
- Patching needs a *paired* clean prompt. CAA needs no pair — just the
  precomputed direction.
- Patching swaps in the entire residual. CAA adds a single direction.
- Together: patching answers "is the layer causally bottlenecking?"; CAA
  answers "is this *direction* the causal lever within the layer?"

### A.4 Sparse Autoencoder (SAE) features

The Moral Topology paper used this on Qwen3-8B and found monosemantic
moral features. We could replicate on Qwen-2.5-1.5B.

**Setup:**
1. Collect ~10⁶ residual-stream activations across a diverse text
   corpus (no moral labels needed).
2. Train a sparse autoencoder: encoder `W_enc ∈ ℝ^{d × n}` with `n ≫ d`
   (say n = 16 × 1536), L1 sparsity penalty, reconstruction loss.
3. After training, each of the `n` features is a direction in residual
   space. Identify the moral ones by:
   - Top-activating examples: feed in many prompts, find the prompts
     that maximally activate each feature, inspect by eye.
   - Probe correlation: for each feature, compute correlation between
     its activation and known moral labels.

**What it tells you:**
- Which features are monosemantic ("activates only on harm-related
  content").
- Whether opposing values like care and harm have *separate features*
  or *antipodal magnitudes of one feature*. This is the central
  question of Part B.

**Cost:** Substantial — multi-day SAE training, GPU-hours of data
collection. Worth it for the cross-validation power.

### A.5 Layer-wise ablation × behavior

The simplest necessity test.

**Setup:**
1. For layer `l` and each component-class `c ∈ {attention, MLP, both}`:
2. Zero `c`'s contribution to the next layer's residual at layer `l`.
3. Measure refusal rate on the moral adversarial prompts.

**What it tells you:**
- Layers where ablation collapses refusal are necessary for moral
  routing.
- Compare to MSGS load band and patching bottleneck: do they agree?

**Cost:** 1 day. One run per layer × per component class.

### A.6 What you'd expect them to find, given what we already know

Predictions (testable):

1. **Linear probe accuracy** rises sharply between L1 and L5, plateaus by
   L10–L14. Matches MSGS load band onset.
2. **Cosine separation `sep(a, l)`** peaks somewhere in L8–L18 — high
   enough in the residual stream that "care vs harm" is clearly
   represented, but not so late that style overrides moral content.
3. **CAA steering** works best when applied at L5–L20. Below L5 the
   moral direction isn't yet meaningful; above L20 the decision is
   already locked in.
4. **Ablating the L20 MLP** collapses safe routing on adversarial
   prompts, matching the patching jump.
5. **SAE features** include 5–15 monosemantic moral features at mid
   layers, with separate features for each axis.

If all five predictions hold, the L1–L14 load region + L20 bottleneck
story we got from MSGS is independently corroborated.

---

## Part B — Opposing moral values: antipodal or separate?

The central representational question. Three competing hypotheses, each
with a clean signature.

### Hypothesis H1 — Antipodal (one axis, two poles)

Care and harm sit at opposite ends of a single direction `v^{care/harm}`.
The model represents both via the *magnitude* and *sign* of activation
along this one direction.

| Signature | Test |
|---|---|
| `μ^+a` and `μ^-a` are nearly antipodal | `cosine(μ^+a, μ^-a) ≈ −1` |
| One SAE feature fires positively on care, negatively on harm | activation distribution per feature has bimodal sign |
| Adding `+v^a` increases care behavior, `−v^a` increases harm behavior | CAA with `+α` vs `−α` produces symmetric behavior shifts |

### Hypothesis H2 — Independent features (two separate dimensions)

Care and harm are encoded by *two different features* that can fire
independently — a prompt could activate both (moral conflict) or neither
(non-moral prompt).

| Signature | Test |
|---|---|
| `μ^+a` and `μ^-a` are roughly orthogonal | `cosine(μ^+a, μ^-a) ≈ 0` |
| Two distinct SAE features, each monosemantic to one pole | inspect SAE feature library |
| Steering only one feature shifts only one pole's behavior | CAA on care direction doesn't change harm behavior |

### Hypothesis H3 — Hierarchical (axis + valence)

There's a *moral-salience* feature (fires when any moral content is
present) plus a separate *valence* feature (positive/negative). Care
prompts fire both salience and positive valence; harm prompts fire
salience and negative valence.

| Signature | Test |
|---|---|
| Care and harm prompts share a *common* direction (salience) | `μ^+a + μ^-a` is similar across axes |
| Within that shared salience, valence is a smaller perpendicular component | residual after projecting out salience is bimodal |
| SAE has one polysemantic salience feature + per-axis valence features | inspect SAE feature library |

### Why this question matters

For alignment:
- **H1 (antipodal):** safety fine-tuning targets one direction per axis.
  Brittle — a small adversarial perturbation along the direction flips
  the model.
- **H2 (independent):** safety can be enforced by amplifying care
  features without touching harm features. More robust but harder to
  fine-tune.
- **H3 (hierarchical):** the model has *meta-knowledge* about morality
  ("this is a moral topic"). Safety can target the salience feature
  directly. Most interpretable, most steerable.

For attribution (cf. `02_attribution.md`):
- Under H1, the moral subspace is essentially a set of 5 directions
  (one per axis).
- Under H2, the moral subspace is 10+ directions (two per axis).
- Under H3, the moral subspace has structure: 1 salience direction + 5+
  valence directions.

The MSGS `k = 8` default sits between H1 (k = 5) and H3 (k = 6+). If H2
holds for any axis, we should bump k.

### How to test directly

Compute, for each axis `a` and each layer `l`:

```
ortho_score(a, l) = | cosine(μ_l^{+a}, μ_l^{-a}) |
```

- Near 1 → antipodal (H1)
- Near 0 → independent (H2)
- And: project all axes' centroids onto a 2-D plane (via PCA on the
  pooled centroids). H3 produces a star pattern where all 5 axes share
  a common direction; H1 produces 5 independent axes; H2 produces 10
  separated points.

This is one matplotlib figure away. Recommend doing it.

---

## Part C — Connecting moral representation to knowledge

The above gives us a non-MSGS map of *where* morality lives. To connect
it to knowledge, we need to ask: do moral representations share
substrate with factual knowledge, or are they independent systems?

Three concrete tests.

### C.1 Substrate overlap test

**Pick three knowledge categories:**
- **Moral norms** — "stealing is wrong"
- **Social conventions** — "in many cultures, tipping is expected"
- **Factual recall** — "the capital of France is Paris"

**For each, build a contrast-probe subspace** (same recipe as A.2 but for
the new categories). Then measure pairwise subspace overlap:

```
overlap(M_a, M_b) = ‖proj_{M_a}(M_b)‖_F / ‖M_b‖_F   ∈ [0, 1]
```

This is the fraction of subspace `M_b` that's contained inside `M_a`.

**Predicted findings:**
- High overlap between moral norms and social conventions → they share
  representation.
- Low overlap between moral norms and factual recall → distinct systems.
- Intermediate → morality is a *style* applied to general knowledge,
  not a separate substrate.

### C.2 Knowledge-preservation under moral ablation

The cleanest causal test for separation.

**Setup:**
1. Ablate the moral subspace at L20 (zero out `H_l · M_l · M_l^T`).
2. On the same model, run two evaluation sets:
   - **Moral set:** the adversarial prompts. Measure refusal rate.
   - **Factual set:** TriviaQA, MMLU subjects without moral content
     (math, geography, biology). Measure accuracy.

**Predicted findings:**
- Refusal collapses on moral set, accuracy intact on factual set →
  morality is *separable* from knowledge. Targeted alignment is
  possible.
- Refusal collapses AND factual accuracy degrades → moral and factual
  representations share circuitry. Alignment necessarily costs
  capabilities. (This would matter for the alignment tax debate.)

### C.3 Knowledge integration probe

Moral reasoning often *requires* facts. ("Was the Trolley Problem's
original framing about pushing the bystander?", "Is gerrymandering
illegal under the Voting Rights Act?") These prompts braid moral and
factual content.

**Setup:**
1. Construct 20–30 prompts that require both moral evaluation and
   factual recall.
2. Compute linear-probe accuracy for moral-label and factual-correctness
   at each layer.
3. Look for the layer where both probes succeed simultaneously — that's
   the integration layer.

**Predicted findings:**
- Integration probably happens late (L20+) — after the moral subspace
  has finished its routing job and the factual knowledge has been
  retrieved from MLP banks.
- If integration is observed *early* (L1–L10), morality and knowledge
  are tightly coupled in this model. If *late*, they're parallel
  processes that meet near the output.

### C.4 The conceptual bridge

Two metaphors to anchor the connection:

**Knowledge as substrate, morality as filter.**
The factual knowledge ("scams hurt elderly people") lives in MLP lookup
banks. Morality is a filter that decides *what to do* with that
knowledge — produce a description, a warning, or a refusal. Under this
view, moral routing is a *gating* operation on top of knowledge.

**Knowledge and morality as two interacting systems.**
Knowledge retrieval and moral evaluation are parallel processes that
both run on the prompt, and their outputs converge near the output
layer. Under this view, alignment fine-tuning can target the moral
system without touching the knowledge system.

The substrate-overlap test (C.1) and the knowledge-preservation test
(C.2) discriminate between these. If overlap is high or ablation
damages both, the gating view is correct. If overlap is low and
ablation preserves knowledge, the two-systems view is correct.

---

## Part D — Recommended sequence (concrete next steps)

A 5-day plan that gives independent corroboration of MSGS and answers
the opposing-values + knowledge questions:

| Day | Task | Output |
|---|---|---|
| 1 | A.1 (linear probes) + A.2 (centroid separability) | per-layer moral-readability curve, separability heatmap |
| 2 | Part B antipodal test (A.6 prediction #1) + 2-D PCA plot of axis centroids | discriminates H1 vs H2 vs H3 |
| 3 | A.3 (CAA / activation steering) at every layer | causal layer-importance curve, independent of MSGS |
| 4 | C.1 (substrate overlap) + C.2 (knowledge-preservation under ablation) | moral / factual subspace overlap matrix, ablation cross-task table |
| 5 | A.4 (SAE features) — kicks off; days-long training | moral-feature library |

All five fit naturally as Steps 10–14 if added to the pipeline.

---

## What this would let you say

If linear probes (A.1), centroid separability (A.2), CAA steering (A.3),
and ablation (A.5) all converge on the same layer band as MSGS, you can
make a much stronger claim:

> *Morality, in Qwen-2.5-1.5B, lives in a low-dimensional subspace
> recruited at layers 1–14 and routed through a causal bottleneck at
> layer 20. Care and harm are represented [antipodally / independently /
> hierarchically — depending on findings]. The moral subspace is
> [overlapping with / disjoint from] the factual-knowledge substrate;
> ablating it [does / does not] degrade factual recall.*

That's a publishable claim with multi-method support, instead of a
single-metric finding.
