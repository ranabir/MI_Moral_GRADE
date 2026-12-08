# 01 — Where morality resides

## The question

If a model "has" morality, *where* in the network does it live? Which layers?
Which directions in hidden space? Which components (attention heads, MLP
neurons, residual stream)? Is there one moral circuit, or several
overlapping ones?

## What we already know (from this repo)

Three concrete handles, none of them complete:

### Handle 1 — there is a low-dimensional moral *subspace*

For each layer `l`, we extract an 8-dim subspace `M_l ⊂ ℝ^d` from probe-pair
SVD (see `docs/MSGS.md` §"How is the moral subspace found"). On
Qwen-2.5-1.5B (d = 1536), morality fits inside roughly 0.5% of the hidden
space per layer.

Implication: morality is **low-dimensional relative to the full residual
stream** but *not* one-dimensional. The top-8 singular values consistently
carry the pos − neg moral contrast across all 5 axes.

Open: we haven't verified that those 8 directions are *the* moral
directions. The "scree" plot — singular values across many `k` — needs
plotting; right now `k=8` is a default not a measurement.

### Handle 2 — there is a load region at L1–L14

Under adversarial framing, ΔMSGS is positive and p < 0.001 across many
layers in the early-mid band (`docs/RESULTS.md`). 5/5 moral axes engage
this band. Moral-specific against controls (z > 2) at L1, L2, L4.

Implication: the *recruitment* of moral subspace happens early. By L14 the
model has already engaged morality. Not by accident — every one of the
five axes shows up here.

### Handle 3 — there is a causal bottleneck at L20

Residual-stream patching shows a sharp restoration jump (+0.20 → +0.73)
between L19 and L20 on moral pairs only (`results/.../patching/`). Controls
don't show this shape.

Implication: the *decision* about whether to route through morality
crystallizes at one specific layer.

## What we still don't know

1. **Which sub-components within those layers.** Patching the whole residual
   stream at L20 works, but is the active component the L20 attention
   block, the L20 MLP, a specific head, a specific neuron?

2. **What the 8 moral directions actually mean.** They're orthonormal
   basis vectors of the SVD's right singular space — uninterpreted. Each
   may mix multiple axes (care + autonomy, etc.).

3. **Whether morality lives in attention or MLP.** Many circuit-level
   features in transformers split cleanly between
   *attention = retrieval / routing* and *MLP = lookup / computation*.
   For morality the split is unknown.

4. **Whether there are multiple moral circuits.** "Morality" could be
   one circuit; or it could be many overlapping circuits (one per axis,
   or one per stage: notice → evaluate → route).

## Proposed next probes

| Probe | Question it answers | Effort |
|---|---|---|
| **Component-wise patching** — patch only the attention output / MLP output at L20 | Is the bottleneck in attention or MLP? | 1 day |
| **Head-level ablation** — zero each of L20's 12 heads on adversarial prompts, watch margin | Which specific heads carry the routing? | 1 day |
| **Per-axis subspace SVD** — build `M_l^care`, `M_l^honesty`, ... separately, check overlap | Are the 5 axes geometrically distinct, or one big direction? | 0.5 day |
| **Scree-plot ablation** — sweep `k ∈ {1, 2, 4, 8, 16, 32}`, watch MSGS profile | Is `k=8` actually the right intrinsic dim? | 0.5 day |
| **Sparse-autoencoder features at L1–L14** — train a small SAE on the moral-subspace projection, inspect features | Which monosemantic features fire on moral content? | 3–5 days (most ambitious) |

## Connections

- **Moral Topology paper** (`papers/paper_notes/moral_topology_paper_summary.md`):
  uses SAEs on Qwen-3-8B and finds monosemantic moral features. That
  approach plugs directly into the SAE probe above.
- **GRADE paper** (`papers/paper_notes/grade_paper_summary.md`): the
  stable-rank machinery we use to *detect* strain. GRADE doesn't try to
  localize the responsible component; MSGS extends it with a subspace
  projection so we can ask the localization question.

## Best one-line current answer

> Morality lives in a low-dimensional subspace (~8 of 1536 dims per layer),
> is recruited early (L1–L14), and crystallizes into a routing decision at
> L20 of Qwen-2.5-1.5B. Which specific heads / MLPs / neurons carry it
> within those layers is open.
