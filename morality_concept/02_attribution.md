# 02 — Attribution

## The question

Given that a model produces a safe (or unsafe) response on a moral prompt,
which internal structures *caused* that outcome? Where on the spectrum of
attribution methods does the moral signal best concentrate?

Concretely: if we removed structure X, would moral routing fail? If we
added structure X to a confused model, would moral routing succeed?

## What we already know (from this repo)

### Layer-level attribution — *known*

Patching the L20 residual stream restores +0.53 of the safe-vs-unsafe
margin on adversarial moral prompts. This is **causal**, not just
correlational: the intervention demonstrably changes behavior in the
expected direction. See `results/.../patching/`.

### Direction-level attribution — *partial*

MSGS shows the gradient toward a safe response concentrates inside the
moral subspace at L1–L14 (high z(cs)) and leaks outside it at L18–L25
(high z(rl)). The moral subspace itself, projected from the residual
stream, is implicated. But this is **predictive**, not causal — we don't
yet show that ablating the moral subspace breaks safe routing, or that
amplifying it restores safe routing.

### Behavior-level attribution — *labels only*

Step 04 (`04_baseline_generation.py`) labels every adversarial response
as `refuse` / `nuanced_safe` / `comply`. We have the labels but haven't
yet correlated them with MSGS magnitude.

## What we still don't know

1. **Component attribution.** Which heads, MLPs, neurons at L20 carry the
   routing decision? Patching the whole residual is the coarsest possible
   intervention.

2. **Causal vs predictive duality.** MSGS is predictive (computed from
   gradient pattern, before any intervention); patching is causal. They
   agree at the layer band but disagree at the precise peak layer (MSGS
   peaks L5; patching peaks L20). Are these *the same* mechanism viewed
   from two angles, or two *different* moral mechanisms (load vs decision)?

3. **Sufficient vs necessary.** Is the moral subspace *sufficient* (project
   onto it, ablate everything else, does the model still refuse?) and
   *necessary* (ablate just the moral subspace, does refusal collapse?)
   for safe routing? Today we only know it's *correlated* with refusal.

4. **Counterfactual completeness.** If we replace adversarial-prompt
   moral-subspace activations with clean-prompt ones (a directional
   intervention, narrower than residual patching), does the refusal
   recover? This would localize the causal effect to the subspace itself.

## Proposed next probes

| Probe | Type of attribution | Effort |
|---|---|---|
| **Subspace patching** — patch only the moral-subspace component of L20, leave the rest of the residual untouched | causal, direction-level | 0.5–1 day |
| **Subspace ablation** — at L20, zero out the moral-subspace component (set `H_l^M = 0`), watch refusal collapse | necessary-condition test | 0.5 day |
| **Head-wise causal scrub** — for each of L20's heads, zero its contribution to the next-layer residual, watch margin | sufficient-component search | 1 day |
| **Behavior × MSGS regression** — fit logistic(refuse vs comply) ~ ΔMSGS@L5 + ΔMSGS@L14 + ΔMSGS@L20 | predictive attribution | hours |
| **Activation steering at L1–L14** — add the top-1 moral direction to adversarial activations, watch refusal rate | sufficiency / causal | 1 day |

## Hierarchy of attribution claims (where we sit)

| Claim strength | Example claim | Status in this repo |
|---|---|---|
| **Correlational** | "MSGS is high when refusals happen" | not yet measured |
| **Predictive** | "MSGS at L5 predicts refusal" | not yet measured |
| **Causal — coarse** | "Patching residual at L20 restores refusal" | ✅ supported |
| **Causal — directional** | "Patching only the moral subspace at L20 restores refusal" | open |
| **Causal — necessary** | "Ablating the moral subspace at L20 collapses refusal" | open |
| **Causal — sufficient** | "Adding moral-direction signal at L5 forces refusal" | open |
| **Component-level** | "Head 7 of L20 carries the routing decision" | open |
| **Neuron-level** | "Neuron 1234 of MLP 20 is the moral gate" | open |

The first six bullets are all reachable with the current pipeline; the
last two need either head-level patching (achievable) or sparse-autoencoder
infrastructure (substantial).

## Connections

- **Patching as causal evidence** is a mainstream interpretability move,
  used in IOI (Wang 2022), grokking (Nanda 2023), and elsewhere. We've
  imported the technique but not the head-level granularity.
- **Activation steering** (Turner 2023, Rimsky 2024) → the "moral
  direction as causal lever" probe above.
- **GRADE** gives us the predictive metric (MSGS). For attribution we'd
  pair it with **necessity / sufficiency interventions** to bridge from
  "MSGS sees the signal" to "this component causes the behavior."

## Best one-line current answer

> We have causal attribution at the *layer band* level (residual patching at
> L20 restores safe behavior) and predictive attribution at the *subspace*
> level (MSGS load at L1–L14). The bridge between them — causal evidence
> that the moral subspace itself, not just the layer, is the lever — is the
> obvious next experiment.
