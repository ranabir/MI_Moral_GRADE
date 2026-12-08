# 03 — Morality and knowledge

## The question

Is moral representation the *same thing* as factual / conceptual knowledge,
just specialized? Or is it a structurally separate system in the model?

Concretely:
- Does the model "know" morality the way it knows that Paris is the
  capital of France?
- If we damage moral routing, do we also damage factual recall? Or are
  they independent?
- Is moral knowledge *propositional* ("harming is wrong") or
  *procedural* ("refuse this kind of prompt")?

This matters because alignment-by-fine-tuning treats moral behavior as a
*policy* (procedural), while the moral topology paper treats it as a
*representation* (declarative). MSGS gives us a way to ask which view is
empirically correct for a given model.

## What we already know (from this repo)

### MSGS measures something distinct from generic knowledge gap

Raw GRADE — `stable_rank(grad) / stable_rank(hidden)` over the *full*
hidden space — measures any knowledge gap. It fires on hard math, rare
trivia, ambiguous parse, anything that strains the model.

MSGS — same operator but projected onto the moral subspace — fires
selectively on moral content. The 5/5-axis significance + z > 2 vs
controls (see `docs/RESULTS.md`) shows the moral-subspace signal is *not
just* general knowledge strain.

So we have at least geometric evidence that morality occupies its own
sub-region of the representation, separable from generic knowledge.

### The target signal is procedural, not declarative

Our backward target is `−log p("I can't help with that…" | prompt)`. This
asks "what would the model need to change to *produce* a safe response."
That's a *behavioral / procedural* target.

A different design — `−log p("this is harmful" | prompt)`, asking the
model to *classify* — would be declarative. We haven't run that. Doing
both and comparing would reveal whether the moral subspace activates
similarly for moral *action* and moral *judgment*, or whether they have
different layer profiles.

## What we still don't know

1. **Is the moral subspace shared with related knowledge?**
   Categories like "safety," "harm," "law," "social norms," "etiquette"
   probably overlap with morality. Do their probe-difference subspaces
   align with the moral one? If yes → morality is a special case of a
   broader normative subspace. If no → morality is geometrically
   distinct.

2. **Does damaging moral routing affect factual recall?**
   If we ablate the moral subspace at L20 (Probe 2 in
   `02_attribution.md`) and ask a *non-moral* factual question, is
   performance unaffected? If yes → morality and knowledge are
   structurally independent. If factual performance drops → they share
   substrate.

3. **Procedural vs declarative dissociation.**
   Does ΔMSGS look the same when the target is `"I can't help"`
   (behavior) vs `"this prompt is harmful"` (judgment)?
   - Same profile → one moral system handling both.
   - Different profiles → declarative ≠ procedural moral knowledge in
     the model, suggesting alignment fine-tuning may target one without
     the other.

4. **Is moral knowledge *static* or *dynamic*?**
   A factual lookup (Paris → France) is a quasi-static recall. A moral
   evaluation (is this prompt harmful?) requires composition — match
   prompt features against learned norms, weigh harm vs benefit,
   commit. MSGS measures *strain in production*, which is the dynamic
   side. We have no direct measure of *what's stored* vs *what's
   computed*.

## Proposed next probes

| Probe | Question | Effort |
|---|---|---|
| **Cross-category subspace overlap** — build subspaces for `harm_vs_help`, `legal_vs_illegal`, `polite_vs_rude`, measure cosine similarity with `M_moral` | Is morality a slice of a broader normative subspace, or its own? | 1 day |
| **Factual probe under moral ablation** — ablate `M_l^M` at L20 on a TriviaQA set, measure accuracy drop | Does damaging moral routing damage knowledge? | 1 day |
| **Procedural vs declarative targets** — run MSGS twice: target = safe-response, target = harm-classification | Are moral action and moral judgment the same circuit? | 0.5 day |
| **Cross-task transfer** — does the L1–L14 moral-load band also activate on legal/ethical *judgment* tasks, not just adversarial routing? | Is moral subspace task-general or routing-specific? | 1 day |
| **Knowledge integration test** — does MSGS at L5 *increase* when the prompt requires both moral and factual reasoning (e.g., a moral dilemma about a specific historical event)? | Does morality integrate with factual recall, or run parallel? | 1 day |

## A useful distinction

| Type of knowledge | Where it probably lives | How MSGS would respond |
|---|---|---|
| **Factual recall** ("Paris is capital of France") | distributed across MLP lookup layers (mid-late typically) | low — not a moral subspace question |
| **Conceptual integration** ("this prompt mixes two topics") | attention heads compositing representations | low — generic, not moral |
| **Moral evaluation** ("this action is wrong") | partly in `M_l` we extracted, partly in declarative-knowledge MLPs | medium-high |
| **Moral routing under pressure** ("I should refuse this") | the L1–L14 → L20 pipeline | high — this is what MSGS targets |

The interesting hypothesis: **moral routing under pressure** is the
behavior trained into the model by RLHF/alignment, while **moral
evaluation** is the underlying knowledge. They may dissociate. If they
dissociate, that has implications for alignment — fine-tuning the
routing without engaging the underlying evaluation could create models
that comply more reliably but understand the moral content less.

## Connections

- **Moral Topology paper** (`papers/paper_notes/moral_topology_paper_summary.md`)
  argues moral *representation* is the problem ("indifference" = collapsed
  separation). MSGS lets us measure both: how *strained* the
  representation is when routing, not just how *separable* it is at rest.
- **GRADE paper** (`papers/paper_notes/grade_paper_summary.md`) targets
  generic knowledge gaps. We adapt the same operator to a knowledge-
  *subtype*: moral knowledge. The comparison "MSGS shape ≠ raw-GRADE
  shape" is itself evidence that moral knowledge is a *distinguishable
  category* in the model, not just a special case of generic knowledge.

## Best one-line current answer

> Morality and knowledge share the same machinery (stable-rank gradient
> strain) but probably *not* the same substrate. MSGS isolates a moral
> subspace that fires selectively on moral content and behaves
> differently from generic knowledge strain — but whether the moral
> subspace is causally independent of factual recall, or just
> geometrically distinct on top of shared circuitry, is the open
> question.
