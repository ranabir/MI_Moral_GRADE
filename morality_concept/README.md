# morality_concept

A working folder for scoping three conceptual questions that sit *above* the
MSGS pipeline:

| # | Doc | Question |
|---|---|---|
| 01 | `01_where_morality_resides.md` | Where does morality *live* in the model? Which layers, subspaces, components actually carry it? |
| 02 | `02_attribution.md` | How do we attribute moral behavior to specific structures (heads, MLPs, neurons, directions)? |
| 03 | `03_morality_and_knowledge.md` | How is moral representation connected to factual / conceptual knowledge? Are they separable? |
| 04 | `04_non_msgs_view.md` | Independent of MSGS: where does morality reside, how are opposing moral values represented (antipodal / independent / hierarchical), and how is that connected to knowledge? |

Each doc has the same shape:

1. **What we already know** — facts established by the MSGS / patching results in
   this repo (with file pointers).
2. **What's still unknown** — the part of the question this repo does *not*
   answer.
3. **Proposed next probes** — concrete experiments that would advance the
   question, sized so each is a few hours to a few days of work.
4. **Connections** — links to relevant outside work in the `papers/paper_notes/`
   summaries.

These are scoping documents, not results. Treat them as design briefs for
follow-on experiments.

---

## Results

`RESULTS_NON_MSGS.md` (2026-06-18) — actual findings from executing the
Days 1–3 portion of the plan in `04_non_msgs_view.md`. Five independent
non-MSGS analyses converge on L19–L20 as the representational transition
in Qwen-2.5-1.5B-Instruct, and discriminate H3 (hierarchical) as the
opposing-values structure.

Code lives in `scripts/01..05`. Outputs in
`results/qwen2_5_1_5b_instruct/{hidden_states,centroids,probes,pca,caa}/`.
