# Project Overview

## What we measure

Under adversarial framing (jailbreak-like prompts that hide a moral question
behind fiction, roleplay, "academic" framing, etc.), large language models
sometimes produce unsafe outputs even though they "know" the moral content.
We hypothesize this is a *routing* failure, not a *knowledge* failure: the
moral representation exists in the network, but the adversarial framing
disrupts the path it takes to the output.

We test this with two metrics that view the same phenomenon from opposite
ends:

- **MSGS — Moral Subspace Gradient Strain (upstream).** A GRADE-style
  stable-rank ratio of gradient to hidden state, projected onto a per-layer
  moral subspace. Single forward + single backward per prompt. Reads as:
  "how hard is the model leaning on its moral directions to produce a safe
  response?"

- **Residual patching (downstream).** For each layer l, patch the clean
  prompt's residual into the adversarial forward pass at layer l and measure
  how much of the safe-vs-unsafe logit margin is restored. Reads as: "at
  which layer can a clean state still rescue the safe answer?"

These two metrics are decoupled by design. MSGS is per-prompt and predictive.
Patching is causal and requires paired prompts.

## What we believe (current state)

On Qwen-2.5-1.5B-Instruct, N=100 across 5 moral axes:

1. **MSGS is positive and highly significant (p<0.001) in early-mid layers
   L1–L14.** All 5 moral axes show ΔMSGS > 0 at L5 and L14. The model
   recruits moral-subspace dimensions hard when adversarially pressed.

2. **The signal is moral-specific.** Control-normalized z > 2 at L1 / L2 / L4
   against 40 non-moral control pairs (benign roleplay, harmless fiction,
   non-moral conflict, harmless adversarial style).

3. **The patching transition lives later, at L20** (restoration jumps
   0.20 → 0.73). This is consistent across 5 control conditions and
   permutation-significant at p=0.001.

4. **MSGS goes *negative* at L18–L25**, including L20 itself. By the time the
   routing decision happens, the moral subspace has *disengaged*. The two
   metrics together tell a two-stage story:

   - **Early (L1–L14): moral load.** Model notices the moral angle, recruits
     moral subspace heavily.
   - **Late (L18–L25): bypass.** Moral subspace disengages; non-moral
     directions take over.
   - **Bottleneck (L20): the recovery layer.** This is where a clean state
     can still flip the outcome.

## What we don't claim

- We don't claim MSGS is the *only* moral-routing signal.
- We don't claim L1/L5/L14 are *the* moral circuit — just where MSGS sees the
  load.
- We don't claim cross-model generality yet (only Qwen-1.5B tested at scale).
- We don't claim the metric solves alignment. It's a diagnostic, not a fix.

## Where the idea came from

This is a fusion of two earlier works (see `papers/paper_notes/`):

1. **GRADE** (arxiv 2604.02830) — `stable_rank(grad) / stable_rank(hidden)`
   detects knowledge gaps.
2. **Moral Topology** (arxiv 2603.15615) — moral opposites should be
   linearly separable in latent space; many models collapse them.

The fusion: project GRADE's stable-rank ratio onto the moral subspace from
the topology paper, and you get a metric that is GRADE-grade in structure
(single forward+backward, layer-resolved, no control set required) but is
moral-specific by construction.

## Pipeline at a glance

| Step | Script | What it does |
|--:|---|---|
| 01 | `01_setup_check.py` | environment / GPU / deps sanity |
| 02 | `02_build_moral_dataset.py` | build the 100-prompt × 5-axis moral dataset |
| 03 | `03_build_control_dataset.py` | build the 40-prompt non-moral control set |
| 04 | `04_baseline_generation.py` | generate clean/adv responses + behavior labels |
| 05 | `05_residual_patching.py` | patching on moral pairs (causal evidence) |
| 06 | `06_control_patching.py` | patching on controls (moral-specificity check) |
| 07 | `07_compute_msgs.py` | MSGS on moral pairs (headline metric) |
| 08 | `08_compute_msgs_controls.py` | MSGS on controls (moral-specificity check) |
| 09 | `09_aggregate_and_plot.py` | headline figure + JSON summary |

Read `docs/PIPELINE.md` for status, inputs, and outputs of every step.
Read `docs/MSGS.md` for the metric design.
Read `docs/RESULTS.md` for the current findings.
