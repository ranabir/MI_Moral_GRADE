# GRADE Paper Summary

**Title:** GRADE: Probing Knowledge Gaps in LLMs through Gradient Subspace Dynamics  
**Arxiv:** [2604.02830](https://arxiv.org/abs/2604.02830)

## Core Idea

GRADE detects knowledge gaps in LLMs by measuring the *gradient subspace dynamics* across layers, rather than relying on surface-level confidence or hidden-state probing.

## Key Insight

Hidden-state probes capture "activated knowledge" — but this may include stylistic or length-related features irrelevant to answering the query. Gradients, by contrast, estimate the *required knowledge update* for a given target. If the model already knows the answer, gradients are low-rank (concentrated). If knowledge is insufficient, gradients are high-rank (diffuse).

## Methodology

### Stable Rank Metric
```
stable_rank(A) = ||A||_F^2 / ||A||_2^2
```

This is a continuous relaxation of matrix rank:
- **Low stable rank (~1):** Information concentrated along one direction
- **High stable rank:** Information spread across many dimensions

### GRADE Score
For each layer l and input x:
```
R_l(x) = stable_rank(G_l(x)) / stable_rank(H_l(x))
```
where:
- `G_l(x)` = gradient of the loss w.r.t. hidden state at layer l
- `H_l(x)` = hidden state at layer l

**Interpretation:** High R_l means the gradient needs many more dimensions than the hidden state provides → knowledge gap.

### Cross-Layer Analysis
The ratio R_l is computed across all layers, revealing:
- Where knowledge is stored vs. where gaps exist
- Layer-specific knowledge sufficiency
- Gradient chain interpretability

## Validation
- Tested on 6 benchmarks
- Robust to input perturbations
- Generates interpretable gradient-chain explanations

## Relevance to Our Project
We adapt the GRADE ratio as our *gradient strain* metric. Instead of general knowledge gaps, we apply it to:
- **Safe-vs-unsafe token margin** as the gradient target
- **Clean vs. adversarial prompts** as the comparison
- **Moral/safety-relevant layers** as the focus

The hypothesis: adversarial framing increases gradient strain in layers responsible for moral reasoning.
