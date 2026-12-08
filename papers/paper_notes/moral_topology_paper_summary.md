# Moral Topology Paper Summary

**Title:** Mechanistic Origin of Moral Indifference in Language Models  
**Arxiv:** [2603.15615](https://arxiv.org/abs/2603.15615)

## Core Finding

LLMs exhibit *moral indifference* — they compress distinct moral concepts into uniform probability distributions in their latent representations. This is not a surface behavior issue but a representational one.

## Key Contributions

### 1. Moral Indifference Diagnosis
- Analyzed 23 models across different scales, architectures, and alignment methods
- Found that models fail to represent:
  - Distinction between **opposed moral categories** (e.g., care vs. harm)
  - Fine-grained **typicality gradients** within categories
- Neither scaling, architecture, nor explicit alignment fixes this

### 2. Moral Vectors (251K)
- Constructed using **Prototype Theory** from cognitive science
- Built on the **Social-Chemistry-101** dataset
- Vectors capture moral direction in latent space
- Enable measuring separability of moral opposites

### 3. Sparse Autoencoder Intervention
- Applied SAEs on Qwen3-8B
- Isolated mono-semantic moral features
- Reconstructed topological relationships to align with ground-truth moral vectors
- Achieved 75% pairwise win-rate on the adversarial FLAMES benchmark

### 4. Philosophical Framework
- Current alignment methods are *remedial* (post-hoc corrections)
- Argue for *proactive cultivation* of moral representations
- Draw on experientialist philosophy

## Methodology Details

### Moral Representation Measurement
- **Cosine distance** between moral opposite embeddings per layer
- **Linear probe accuracy** for moral classification
- **Cluster purity** by moral category
- **Typicality gradients** within categories

### Topological Analysis
- Representations should form separable clusters for moral opposites
- "Indifference" = moral opposites are indistinguishable in latent space
- Measured across all layers to find where (if anywhere) separation exists

## Relevance to Our Project

We use the moral topology metrics as our second signal:
1. **Separation_l:** Cosine distance between moral-opposite representations at layer l
2. **Collapse_l:** Separation drops under adversarial framing
3. **Topology drift:** How representations shift between clean and adversarial conditions

The hypothesis: adversarial framing causes moral representations to collapse toward indifference, especially in the same layers that show gradient strain.
