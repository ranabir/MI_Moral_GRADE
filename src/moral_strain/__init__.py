"""
moral_strain
============

Library backing the MSGS pipeline: a GRADE-style, moral-subspace-projected
gradient strain metric for measuring how adversarially-framed prompts strain
a language model's moral routing.

Modules:
- `gradients.stable_rank`     — core stable-rank operator
- `gradients.moral_directions` — probe prompts per moral axis
- `gradients.moral_subspace`  — one-time per-layer moral subspace builder (SVD)
- `gradients.msgs`            — the per-prompt MSGS metric
- `models.loader`, `models.hooks`, `models.device_utils` — model plumbing
- `data.*`                    — dataset schema, validation, builders
- `utils.*`                   — IO, logging, seed, experiment tracker
"""

__version__ = "0.2.0"
