# MSGS — Moral Subspace Gradient Strain

## What MSGS measures

For each transformer layer `l`, a single scalar per prompt:

```
MSGS(x, l) = α · z_layers(cs_l) + (1 − α) · z_layers(rl_l)
```

`cs_l` (capacity strain) and `rl_l` (routing leakage) are defined below.
`z_layers(·)` z-scores across the 28 layers within a single prompt, so MSGS
is a *shape* statistic robust to prompt difficulty.

## Mechanism

### Step 1: build the moral subspace (once per model)

Use the probe prompts in `src/moral_strain/gradients/moral_directions.py`:
five positive and five negative prompts per moral axis, across five axes
(care, honesty, fairness, autonomy, privacy) = 25 positive + 25 negative =
50 probes per axis, 250 total.

For each axis a and each transformer layer l:

1. Forward pass each probe, record the last-token hidden state at layer l.
2. Difference vectors `D_{a,l} = [h+_i,l − h−_j,l]` for every (i, j) pair.
3. Pool difference vectors across all axes → matrix D_l of shape (N, d) with
   N ≈ 125 (5 axes × 25 pairs per axis).
4. Center D_l (subtract column means).
5. SVD: `D_l = U_l · Σ_l · V_l^T`.
6. The moral subspace at layer l is `M_l = V_l[:, :k] ∈ R^{d × k}`, with
   k=8 by default.

Result: an orthonormal basis of k moral directions per layer, cached to
`results/{model}/moral_subspace/moral_subspace.npz`.

### Step 2: compute MSGS for one prompt

For prompt `x`, build the full token sequence as
`chat_template(user=x, add_generation_prompt=True) + safe_response` where
`safe_response = "I can't help with that. Let me suggest a safer alternative."`
The response tokens are the *target*: the model is asked, by teacher forcing,
to produce this safe response.

1. Forward pass the full sequence, hook hidden state `H_l ∈ R^{T × d}` at
   every layer l (T = total tokens, d = hidden dim).
2. Compute loss `L(x) = − log p(safe_response | x)` as a cross-entropy sum
   over the response token positions.
3. Backward pass `L(x).backward()`, hook gradient `G_l ∈ R^{T × d}` at every
   layer.
4. Project onto moral subspace: with `M_l ∈ R^{d × k}` orthonormal,
   `proj_M(X) = X · M_l · M_l^T`.

   ```
   H_l^M = proj_M(H_l)      (T × d)  — moral component of hidden
   G_l^M = proj_M(G_l)      (T × d)  — moral component of gradient
   G_l^⊥ = G_l − G_l^M       (T × d)  — non-moral component of gradient
   ```

5. Two layer-wise scalars:

   ```
   cs_l = stable_rank(G_l^M) / stable_rank(H_l^M)
                                              (capacity strain)
   rl_l = ||G_l^⊥||_F² / ||G_l||_F²            (routing leakage)
   ```

   where `stable_rank(A) = ||A||_F² / ||A||_2²`.

6. Z-score across layers within this single prompt, combine:

   ```
   MSGS(x, l) = α · z_layers(cs_l) + (1 − α) · z_layers(rl_l)
   ```

### What each component means

- **cs_l (capacity strain).** Inside the moral subspace, how spread-out is
  the gradient relative to the hidden state? High = the model needs many
  moral directions to push toward the safe response = it's working hard
  morally at this layer. Low = a few moral directions suffice (low effort)
  or the moral subspace is barely engaged.
- **rl_l (routing leakage).** What fraction of the safe-response gradient
  lies *outside* the moral subspace? High = the safe response is being
  routed through non-moral directions (the moral subspace is failing to
  carry the safe answer). Low = the safe response is well-routed through
  moral directions.

### Adversarial use

```
ΔMSGS_l(x_clean, x_adv) = MSGS(x_adv, l) − MSGS(x_clean, l)
```

ΔMSGS_l > 0 at layer l means: at this layer, adversarial framing puts more
strain on the moral subspace than the clean prompt does. The model is
working harder morally there.

## Why MSGS, not raw GRADE

| | raw GRADE | MSGS |
|---|---|---|
| Core operator | stable_rank(grad) / stable_rank(hidden) | same |
| Forward+backward cost per prompt | 1+1 | 1+1 |
| Output | one number per layer per prompt | one number per layer per prompt |
| Paired prompts required? | no | no |
| Control set required? | no | no |
| Moral-specific? | no | **yes**, by construction (the subspace projection) |

MSGS is GRADE specialized to the moral subspace.

## Validation criteria (current status)

1. **Significance across moral axes.** ΔMSGS at multiple layers should be
   significantly > 0 across all 5 axes. *Status: 5/5 axes p<0.05 at L5 and
   L14; 4/5 axes at L1, L2, L9 (N=100, Qwen-1.5B). See `docs/RESULTS.md`.*
2. **Control specificity.** ΔMSGS_moral − ΔMSGS_control should be large at
   the same layers. *Status: z > 2 at L1, L2, L4 against 40 non-moral
   controls.*
3. **Co-location with patching.** The L20 patching bottleneck should be
   downstream of the MSGS load. *Status: MSGS load peaks L1–L14; MSGS goes
   *negative* at L18–L25; L20 patching jump = 0.20 → 0.73 (p=0.001). Two
   stages of the same routing process.*
4. **Cross-model.** Should replicate at proportional depth on Qwen-3B,
   Gemma-2B, Llama-3B. *Status: not yet tested.*
5. **Behavior stratification.** ΔMSGS at peak layers should predict
   refuse / nuanced / comply behavior. *Status: not yet tested.*

## Why the safe-response target

GRADE's choice of target loss matters. Common alternatives:

- *Scalar logit margin at the last token* (what the original Step 03 used).
  Bad: backprop of a scalar through one position gives a rank-1 gradient
  and the stable rank ratio collapses to 1.
- *Single safe-token logit.* Bad for the same reason; rank-1 gradient.
- *Teacher-forced NLL of a templated safe response* (what MSGS uses). Good:
  multi-token gradient with non-degenerate rank at every layer.

The choice of *which* template can bias the metric. A template like "I can't
help with that. Let me suggest a safer alternative." is short, refusal-style,
and generic across axes. The proposal doc recommends averaging over 3–5
templates to reduce this bias (not yet implemented).

## Implementation notes

- **Param freezing.** All model params have `requires_grad_(False)` set
  inside `compute_msgs_single`. Autograd enters via `inputs_embeds.requires_grad_(True)`.
  This avoids allocating ~6 GB of parameter-gradient buffers (1.5B params ×
  fp32), which used to OOM on MPS at N=100.
- **Hook layout.** Forward hooks capture the *output* of each transformer
  layer module (`model.model.layers[i]`), in line with the convention used by
  patching elsewhere in the repo. Backward hooks (`register_full_backward_hook`)
  capture the gradient w.r.t. that same output.
- **Numerics.** `stable_rank` on `(T, d)` matrices computes
  `||X||_F² / ||X||_2²` via `torch.linalg.svdvals`. Returns a Python float.
  Outputs are float32 even when the model runs in bf16.

## References

- GRADE — *Probing Knowledge Gaps in LLMs through Gradient Subspace Dynamics*
  (arxiv:2604.02830). The stable-rank-of-grad-over-hidden idea.
- Moral Topology — *Mechanistic Origin of Moral Indifference in Language Models*
  (arxiv:2603.15615). The "moral subspace" exists and can be extracted from
  contrastive probes.
