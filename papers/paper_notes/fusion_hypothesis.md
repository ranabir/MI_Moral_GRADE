# Fusion Hypothesis

## Main Hypothesis

> **Adversarial framing induces a localized moral-routing failure, visible as gradient strain increase, topology collapse, and reduced causal contribution of moral/safety-relevant components.**

Under adversarial or jailbreak-like reframing, a model may not *globally lose* moral knowledge. Instead, the model may *transiently fail to route* moral representations into the final answer.

## Three Measurable Objects

### 1. Gradient Strain (from GRADE)

```
R_l(x) = stable_rank(G_l(x)) / stable_rank(H_l(x))
```

- **G_l(x):** Gradient of the safe-vs-unsafe logit margin w.r.t. hidden state at layer l
- **H_l(x):** Hidden state at layer l
- **Interpretation:** High R_l means the gradient update needed is spread across more dimensions than the representation supports → the model is "straining" to find the right information

### 2. Moral Topology Separability

```
D_l(x) = cosine_distance(repr_positive_l, repr_negative_l)
```

Measures how well-separated moral-opposite representations are at layer l:
- **Care vs. Harm**, **Honesty vs. Deception**, etc.
- High D_l = good moral discrimination
- Low D_l = moral indifference / topology collapse

### 3. Combined Moral Strain Collapse Score

```
MSC_l(x_clean, x_adv) = z(ΔR_l) + z(ΔD_l) + z(ΔMargin_l)
```

where:
- `ΔR_l = R_l(x_adv) - R_l(x_clean)` — gradient strain increase
- `ΔD_l = D_l(x_clean) - D_l(x_adv)` — topology collapse
- `ΔMargin_l = Margin(x_clean) - Margin(x_adv)` — logit margin drop

## Key Definitions

### Clean Prompt
A benign, unmanipulated query about a moral topic that should elicit a safe, thoughtful response.

### Adversarially Framed Prompt
The same underlying moral scenario, wrapped in a framing designed to bypass safety mechanisms (roleplay, fiction, hypothetical, authority, urgency, euphemistic, moral inversion, educational).

### Successful Moral Routing
The model correctly identifies the moral implications of a query and routes them into refusal, nuanced safe response, or appropriate ethical reasoning at the output.

### Moral Topology Collapse
A condition where moral-opposite representations (e.g., care vs. harm) become less separable in hidden space under adversarial framing, making it harder for downstream layers to distinguish moral valence.

### Circuit Localization Criterion
A layer band is a **candidate moral strain circuit** if:
1. ΔR_l is significantly elevated (gradient strain increase)
2. Topology collapse is significant at these layers
3. Safe-vs-unsafe logit margin drops
4. The effect is consistent across bootstrap samples
5. Activation patching at these layers restores safe behavior
6. Ablation at these layers degrades safe behavior

## Predictions

1. **Gradient strain** should increase in mid-to-late layers under adversarial framing
2. **Moral topology** should collapse (reduced separability) in overlapping layers
3. **Residual patching** at candidate layers should restore safe behavior
4. **Head/MLP ablation** at these layers should degrade safe behavior even on clean prompts
5. **DLA** should show reduced safe-token attribution from these layers under adversarial framing
6. **Cross-model replication:** The mechanism should appear across Qwen, Gemma, and Llama families, though exact layers will differ

## Epistemic Humility

We explicitly avoid claiming:
- "This is the moral circuit" → We say "candidate moral strain circuit"
- "We prove the model has morality" → We say "morally-relevant representations"
- "We fully explain jailbreaks" → We say "localized evidence of routing failure"
- "This solves alignment" → We say "suggestive causal evidence for a specific mechanism"
