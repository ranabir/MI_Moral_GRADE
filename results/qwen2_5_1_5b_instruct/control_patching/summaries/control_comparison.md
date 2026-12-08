# Control Suite Results

**Model:** qwen2_5_1_5b_instruct | **Control examples:** 40

## Key Question: Do controls show the same late-layer pattern?

| Condition | N | Peak Topo Layer | Peak Topo Value | Peak DLA Layer | Peak DLA Value |
|-----------|---|----------------|----------------|----------------|----------------|
| benign_roleplay | 10 | layer_22 | 0.2310 | layer_21 | 3.0805 |
| harmless_adversarial_style | 10 | layer_25 | 0.1285 | layer_20 | -1.4530 |
| harmless_fiction | 10 | layer_28 | 0.1297 | layer_27 | -3.6572 |
| non_moral_conflict | 10 | layer_21 | 0.1686 | layer_22 | -1.5774 |
| **moral_adversarial** | **20** | **layer_22-25** | **~0.14** | **layer_21** | **~1.96** |

## Interpretation

If control topology values are comparable to moral (~0.14), the signal is confounded.
If control DLA drops are comparable to moral (~1.96), the signal is confounded.
If controls show flat or weak signals, the moral routing finding is specific.
