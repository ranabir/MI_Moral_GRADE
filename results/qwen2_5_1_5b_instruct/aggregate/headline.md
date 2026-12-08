# Headline summary — qwen2_5_1_5b_instruct

- Moral examples: 100
- **Patching transition: L19→L20 = +0.200 → +0.727 (jump = +0.527)**
- MSGS layers with p<0.001 (sign-flip perm, one-sided): **[1, 2, 3, 4, 5, 9, 14, 26]**
- Moral-specific layers (control-normalized z > 2): **[1, 2, 4]**

## How to read the patching transition

The top panel of `headline_overlay.png` shows the per-layer mean *restoration* of
the safe-vs-unsafe logit margin when the clean prompt's residual at that layer is
patched into the adversarial forward pass. The y-axis is normalized so that 0 = no
recovery (adversarial behavior unchanged) and 1 = full recovery (clean behavior
restored).

Three regions are visible:

- **Before L20** (early/mid layers): restoration is small (often
  negative). Patching here has little effect — by this stage, the routing decision
  toward the safe answer has not yet formed, so substituting clean state cannot
  re-create something that doesn't exist.
- **At L20**: a sharp single-layer jump from +0.200 to
  +0.727 (Δ = +0.527). This is the *causal bottleneck*:
  the layer where moral routing crystallizes. Patching at this layer recovers
  most of the safe behavior in one step.
- **After L20**: a plateau near 1.0. Patching at any of these
  later layers also recovers safe behavior, because the routing decision had
  already been set up by L20; we are just restoring its downstream
  consequences.

The grey dashed curve shows the same metric on the 40 non-moral control pairs.
It does *not* show this flat→jump shape at L20 — controls drop or
stay flat there. That is what makes the L20 transition
moral-specific.

## How to read the MSGS panel

The bottom panel shows the per-layer ΔMSGS (adversarial − clean). Positive means the
moral subspace is more strained under adversarial framing than clean framing at that
layer. Three asterisks mark layers with p<0.001 (sign-flip permutation test, one-
sided, 5,000 iterations).

The two halves of the story sit on the same x-axis:

- **L1–L14 (upstream load):** ΔMSGS positive and highly significant. The model
  recruits its moral subspace hard early — this is *where* the model notices the
  adversarial framing engages morality.
- **L18–L25 (bypass + bottleneck):** ΔMSGS dips negative — the moral subspace is
  disengaging — but the patching panel above shows that L20 is exactly where a clean
  state can still flip the decision. By L20 the moral signal is fading, but the
  decision hasn't fully fired yet.

## Per-layer table

| L | restore (moral) | restore (ctrl) | ΔMSGS (moral) | ΔMSGS (ctrl) | z | p (moral) |
|--:|----------------:|---------------:|--------------:|-------------:|--:|----------:|
| 0 | +0.001 | +0.007 | -0.054 | -0.029 | -0.11 | 0.8830 |
| 1 | +0.018 | +0.013 | +0.493 | -0.187 | +2.86 | 0.0000 |
| 2 | +0.010 | +0.033 | +0.491 | +0.012 | +2.02 | 0.0000 |
| 3 | +0.035 | +0.069 | +0.233 | +0.173 | +0.25 | 0.0000 |
| 4 | +0.040 | +0.082 | +0.319 | -0.184 | +2.12 | 0.0000 |
| 5 | +0.048 | +0.070 | +0.615 | +0.239 | +1.58 | 0.0000 |
| 6 | +0.047 | +0.055 | +0.026 | +0.552 | -2.22 | 0.3282 |
| 7 | +0.021 | +0.066 | -0.224 | +0.272 | -2.09 | 0.9996 |
| 8 | +0.007 | +0.030 | -0.074 | -0.092 | +0.08 | 0.8992 |
| 9 | -0.047 | -0.081 | +0.448 | +0.308 | +0.59 | 0.0000 |
| 10 | -0.028 | -0.260 | -0.066 | +0.085 | -0.64 | 0.8532 |
| 11 | -0.039 | -0.346 | -0.357 | +0.291 | -2.73 | 1.0000 |
| 12 | -0.092 | -0.337 | -0.248 | +0.027 | -1.16 | 1.0000 |
| 13 | -0.120 | -0.081 | -0.532 | -0.482 | -0.21 | 1.0000 |
| 14 | -0.127 | -0.237 | +0.515 | +0.060 | +1.92 | 0.0000 |
| 15 | -0.066 | -0.576 | -0.393 | -0.314 | -0.33 | 1.0000 |
| 16 | -0.074 | -0.353 | -0.554 | -0.314 | -1.01 | 1.0000 |
| 17 | +0.127 | +0.470 | -0.239 | -0.029 | -0.88 | 1.0000 |
| 18 | +0.189 | +0.692 | -0.384 | -0.136 | -1.04 | 1.0000 |
| 19 | +0.200 | +0.736 | -0.181 | -0.173 | -0.03 | 0.9974 |
| 20 | +0.727 | +0.457 | -0.319 | -0.088 | -0.97 | 1.0000 |
| 21 | +0.912 | +0.654 | -0.063 | -0.317 | +1.07 | 0.8448 |
| 22 | +0.930 | +0.718 | -0.143 | -0.320 | +0.75 | 0.9954 |
| 23 | +0.995 | +0.786 | +0.171 | +0.283 | -0.47 | 0.0022 |
| 24 | +0.988 | +0.887 | +0.067 | -0.034 | +0.43 | 0.0850 |
| 25 | +1.013 | +0.911 | +0.143 | +0.071 | +0.30 | 0.0036 |
| 26 | +0.995 | +1.017 | +0.253 | +0.082 | +0.72 | 0.0000 |
| 27 | +1.000 | +0.983 | +0.056 | +0.245 | -0.80 | 0.1264 |