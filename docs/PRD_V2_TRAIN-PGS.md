# PRD: Predictive Gradient Selection (PGS)
## DENSE-1 Team A — Training Recipe

---

## Core Claim

Standard language model training computes loss equally over all tokens. Most tokens are predictable — common words, simple syntax, deterministic continuations. Their gradients carry almost no new information but dominate the gradient signal through sheer volume.

Predictive Gradient Selection trains only on the tokens where the model was *confidently wrong* — high loss AND high confidence in the wrong answer. These are the tokens that maximally update the model's beliefs. All other tokens are masked from the gradient.

**Hypothesis:** equal compute budget, better BPB, because every gradient step carries more information.

---

## The Surprise Score

```
surprise(token) = cross_entropy_loss(token) × (1 - P(correct_token))

High surprise: model assigned high probability to wrong answer
               → large gradient, high information content
               → TRAIN ON THIS

Low surprise:  model was uncertain (hedged bets) OR was correct
               → small gradient, low information content  
               → SKIP THIS
```

This is the discrete-token analog of *prediction error* in predictive coding theory. The brain transmits only prediction errors. We train only on prediction errors.

---

## Why Not Just High Loss?

Raw loss (cross-entropy) is high for two distinct reasons:

1. **Model was confident and wrong** — maximum learning signal
2. **Model was uncertain** — the distribution was inherently ambiguous

Case 2 contributes high loss but low learning signal. The model already knows it doesn't know. Training harder on ambiguous cases teaches the model to be more confident about things that are genuinely uncertain — which hurts generalization.

Surprise score separates these cases. Only Case 1 gets gradient.

---

## Implementation

See `src/pgs.py` — full implementation with validation checks in `CLAUDE.md`.

Key parameters:
- `k`: fraction of tokens to train on. Default 0.15. Sweep {0.05, 0.10, 0.15, 0.25, 0.50}.
- `mode`: `surprise` (our method), `loss` (naive), `random` (control)

---

## Per-Layer Adaptive Learning Rate

Different layers have different gradient signal-to-noise ratios throughout training:
- Early layers: low SNR early (unstable), high SNR late (converged)
- Late layers: high SNR early (task-specific), lower SNR late

Standard cosine LR schedule ignores this. Per-layer adaptive LR measures each layer's gradient SNR in real time and adjusts its LR multiplicatively.

```
lr_layer = base_lr × (snr_layer / mean_snr_all_layers)
```

Clipped to [0.1×, 10×] base LR to prevent instability.

This is an extension of µP (maximal update parameterization) from fixed initialization scaling to dynamic training scaling.

---

## Expected Gains

| Technique | Mechanism | Expected BPB gain |
|---|---|---|
| PGS (surprise mode) | Higher signal/noise per gradient step | 0.01–0.05 |
| PGS (vs loss mode) | Separates uncertainty from confident error | 0.005–0.02 |
| Per-layer adaptive LR | Right LR for right layer at right time | 0.005–0.015 |

These are estimates. The ablation in Phase 3 determines actual gains.

---

## Risks

| Risk | Probability | Mitigation |
|---|---|---|
| PGS hurts BPB — high-loss tokens are actually informative | 30% | Phase 3 ablation catches this. Fallback to standard training. |
| Surprise scorer collapses (score_std → 0) | 20% | Monitor score_std every 100 steps. If < 0.1, add noise to scores. |
| k=0.15 leaves too little signal | 25% | Phase 4 K sweep finds optimal k. |
| Per-layer LR causes instability | 15% | Clip multiplier to [0.1, 10]. If still unstable, disable. |

---

## Ablation Design

Phase 3 runs four conditions:

```
A: standard training           (no PGS)
B: PGS surprise mode k=0.15   (our method)
C: PGS loss mode k=0.15       (naive baseline)
D: PGS random mode k=0.15     (control)
```

Reading the results:
- B < A: PGS helps
- B < C: surprise scoring better than raw loss
- B < D: surprise scoring better than random (not just sparsity)
- C < D: high-loss tokens better than random (sanity check — should always be true)
