# PRD: Online Natural Gradient Descent Evaluation
## DENSE-1 Team A — Evaluation Recipe

---

## Core Claim

Every submission in this competition uses evaluation compute purely for inference. We use it for inference *and* online learning.

After predicting each sequence, we apply a diagonal Fisher-preconditioned weight update using the observed prediction error. The model continuously specializes to the FineWeb validation distribution in real time. By sequence 30,000, the model is meaningfully better than it was at sequence 1.

**Prior experiment result:** 0.161 BPB improvement on 1×H100/5min model. Improvement accelerates — meaning the model gets better at learning as it accumulates more validation context.

---

## Why It Is Legal

From the competition rules:

> *"test-time training"* — explicitly listed as creative direction they want to see

> *"you aren't allowed to access any training data during evaluation"* — we only use val tokens

> *"we allow evaluation at any sequence length"* — no restrictions on eval method

> *"We won't accept submissions that take more than 10 minutes on 8×H100 to evaluate"* — our update adds ~0.25% overhead

Every update uses only already-evaluated tokens. The artifact is self-contained. No external downloads.

---

## Why Natural Gradient

Standard SGD applies equal step sizes in all directions. Natural gradient preconditions by the Fisher information — large steps in low-curvature directions, small steps in high-curvature directions.

In practice with normalized Fisher, this behaves similarly to online Adam without momentum. The key property: the Fisher preconditioning protects parameters that were high-curvature during training (general language capabilities) while allowing adaptation in low-curvature directions (distribution-specific patterns).

**Critical implementation note:** raw diagonal Fisher values will be near the clamp floor (~1e-8). Always normalize Fisher to mean=1.0 before saving and using. Without normalization, effective learning rates are ~10^6× intended and training immediately diverges.

---

## Feasibility

```
Val set:              ~25M tokens (50K docs × ~500 avg)
Eval budget:          600 seconds on 8×H100

Forward pass/seq:     ~20ms (dominates)
NGD update/seq:       ~0.05ms (O(d) per layer, essentially free)
Overhead vs static:   ~0.25%

Conclusion: update cost is negligible. Forward pass is the bottleneck.
```

---

## Implementation

See `src/evaluate_online.py` — full implementation in `CLAUDE.md`.

Key parameters:
- `lr`: online learning rate. Prior experiments show lr=2e-3 optimal with normalized Fisher.
- `update_every`: update frequency in sequences. Prior experiments show per-sequence (1) is best.
- `eps`: Fisher damping. 1e-8.

---

## BPB Measurement

**Critical:** measure BPB *before* the update on each sequence. The model has not seen this sequence yet — it is a fair evaluation. The update uses the sequence *after* it has been evaluated.

```
For each sequence S:
  1. PREDICT: compute P(tokens | context) using current weights
  2. MEASURE: accumulate -log P into BPB numerator
  3. UPDATE: compute gradient of prediction loss, apply NGD step
  4. Move to next sequence
```

The BPB measurement is always on the model *before* it has adapted to that sequence. This is the correct and fair measurement.

---

## Expected Results

| Model quality | Expected online NGD gain |
|---|---|
| Weak (1.87 BPB, 5min/1×H100) | −0.161 BPB (proven) |
| Strong (1.14 BPB, 10min/8×H100) | Unknown — likely 0.02–0.10 BPB |

The gain with the strong model is the key unknown. Two scenarios:

**Scenario A (optimistic):** strong model has more to learn from val distribution, gain is proportional. ~0.05–0.10 BPB improvement. Leaderboard record.

**Scenario B (pessimistic):** strong model is already well-calibrated to FineWeb, less room to adapt. ~0.01–0.03 BPB improvement. Still a leaderboard record if > 0.005.

The 8×H100 full run determines which scenario we're in.

---

## Combination with PGS

The full DENSE-1 submission is:
1. Train with PGS (better base model)
2. Evaluate with online NGD (better evaluation)

These are orthogonal. PGS affects training quality. Online NGD affects evaluation quality. They should compound additively.

Combined expected improvement over standard training + static eval: 0.02–0.20 BPB depending on how well each component performs at full scale.
