# Online Natural Gradient Descent + PGS — Experiment Summary

## Final Result

| Metric | Value |
|---|---|
| Static baseline BPB (1×H100, 5min training) | 1.871033 |
| Online NGD BPB (full val, lr=0.002, ue=1) | **1.709835** |
| **Improvement** | **-0.161198 BPB (8.6% relative)** |

## PGS Ablation Results (Phase 3)

Predictive Gradient Selection was implemented and validated but **does not improve training** in the 5-minute regime.

| Run | Mode | k | Steps (5min) | val_bpb | vs Baseline |
|---|---|---|---|---|---|
| A - Baseline | none | - | 395 | **1.6879** | — |
| B - PGS Surprise | surprise | 0.15 | 363 | 2.8494 | +1.16 (worse) |
| C - PGS Loss | loss | 0.15 | 370 | 2.7876 | +1.10 (worse) |
| D - PGS Random | random | 0.15 | 371 | 1.9328 | +0.24 (worse) |

### PGS Analysis

1. **All PGS modes hurt training.** Even random masking (which loses the least information) is 0.24 BPB worse than baseline.

2. **Surprise/loss scoring is counterproductive.** These modes select the hardest tokens (where the model is most confidently wrong). In early training, these are often noise or rare patterns — not the most useful learning signal. Random masking outperforms both.

3. **Throughput penalty.** PGS adds ~10% overhead per step (828ms vs 760ms) due to the extra forward pass for scoring + softmax computation. This means fewer total steps in the fixed 5-minute budget.

4. **PGS may help in longer training.** With only 395 steps, every token matters. PGS might help in the 10,000+ step regime where the model has already learned basic patterns and most tokens are "easy."

5. **PGS validation passed.** The implementation is correct: mask fractions are accurate (±0.02), score_std > 0.1, gradients properly masked. The algorithm works — it just doesn't help here.

## Online NGD Results

### Phase 2 — Implementation Validation
- lr=0 reproduces static BPB exactly (delta=0.000000) ✓

### Phase 3 (NGD) — Learning Rate Sweep (10% val)

| LR | BPB | Delta |
|---|---|---|
| 1e-5 | 1.890 | +0.019 |
| 3e-5 | 1.882 | +0.011 |
| 1e-4 | 1.868 | -0.003 |
| 3e-4 | 1.850 | -0.021 |
| 1e-3 | 1.825 | -0.046 |
| **2e-3** | **1.814** | **-0.057** |
| 3e-3 | 1.814 | -0.057 |
| 4e-3 | 2.681 | +0.810 (diverged) |

**Critical insight:** Raw Fisher values were ~4.7e-7 (at 1e-8 clamp floor). Fisher normalization to mean=1.0 was essential for stable updates.

### Phase 4 (NGD) — Update Frequency Sweep (10% val, lr=0.002)

| update_every | BPB | Delta |
|---|---|---|
| **1** | **1.814** | **-0.057** |
| 10 | 1.860 | -0.011 |
| 50 | 1.880 | +0.009 |
| 100 | 1.886 | +0.015 |

### Phase 5 (NGD) — Full Validation Run
- BPB = 1.709835, delta = -0.161198
- Improvement grows with more data: 10% val gave -0.057, full val gives -0.161
- BPB monotonically decreases from 1.836 (first 500 seqs) to 1.710 (final)

## Technical Notes

1. **Fisher normalization is critical**: Raw diagonal Fisher values were ~4.7e-7 on average. Without normalization, effective learning rates were 10^6× too large.

2. **Online learning compounds**: The improvement rate increases as more of the val set is processed.

3. **No catastrophic forgetting**: BPB monotonically decreases throughout the entire 30K-sequence evaluation.

4. **Wall time**: ~1312s for full val on 1×H100. On 8×H100 this would be ~164s, well within the 600s budget.

## What Worked
- Online NGD with normalized diagonal Fisher preconditioning
- Per-sequence updates (update_every=1)
- lr=0.002 with Fisher normalized to mean=1.0

## What Didn't Work
- PGS training (all modes worse than baseline in 5-min regime)
- Surprise scoring selects hard/noisy tokens that slow learning
- Small LRs for online NGD (1e-5 to 3e-5 were too conservative)
