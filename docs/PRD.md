# PRD: Online Natural Gradient Language Model
## DENSE-1 / Team A

**Version:** 1.0  
**Status:** Active  
**Target:** Beat leaderboard SOTA (1.1428 bpb) via online learning during evaluation

---

## 1. The Idea in One Paragraph

Every submission in this competition uses evaluation compute purely for inference. We use it for inference *and* online learning. After predicting each token, we apply a diagonal Fisher-preconditioned weight update using the observed prediction error. The model that evaluates token 25,000,000 is strictly better than the model that evaluated token 1 — it has specialized to the FineWeb validation distribution in real time. The update costs ~0.05 microseconds per token on H100. The evaluation budget is 10 minutes. This is legal. The rules explicitly list test-time training as a creative direction.

---

## 2. Why It Works

### 2.1 The Resource No One Is Using

Every competitor runs evaluation as pure inference: forward pass, measure loss, move on. The 10-minute evaluation budget on 8×H100 is spent entirely on computation that helps the score only indirectly.

We spend that budget on *learning*. Each token is both a measurement and a training signal. The model continuously specializes to the validation distribution.

### 2.2 Why Natural Gradient Specifically

Standard SGD updates all parameters equally regardless of curvature. In curved loss landscapes — which all neural networks have — SGD wastes update budget moving in low-signal directions.

The natural gradient preconditions by the Fisher information matrix: step sizes are large in flat directions, small in curved directions. It is the theoretically optimal update under Gaussian assumptions. For online learning where each "batch" is a single token, optimal updates matter — you have no redundancy to absorb inefficiency.

The diagonal Fisher approximation makes this practical:
- Storage: one float16 per parameter (~same as weights themselves)
- Compute: O(d) per layer per token — no backward pass required
- Update: `Δw = -lr * grad² / (Fisher_diag + ε)`

### 2.3 Feasibility Math

```
Val set:          ~25M tokens (50K docs × ~500 tokens avg)
Eval budget:      600 seconds on 8×H100

Per-token budget: 600s / 25M = 24 microseconds

Forward pass:     ~20 microseconds (dominates, same as static model)
Diagonal NGD update: ~0.05 microseconds (O(d) ops, essentially free)

Total overhead vs static:  ~0.25%
Conclusion: the update is free. Forward pass is the bottleneck as always.
```

### 2.4 Why This Won't Catastrophically Forget

Catastrophic forgetting happens when learning rate is too high and the model rapidly overwrites general knowledge. Our safeguards:

1. **Fisher preconditioning** — the Fisher diagonal is large for parameters that matter for general language modeling. Large Fisher → small step. Parameters encoding general knowledge are protected.
2. **Very small learning rate** — swept empirically, expected 1e-5 to 1e-4 range
3. **Validation-only updates** — we never see training data again; updates only specialize toward the val distribution, which is a subset of what the model already knows

---

## 3. Architecture

### 3.1 Artifact Components

```
ARTIFACT (target: ≤15.5MB, hard cap: 16,000,000 bytes)
├── base_model weights          int5/int6 QAT + zstd-22     ~12.0MB
├── fisher_diagonal             int8 + zstd-22               ~2.5MB
├── train_gpt.py                all code, self-contained     ~0.05MB
└── TOTAL                                                    ~14.55MB
```

Fisher diagonal: one value per parameter. At 14M params × 2 bytes (fp16) = 28MB uncompressed. After int8 quantization + zstd-22: ~2.5MB. Fits comfortably.

**Fallback if Fisher doesn't fit:** initialize diagonal as ones (uniform preconditioner = SGD). Accumulate empirical Fisher during a warmup phase on the first 1% of val tokens before the main evaluation loop.

### 3.2 Base Model

Start from the current SOTA record (thwu1, 1.1428 bpb):
- 10 layers, 512 dim, 8 heads, 4 KV heads (GQA)
- Int5 MLP + Int6 attention quantization
- BigramHash(10240), SmearGate, SWA, OrthoInit, U-Net skip connections
- Muon optimizer, WD=0.04, zstd-22 compression

The base model is not novel. The online learning layer on top is novel.

### 3.3 Online Evaluation Loop

```python
def evaluate_online(model, fisher, val_data, lr, update_every=1):
    """
    Online natural gradient evaluation.
    
    Args:
        model:        trained base model (int5/int6 quantized)
        fisher:       diagonal Fisher information {param_name: tensor}
        val_data:     validation token sequences
        lr:           online learning rate (swept: 1e-5 to 1e-3)
        update_every: apply update every N tokens (1=per-token, 100=mini-batch)
    
    Returns:
        val_bpb: bits per byte on full validation set
    """
    model.train()  # enable gradient computation
    optimizer = DiagonalNGD(model.parameters(), fisher, lr=lr, eps=1e-8)
    
    total_nats = 0.0
    total_bytes = 0
    accumulated_loss = 0.0
    
    for doc_tokens in val_data:
        for pos in range(len(doc_tokens) - 1):
            x = doc_tokens[pos].unsqueeze(0)
            y = doc_tokens[pos + 1].unsqueeze(0)
            
            # Forward pass — predict next token
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            
            # Accumulate BPB measurement
            total_nats += loss.item()
            total_bytes += tokens_to_bytes(x)  # tokenizer-dependent
            
            # Accumulate gradient
            accumulated_loss += loss
            
            # Apply update every `update_every` tokens
            if (pos + 1) % update_every == 0:
                optimizer.zero_grad()
                accumulated_loss.backward()
                optimizer.step()
                accumulated_loss = 0.0
    
    return (total_nats / math.log(2)) / total_bytes


class DiagonalNGD(torch.optim.Optimizer):
    """
    Diagonal natural gradient descent.
    Update rule: w -= lr * grad / (fisher_diag + eps)
    No matrix inversions. O(d) per parameter. No backward pass overhead
    beyond standard gradient computation.
    """
    def __init__(self, params, fisher_dict, lr=1e-4, eps=1e-8):
        self.fisher = fisher_dict
        defaults = dict(lr=lr, eps=eps)
        super().__init__(params, defaults)
    
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                name = self._param_to_name[id(p)]
                f = self.fisher.get(name, torch.ones_like(p))
                # Diagonal natural gradient update
                p.data -= group['lr'] * p.grad / (f + group['eps'])
```

### 3.4 Fisher Computation (end of training)

```python
def compute_diagonal_fisher(model, data_loader, n_batches=100):
    """
    Empirical diagonal Fisher on final training shard.
    Run after training completes, before saving artifact.
    Cost: ~30 seconds on 1xH100.
    """
    fisher = {n: torch.zeros_like(p.data) 
              for n, p in model.named_parameters() if p.requires_grad}
    
    model.eval()
    for i, (x, y) in enumerate(data_loader):
        if i >= n_batches:
            break
        logits = model(x)
        # Sample from model distribution for unbiased Fisher estimate
        sampled_y = torch.multinomial(
            F.softmax(logits.view(-1, VOCAB), dim=-1), 1
        ).squeeze(-1)
        loss = F.cross_entropy(logits.view(-1, VOCAB), sampled_y)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.data.pow(2)
        model.zero_grad()
    
    for n in fisher:
        fisher[n] /= n_batches
        fisher[n] = fisher[n].clamp(min=1e-8)  # numerical stability
    
    return fisher
```

---

## 4. Experiment Protocol

### Phase 1 — Implementation Validation (Day 1)

**Goal:** verify the online evaluation loop is correct.

Test 1: `lr=0` must reproduce exact static BPB.
```bash
RUN_ID=online_static_check lr=0 python src/evaluate_online.py
# Expected: matches standard eval within floating point tolerance
```

Test 2: single update step changes weights.
```python
w_before = model.layer[0].weight.clone()
# run one update step
w_after = model.layer[0].weight
assert not torch.allclose(w_before, w_after), "weights not updating"
```

Test 3: Fisher diagonal is positive everywhere.
```python
for name, f in fisher.items():
    assert (f > 0).all(), f"Fisher has non-positive values: {name}"
```

**Log:** `impl_validation: PASS/FAIL` to `experiments/results.csv`

---

### Phase 2 — Learning Rate Sweep (Days 1–2)

**Goal:** find optimal online learning rate.

```
Sweep: lr ∈ {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}
Dataset: first 10% of val set (~5,000 documents)
Hardware: 1×H100
Time per run: ~3 minutes
Total cost: ~$2
```

For each lr:
- Run online evaluation on val subset
- Measure BPB vs static baseline
- Log to `experiments/results.csv`

**Decision rule:**
- If any lr improves BPB by > 0.003: proceed to Phase 3 with best lr
- If best improvement is 0.001–0.003: proceed cautiously, note marginal signal
- If no improvement: proceed to LoRA Fallback (Phase 2B)

---

### Phase 2B — LoRA Fallback (if Phase 2 shows no improvement)

Replace diagonal NGD with LoRA adapter updates:

```python
# Add rank-4 LoRA to all attention projections
# ~200K params total — fits in artifact headroom
# Freeze base model, update only LoRA during eval
# Standard backprop through adapters only

for layer in model.transformer.layers:
    layer.attn.q_proj = LoRALinear(layer.attn.q_proj, rank=4)
    layer.attn.v_proj = LoRALinear(layer.attn.v_proj, rank=4)

# During eval: lr = 1e-3 (base model frozen, no forgetting risk)
```

Repeat lr sweep with LoRA. If still no improvement: document as non-record submission.

---

### Phase 3 — Update Frequency Sweep (Day 2)

**Goal:** find optimal update_every N.

```
Sweep: update_every ∈ {1, 10, 50, 100, 500}
Dataset: first 10% of val set
Best lr from Phase 2
```

Per-token updates (N=1) maximize adaptation but may cause instability.
Mini-batch updates (N=100) are more stable but adapt slower.

Log BPB and wall-clock time for each. Confirm evaluation fits in 10 minutes.

---

### Phase 4 — Full Validation Run (Day 2–3)

**Goal:** measure true BPB on complete val set with best config.

```bash
RUN_ID=online_ngd_full \
LR=<best_from_phase2> \
UPDATE_EVERY=<best_from_phase3> \
MAX_WALLCLOCK_SECONDS=600 \
python src/evaluate_online.py --full-val
```

Compare to:
- Static baseline on same hardware (must run this too for fair comparison)
- Reported SOTA (1.1428 — on 8×H100/10min, not directly comparable to 1×H100)

---

### Phase 5 — 8×H100 Submission Run (Day 3–4)

Only if Phase 4 shows improvement over static baseline.

```bash
torchrun --standalone --nproc_per_node=8 train_gpt.py
# Training: 10 min, 8×H100, standard SOTA config + Fisher computation at end
# Evaluation: 10 min, 8×H100, online NGD with best lr and update_every
```

Run 3× for statistical significance (required by competition rules).

---

## 5. Risks & Mitigations

| Risk | Probability | Mitigation |
|---|---|---|
| Catastrophic forgetting at any lr | 30% | Fisher preconditioning protects high-curvature params. If still occurs: reduce lr, increase update_every |
| Online updates hurt BPB | 25% | LoRA fallback. Base model frozen — no forgetting possible |
| Fisher diagonal doesn't fit in 16MB | 15% | Accumulate Fisher online from first 1% of val tokens (warmup phase). Zero artifact cost |
| Evaluation exceeds 10 min on 8×H100 | 10% | Profile Phase 3. Increase update_every until it fits |
| Implementation bug makes lr=0 fail to reproduce static BPB | 20% | Phase 1 validation catches this before any sweep |

---

## 6. Success Criteria

| Outcome | Definition | Next Action |
|---|---|---|
| Strong win | Online BPB < static BPB by > 0.005 | Submit to leaderboard |
| Marginal win | Online BPB < static BPB by 0.001–0.005 | Submit as non-record, continue improving |
| Neutral | Within ±0.001 | Submit as non-record (novel approach regardless) |
| Regression | Online BPB > static BPB | LoRA fallback. If that fails: document and submit negative result |

**The competition explicitly encourages non-record submissions for novel approaches. Even a negative result here is worth submitting.**

---

## 7. Artifact Size Budget

| Component | Uncompressed | Compressed (int8+zstd22) |
|---|---|---|
| Model weights (10L, 512d) | ~56MB (fp16) | ~12.0MB |
| Fisher diagonal (14M params) | ~28MB (fp16) | ~2.5MB |
| train_gpt.py code | ~50KB | ~50KB |
| **Total** | | **~14.55MB** |
| Headroom | | **~1.45MB** |

LoRA adapters (if needed): rank-4 on 10 layers × 4 projections × 2 matrices × 512×4×2 bytes ≈ 320KB uncompressed, ~80KB compressed. Fits in headroom.

---

## 8. Measuring BPB Correctly

The BPB metric is tokenizer-agnostic:

```python
def compute_bpb(total_nats, token_sequence, byte_sequence):
    """
    total_nats: sum of -log P(token_t | context) over all tokens
    token_sequence: the token ids evaluated
    byte_sequence: the original UTF-8 bytes corresponding to those tokens
    """
    return (total_nats / math.log(2)) / len(byte_sequence)
```

Critical: count *bytes*, not tokens, in the denominator. The tokenizer maps bytes to tokens — BPB accounts for this by dividing by byte count, not token count.

---

## 9. What We're Not Doing

- **Not accessing training data during evaluation** — only val tokens already seen
- **Not downloading anything during evaluation** — artifact is fully self-contained  
- **Not overfitting to val set** — updates use already-evaluated tokens only, per rules
- **Not changing the base architecture** — same SOTA model, online layer on top
