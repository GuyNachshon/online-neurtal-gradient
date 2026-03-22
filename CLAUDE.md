# CLAUDE.md — online-neural-gradient

Your only job: train a strong base model on 8×H100 for 10 minutes, compute Fisher, run 2-pass online NGD evaluation, report the BPB.

## What already exists and works
- src/train.py — do not rewrite
- src/fisher.py — do not rewrite
- src/evaluate_online.py — do not rewrite
- checkpoints/phase1_model.pt — weak model (ignore, we are training fresh)
- checkpoints/phase1_fisher.pt — weak Fisher (ignore, we are training fresh)

## What to run

Step 1 — train strong model:
```bash
RUN_ID=dense1_strong \
MAX_WALLCLOCK_SECONDS=600 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
torchrun --standalone --nproc_per_node=8 src/train.py
```

Step 2 — verify lr=0 reproduces static BPB:
```bash
python src/evaluate_online.py \
    --model checkpoints/dense1_strong_model.pt \
    --fisher checkpoints/dense1_strong_fisher.pt \
    --lr 0 --n-passes 1 --val-fraction 0.05
```
Delta must be < 0.001. If not: stop and report the bug.

Step 3 — run 2-pass online NGD:
```bash
python src/evaluate_online.py \
    --model checkpoints/dense1_strong_model.pt \
    --fisher checkpoints/dense1_strong_fisher.pt \
    --lr 2e-3 --n-passes 2 --val-fraction 1.0
```

## What to report
- Static BPB (after training, before NGD)
- Pass 1 BPB and delta
- Pass 2 BPB and delta
- Training steps completed
- Artifact size in bytes
- Does pass 2 BPB beat 1.1428?

## Done
Write experiments/SUMMARY_STRONG.md with all results.
Output <promise>DONE</promise> when SUMMARY_STRONG.md exists and pass 2 BPB is recorded.
