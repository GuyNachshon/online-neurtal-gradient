#!/usr/bin/env python3
"""
Online natural gradient evaluation.
Usage:
    python src/evaluate_online.py --lr 0 --update-every 1 --val-fraction 0.1
    python src/evaluate_online.py --lr 1e-4 --update-every 1 --val-fraction 1.0
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

import sentencepiece as spm
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib.util
spec = importlib.util.spec_from_file_location("train_gpt", "src/train.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

GPT = train_mod.GPT
Hyperparameters = train_mod.Hyperparameters
CastedLinear = train_mod.CastedLinear
restore_low_dim_params_to_fp32 = train_mod.restore_low_dim_params_to_fp32
load_validation_tokens = train_mod.load_validation_tokens
build_sentencepiece_luts = train_mod.build_sentencepiece_luts


def evaluate_online(model, fisher, val_tokens, base_bytes_lut, has_leading_space_lut,
                    is_boundary_token_lut, lr, update_every, seq_len, val_fraction=1.0,
                    device=None, fisher_eps=1e-8, normalize_fisher=True):
    """
    Online natural gradient evaluation.
    Processes val data in sequence-length chunks matching static eval.
    lr=0 should reproduce static eval exactly.
    """
    total_seqs = (val_tokens.numel() - 1) // seq_len
    n_seqs = max(1, int(total_seqs * val_fraction))

    # Build param name lookup for Fisher
    param_names = {id(p): n for n, p in model.named_parameters()}

    # Normalize Fisher so mean across all params = 1.0
    if normalize_fisher and fisher and lr > 0:
        all_vals = torch.cat([f.flatten() for f in fisher.values()])
        fisher_mean = all_vals.mean().item()
        if fisher_mean > 0:
            fisher = {n: f / fisher_mean for n, f in fisher.items()}
            print(f"  Fisher normalized: original_mean={fisher_mean:.2e}, now mean=1.0")

    val_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=device, dtype=torch.float64)

    step = 0
    accumulated_grads = None

    if lr > 0:
        model.train()
    else:
        model.eval()

    t0 = time.time()

    for seq_idx in range(n_seqs):
        raw_start = seq_idx * seq_len
        raw_end = raw_start + seq_len + 1
        local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64)
        x = local[:-1].unsqueeze(0)  # (1, seq_len)
        y = local[1:].unsqueeze(0)   # (1, seq_len)

        if lr > 0:
            # Forward with gradients
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                loss = model(x, y)

            # Measure
            batch_tokens = float(y.numel())
            val_loss_sum += loss.detach().to(torch.float64) * batch_tokens
            val_token_count += batch_tokens

            # Byte counting
            prev_ids = x.reshape(-1)
            tgt_ids = y.reshape(-1)
            token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
            token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
            val_byte_count += token_bytes.to(torch.float64).sum()

            # Accumulate gradient
            loss.backward()
            step += 1

            if step % update_every == 0:
                # Apply diagonal natural gradient step
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is None:
                            continue
                        name = param_names.get(id(p))
                        if name is None:
                            continue
                        f = fisher.get(name)
                        if f is None:
                            f = torch.ones_like(p)
                        p -= lr * (p.grad / update_every) / (f + fisher_eps)
                        p.grad = None
                model.zero_grad()
        else:
            # Pure inference — match static eval exactly
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    loss = model(x, y)

                batch_tokens = float(y.numel())
                val_loss_sum += loss.to(torch.float64) * batch_tokens
                val_token_count += batch_tokens

                prev_ids = x.reshape(-1)
                tgt_ids = y.reshape(-1)
                token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
                token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
                val_byte_count += token_bytes.to(torch.float64).sum()

        if (seq_idx + 1) % 500 == 0 or seq_idx == n_seqs - 1:
            running_loss = (val_loss_sum / val_token_count).item()
            running_bpb = running_loss / math.log(2.0) * (val_token_count.item() / val_byte_count.item())
            elapsed = time.time() - t0
            print(f"  [{seq_idx+1}/{n_seqs}] running_bpb={running_bpb:.6f} elapsed={elapsed:.1f}s")

    val_loss = (val_loss_sum / val_token_count).item()
    bpb = val_loss / math.log(2.0) * (val_token_count.item() / val_byte_count.item())
    elapsed = time.time() - t0
    return bpb, elapsed


def log_result(phase, run_id, lr, update_every, val_fraction, val_bpb, static_bpb, artifact_bytes, wall_seconds, notes):
    delta = val_bpb - static_bpb
    row = [phase, run_id, datetime.now().isoformat(), lr, update_every, val_fraction,
           f"{val_bpb:.6f}", f"{delta:.6f}", artifact_bytes, f"{wall_seconds:.1f}", notes]
    with open("experiments/results.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)
    print(f"Logged: {run_id} bpb={val_bpb:.6f} delta={delta:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--update-every", type=int, default=1)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--phase", type=int, default=2)
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--fisher-eps", type=float, default=1e-8)
    parser.add_argument("--no-normalize-fisher", action="store_true")
    args = parser.parse_args()

    hparams = Hyperparameters()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = json.load(open("configs/best.json"))

    # Build model
    model = GPT(
        vocab_size=hparams.vocab_size,
        num_layers=hparams.num_layers,
        model_dim=hparams.model_dim,
        num_heads=hparams.num_heads,
        num_kv_heads=hparams.num_kv_heads,
        mlp_mult=hparams.mlp_mult,
        tie_embeddings=hparams.tie_embeddings,
        tied_embed_init_std=hparams.tied_embed_init_std,
        logit_softcap=hparams.logit_softcap,
        rope_base=hparams.rope_base,
        qk_gain_init=hparams.qk_gain_init,
        bigram_vocab_size=hparams.bigram_vocab_size,
        bigram_dim=hparams.bigram_dim,
    ).to(device).bfloat16()
    for module in model.modules():
        if isinstance(module, CastedLinear):
            module.float()
    restore_low_dim_params_to_fp32(model)

    sd = torch.load(cfg["base_model_path"], map_location=device)
    model.load_state_dict(sd, strict=True)
    print(f"Model loaded from {cfg['base_model_path']}")

    # Load Fisher
    fisher = torch.load(cfg["fisher_path"], map_location=device)
    print(f"Fisher loaded from {cfg['fisher_path']}")

    # Load val data and tokenizer LUTs
    sp = spm.SentencePieceProcessor(model_file=hparams.tokenizer_path)
    val_tokens = load_validation_tokens(hparams.val_files, hparams.train_seq_len)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(
        sp, hparams.vocab_size, device
    )
    print(f"Val tokens: {val_tokens.numel() - 1}, seq_len: {hparams.train_seq_len}")

    bpb, wall_seconds = evaluate_online(
        model, fisher, val_tokens, base_bytes_lut, has_leading_space_lut,
        is_boundary_token_lut, args.lr, args.update_every, hparams.train_seq_len,
        val_fraction=args.val_fraction, device=device,
        fisher_eps=args.fisher_eps, normalize_fisher=not args.no_normalize_fisher,
    )

    print(f"\nval_bpb={bpb:.6f} lr={args.lr} update_every={args.update_every} "
          f"val_fraction={args.val_fraction} wall={wall_seconds:.1f}s")

    if not args.no_log:
        run_id = args.run_id or f"phase{args.phase}_lr{args.lr}_ue{args.update_every}"
        log_result(
            args.phase, run_id, args.lr, args.update_every, args.val_fraction,
            bpb, cfg["static_bpb_1xH100_5min"], cfg.get("artifact_bytes", 0),
            wall_seconds, args.notes or f"lr={args.lr} update_every={args.update_every}"
        )


if __name__ == "__main__":
    main()
