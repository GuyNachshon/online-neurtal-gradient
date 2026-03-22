#!/usr/bin/env python3
"""Compute diagonal Fisher on trained model and save it."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import glob
from pathlib import Path
import numpy as np

# Import model architecture from train.py
# We need to load the module
import importlib.util
spec = importlib.util.spec_from_file_location("train_gpt", "src/train.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

GPT = train_mod.GPT
Hyperparameters = train_mod.Hyperparameters
load_data_shard = train_mod.load_data_shard
CastedLinear = train_mod.CastedLinear
restore_low_dim_params_to_fp32 = train_mod.restore_low_dim_params_to_fp32


def main():
    args = Hyperparameters()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    # Build model
    model = GPT(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult,
        tie_embeddings=args.tie_embeddings,
        tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap,
        rope_base=args.rope_base,
        qk_gain_init=args.qk_gain_init,
        bigram_vocab_size=args.bigram_vocab_size,
        bigram_dim=args.bigram_dim,
    ).to(device).bfloat16()
    for module in model.modules():
        if isinstance(module, CastedLinear):
            module.float()
    restore_low_dim_params_to_fp32(model)

    # Load trained weights
    sd = torch.load("final_model.pt", map_location=device)
    model.load_state_dict(sd, strict=True)
    print(f"Loaded model from final_model.pt")

    # Load training data for Fisher
    train_files = sorted(glob.glob(os.path.join(args.data_path, "fineweb_train_*.bin")))
    tokens = load_data_shard(Path(train_files[0]))
    seq_len = args.train_seq_len

    # Compute diagonal Fisher
    n_batches = 100
    batch_size = 4
    fisher = {n: torch.zeros_like(p.data)
              for n, p in model.named_parameters() if p.requires_grad}

    model.eval()
    print(f"Computing diagonal Fisher over {n_batches} batches...")
    t0 = time.time()

    pos = 0
    for i in range(n_batches):
        # Get batch
        x_list, y_list = [], []
        for _ in range(batch_size):
            if pos + seq_len + 1 > tokens.numel():
                pos = 0
            chunk = tokens[pos:pos + seq_len + 1].to(dtype=torch.int64, device=device)
            x_list.append(chunk[:-1].unsqueeze(0))
            y_list.append(chunk[1:].unsqueeze(0))
            pos += seq_len
        x = torch.cat(x_list, dim=0)
        y = torch.cat(y_list, dim=0)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model.forward_logits(x)

        with torch.no_grad():
            probs = F.softmax(logits.reshape(-1, logits.size(-1)).float(), dim=-1)
            sampled = torch.multinomial(probs, 1).squeeze(-1)

        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), sampled)
        loss.backward()

        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.data.pow(2)
        model.zero_grad()

        if (i + 1) % 20 == 0:
            print(f"  Fisher batch {i+1}/{n_batches}")

    for n in fisher:
        fisher[n] /= n_batches
        fisher[n].clamp_(min=1e-8)

    elapsed = time.time() - t0
    print(f"Fisher computed in {elapsed:.1f}s")

    # Validate Fisher
    for name, f in fisher.items():
        assert torch.isfinite(f).all(), f"Non-finite Fisher in {name}"
        assert (f > 0).all(), f"Non-positive Fisher in {name}"
    print("PASS: Fisher diagonal valid (all positive, all finite)")

    max_val = max(f.max().item() for f in fisher.values())
    min_val = min(f.min().item() for f in fisher.values())
    print(f"Fisher range: [{min_val:.6f}, {max_val:.4f}]")

    # Save
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(fisher, "checkpoints/phase1_fisher.pt")
    print(f"Fisher saved to checkpoints/phase1_fisher.pt")

    # Also copy model to checkpoints
    import shutil
    shutil.copy("final_model.pt", "checkpoints/phase1_model.pt")
    print(f"Model copied to checkpoints/phase1_model.pt")


if __name__ == "__main__":
    main()
