#!/usr/bin/env python3
"""Debug: check if train mode vs eval mode gives same loss."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import json
import importlib.util

spec = importlib.util.spec_from_file_location("train_gpt", "src/train.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

GPT = train_mod.GPT
Hyperparameters = train_mod.Hyperparameters
CastedLinear = train_mod.CastedLinear
restore_low_dim_params_to_fp32 = train_mod.restore_low_dim_params_to_fp32
load_validation_tokens = train_mod.load_validation_tokens

hparams = Hyperparameters()
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32 = True

cfg = json.load(open("configs/best.json"))
model = GPT(
    vocab_size=hparams.vocab_size, num_layers=hparams.num_layers,
    model_dim=hparams.model_dim, num_heads=hparams.num_heads,
    num_kv_heads=hparams.num_kv_heads, mlp_mult=hparams.mlp_mult,
    tie_embeddings=hparams.tie_embeddings, tied_embed_init_std=hparams.tied_embed_init_std,
    logit_softcap=hparams.logit_softcap, rope_base=hparams.rope_base,
    qk_gain_init=hparams.qk_gain_init, bigram_vocab_size=hparams.bigram_vocab_size,
    bigram_dim=hparams.bigram_dim,
).to(device).bfloat16()
for module in model.modules():
    if isinstance(module, CastedLinear):
        module.float()
restore_low_dim_params_to_fp32(model)
sd = torch.load(cfg["base_model_path"], map_location=device)
model.load_state_dict(sd, strict=True)

val_tokens = load_validation_tokens(hparams.val_files, hparams.train_seq_len)
seq_len = hparams.train_seq_len

# Test on first sequence
local = val_tokens[:seq_len + 1].to(device=device, dtype=torch.int64)
x = local[:-1].unsqueeze(0)
y = local[1:].unsqueeze(0)

# Eval mode, inference_mode
model.eval()
with torch.inference_mode():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_eval = model(x, y)
print(f"eval mode + inference_mode: loss={loss_eval.item():.6f}")

# Eval mode, no inference_mode
model.eval()
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss_eval2 = model(x, y)
print(f"eval mode, no inference_mode: loss={loss_eval2.item():.6f}")

# Train mode
model.train()
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss_train = model(x, y)
print(f"train mode: loss={loss_train.item():.6f}")

# Train mode with backward
model.zero_grad()
model.train()
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss_train2 = model(x, y)
loss_train2.backward()
print(f"train mode + backward: loss={loss_train2.item():.6f}")

# Check grads exist
n_grads = sum(1 for p in model.parameters() if p.grad is not None)
print(f"Parameters with gradients: {n_grads}")
