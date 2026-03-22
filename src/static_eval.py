#!/usr/bin/env python3
"""Run static evaluation to get baseline BPB."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import sentencepiece as spm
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
eval_val = train_mod.eval_val


def main():
    args = Hyperparameters()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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

    sd = torch.load("checkpoints/phase1_model.pt", map_location=device)
    model.load_state_dict(sd, strict=True)
    print("Model loaded")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    val_tokens = load_validation_tokens(args.val_files, args.train_seq_len)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(
        sp, args.vocab_size, device
    )
    print(f"Val tokens: {val_tokens.numel() - 1}")

    t0 = time.time()
    val_loss, val_bpb = eval_val(
        args, model, 0, 1, device, 8,
        val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
    )
    elapsed = time.time() - t0
    print(f"static_eval val_loss={val_loss:.6f} val_bpb={val_bpb:.6f} time={elapsed:.1f}s")


if __name__ == "__main__":
    main()
