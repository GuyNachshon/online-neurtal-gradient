"""
Predictive Gradient Selection (PGS)

Instead of computing loss on all tokens equally, score each token by how
*surprisingly wrong* the model was — how confidently it predicted the wrong
token — and only backpropagate through the top-K% most surprising tokens.
"""

import torch
import torch.nn.functional as F


def surprise_score(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Per-token surprise score: how confidently wrong was the model?

    surprise = cross_entropy_loss * (1 - P(correct_token))

    High surprise: model assigned high probability to wrong token
    Low surprise:  model was uncertain OR model was correct

    Args:
        logits:  (B, T, V) — raw logits
        targets: (B, T)    — target token ids

    Returns:
        scores: (B, T) — surprise score per token
    """
    B, T, V = logits.shape
    logits_flat = logits.view(B * T, V)
    targets_flat = targets.view(B * T)

    # Per-token cross entropy loss
    token_loss = F.cross_entropy(logits_flat, targets_flat, reduction='none')  # (B*T,)

    # Probability assigned to correct token
    probs = F.softmax(logits_flat, dim=-1)
    correct_prob = probs.gather(1, targets_flat.unsqueeze(1)).squeeze(1)  # (B*T,)

    # Surprise = loss * confidence_in_wrong_answer
    wrong_confidence = 1.0 - correct_prob
    scores = token_loss * wrong_confidence  # (B*T,)

    return scores.view(B, T)


def pgs_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: float = 0.15,
    mode: str = "surprise"
) -> tuple[torch.Tensor, dict]:
    """
    Predictive Gradient Selection loss.

    Computes loss only on the top-k% most informative tokens.
    Zeros out gradients for all other positions.

    Args:
        logits:  (B, T, V)
        targets: (B, T)
        k:       fraction of tokens to train on (0.15 = top 15%)
        mode:    "surprise" (our method) | "loss" (naive baseline) | "random" (control)

    Returns:
        loss:  scalar — masked cross-entropy loss
        stats: dict with mask statistics for logging
    """
    B, T, V = logits.shape

    if mode == "surprise":
        with torch.no_grad():
            scores = surprise_score(logits.detach(), targets)  # (B, T)
    elif mode == "loss":
        with torch.no_grad():
            flat_loss = F.cross_entropy(
                logits.detach().view(B * T, V), targets.view(B * T), reduction='none'
            )
            scores = flat_loss.view(B, T)
    elif mode == "random":
        scores = torch.rand(B, T, device=logits.device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Build mask: top-k% tokens get gradient, rest get zero
    threshold = scores.quantile(1.0 - k)
    mask = (scores >= threshold).float()  # (B, T)

    # Compute full token-level loss
    token_loss = F.cross_entropy(
        logits.view(B * T, V), targets.view(B * T), reduction='none'
    ).view(B, T)  # (B, T)

    # Apply mask — only selected tokens contribute to gradient
    masked_loss = (token_loss * mask).sum() / mask.sum().clamp(min=1)

    stats = {
        "mask_fraction": mask.mean().item(),
        "selected_loss": masked_loss.item(),
        "full_loss": token_loss.mean().item(),
        "score_mean": scores.mean().item(),
        "score_std": scores.std().item(),
    }

    return masked_loss, stats


def run_validation_checks():
    """Run all PGS validation checks. Called from command line."""
    print("=" * 60)
    print("PGS Validation Checks")
    print("=" * 60)

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Test 1: mask selects correct fraction
    print("\nTest 1: Mask fraction correctness")
    logits = torch.randn(4, 512, 1024, device=device)
    targets = torch.randint(0, 1024, (4, 512), device=device)
    loss, stats = pgs_loss(logits, targets, k=0.15)
    assert abs(stats["mask_fraction"] - 0.15) < 0.02, \
        f"Mask fraction wrong: {stats['mask_fraction']:.3f} (expected ~0.15)"
    print(f"  PASS: mask_fraction={stats['mask_fraction']:.3f} (expected ~0.15)")

    # Test 2: loss is finite
    print("\nTest 2: Loss is finite")
    assert torch.isfinite(loss), "PGS loss is not finite"
    print(f"  PASS: loss={loss.item():.4f} (finite)")

    # Test 3: gradient flows only through selected tokens
    print("\nTest 3: Gradient masking")
    logits_g = torch.randn(4, 512, 1024, device=device, requires_grad=True)
    targets_g = torch.randint(0, 1024, (4, 512), device=device)
    loss_g, stats_g = pgs_loss(logits_g, targets_g, k=0.15)
    loss_g.backward()
    assert logits_g.grad is not None, "No gradient computed"
    # Check that some gradients are zero (unselected tokens)
    grad_norms = logits_g.grad.view(4, 512, -1).norm(dim=-1)  # (B, T)
    zero_frac = (grad_norms == 0).float().mean().item()
    print(f"  PASS: {zero_frac:.1%} of token positions have zero gradient "
          f"(expected ~{1 - 0.15:.0%})")
    assert zero_frac > 0.5, f"Too few zero gradients: {zero_frac:.3f}"

    # Test 4: surprise mode selects different tokens than random
    print("\nTest 4: Surprise vs random selection")
    logits_4 = torch.randn(4, 512, 1024, device=device)
    targets_4 = torch.randint(0, 1024, (4, 512), device=device)
    loss_surprise, stats_s = pgs_loss(logits_4, targets_4, k=0.15, mode="surprise")
    loss_random, stats_r = pgs_loss(logits_4, targets_4, k=0.15, mode="random")
    diff = abs(stats_s["selected_loss"] - stats_r["selected_loss"])
    assert diff > 0.01, \
        f"Surprise mode not selecting different tokens than random (diff={diff:.4f})"
    print(f"  PASS: surprise selected_loss={stats_s['selected_loss']:.4f} vs "
          f"random selected_loss={stats_r['selected_loss']:.4f} (diff={diff:.4f})")

    # Test 5: score_std > 0.1
    print("\nTest 5: Score diversity")
    assert stats_s["score_std"] > 0.1, \
        f"score_std too low: {stats_s['score_std']:.4f}"
    print(f"  PASS: score_std={stats_s['score_std']:.4f} (>0.1)")

    # Test 6: different k values
    print("\nTest 6: k value sweep")
    for k in [0.05, 0.15, 0.50, 1.00]:
        _, st = pgs_loss(logits, targets, k=k)
        print(f"  k={k:.2f}: mask_frac={st['mask_fraction']:.3f} "
              f"selected_loss={st['selected_loss']:.4f} full_loss={st['full_loss']:.4f}")
        if k < 1.0:
            assert abs(st["mask_fraction"] - k) < 0.03, \
                f"k={k}: mask_fraction={st['mask_fraction']:.3f} too far from {k}"

    print("\n" + "=" * 60)
    print("ALL PGS VALIDATION CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_validation_checks()
