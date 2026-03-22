import torch
import torch.nn.functional as F


def compute_diagonal_fisher(model, data_loader, n_batches=100):
    """
    Empirical diagonal Fisher on training data.
    Run after training completes, before saving artifact.
    """
    fisher = {n: torch.zeros_like(p.data)
              for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for i, (x, y) in enumerate(data_loader):
        if i >= n_batches:
            break
        x = x.cuda()
        logits = model.forward_logits(x)
        with torch.no_grad():
            probs = F.softmax(logits.reshape(-1, logits.size(-1)), dim=-1)
            sampled = torch.multinomial(probs, 1).squeeze(-1)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), sampled)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.data.pow(2)
        model.zero_grad()
    for n in fisher:
        fisher[n] /= n_batches
        fisher[n].clamp_(min=1e-8)
    return fisher
