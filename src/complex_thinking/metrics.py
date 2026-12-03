"""Evaluation metrics for classification experiments."""

import torch
import torch.nn.functional as F


def classification_metrics(
    logits: torch.Tensor, targets: torch.Tensor, bins: int = 10
) -> dict[str, float]:
    probabilities = F.softmax(logits, dim=-1)
    confidence, predictions = probabilities.max(dim=-1)
    accuracy = (predictions == targets).float().mean().item()
    nll = F.cross_entropy(logits, targets).item()

    ece = torch.zeros((), dtype=torch.float32)
    edges = torch.linspace(0.0, 1.0, bins + 1)
    correct = predictions.eq(targets).float()
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            bin_accuracy = correct[mask].mean()
            bin_confidence = confidence[mask].mean()
            ece += mask.float().mean() * torch.abs(bin_accuracy - bin_confidence)

    return {"accuracy": accuracy, "nll": nll, "ece": ece.item()}
