"""Evaluation metrics for classification experiments."""

import itertools

import torch
import torch.nn.functional as F


def expected_calibration_error(
    probabilities: torch.Tensor, targets: torch.Tensor, bins: int = 10
) -> float:
    confidence, predictions = probabilities.max(dim=-1)
    accuracy = predictions.eq(targets).float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    ece = torch.zeros(())
    for lower, upper in itertools.pairwise(edges):
        mask = (confidence > lower) & (confidence <= upper)
        if lower == 0.0:
            mask = mask | (confidence == 0.0)
        if mask.any():
            ece += mask.float().mean() * torch.abs(
                accuracy[mask].mean() - confidence[mask].mean()
            )
    return ece.item()


def brier_score(probabilities: torch.Tensor, targets: torch.Tensor) -> float:
    num_classes = probabilities.shape[1]
    one_hot = F.one_hot(targets, num_classes=num_classes).to(probabilities.dtype)
    return ((probabilities - one_hot) ** 2).sum(dim=-1).mean().item()


def risk_coverage_curve(
    probabilities: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (coverage, selective_risk) sorted from most to least confident."""
    confidence, predictions = probabilities.max(dim=-1)
    correct = predictions.eq(targets).float()
    order = confidence.argsort(descending=True)
    sorted_correct = correct[order]
    n = correct.numel()
    cumulative_correct = torch.cumsum(sorted_correct, dim=0)
    coverage = torch.arange(1, n + 1, dtype=torch.float32) / n
    risk = 1.0 - cumulative_correct / torch.arange(1, n + 1, dtype=torch.float32)
    return coverage, risk


def area_under_risk_coverage(
    probabilities: torch.Tensor, targets: torch.Tensor
) -> float:
    coverage, risk = risk_coverage_curve(probabilities, targets)
    return torch.trapezoid(risk, coverage).item()


def selective_accuracy_at_coverage(
    probabilities: torch.Tensor, targets: torch.Tensor, coverage: float
) -> float:
    confidence, predictions = probabilities.max(dim=-1)
    order = confidence.argsort(descending=True)
    keep = max(1, round(coverage * probabilities.shape[0]))
    selected = order[:keep]
    return predictions[selected].eq(targets[selected]).float().mean().item()


def predictive_entropy(probabilities: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return -(probabilities * (probabilities + eps).log()).sum(dim=-1)


def classification_metrics(
    logits: torch.Tensor, targets: torch.Tensor, bins: int = 10
) -> dict[str, float]:
    probabilities = F.softmax(logits, dim=-1)
    confidence, predictions = probabilities.max(dim=-1)
    accuracy = (predictions == targets).float().mean().item()
    nll = F.cross_entropy(logits, targets).item()

    return {
        "accuracy": accuracy,
        "nll": nll,
        "ece": expected_calibration_error(probabilities, targets, bins=bins),
        "brier": brier_score(probabilities, targets),
        "aurc": area_under_risk_coverage(probabilities, targets),
        "sel_acc_80": selective_accuracy_at_coverage(probabilities, targets, 0.8),
        "mean_confidence": confidence.mean().item(),
        "mean_entropy": predictive_entropy(probabilities).mean().item(),
    }
