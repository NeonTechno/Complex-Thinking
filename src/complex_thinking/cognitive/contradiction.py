"""Contradiction evaluation metrics and analysis helpers for Experiment G."""

import torch

from complex_thinking.cognitive.evidence import CONTRADICTORY, UNKNOWN


def prf(predictions: torch.Tensor, labels: torch.Tensor, positive_class: int) -> dict:
    predicted = predictions == positive_class
    actual = labels == positive_class
    true_positive = (predicted & actual).sum().item()
    false_positive = (predicted & ~actual).sum().item()
    false_negative = (~predicted & actual).sum().item()
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def contradiction_detection_metrics(
    predicted_states: torch.Tensor, true_states: torch.Tensor
) -> dict:
    """Precision/recall/F1 for the contradictory class, and
    unknown-versus-contradictory two-class accuracy."""
    metrics = prf(predicted_states, true_states, CONTRADICTORY)
    mask = (true_states == CONTRADICTORY) | (true_states == UNKNOWN)
    if mask.any():
        metrics["unknown_vs_contradictory_accuracy"] = (
            (predicted_states[mask] == true_states[mask]).float().mean().item()
        )
    else:
        metrics["unknown_vs_contradictory_accuracy"] = 0.0
    return metrics


def conflict_resolution_accuracy(
    step_states: torch.Tensor, step_labels: torch.Tensor, switch_times: torch.Tensor
) -> float:
    """Fraction of sequences whose predicted state matches the label at the
    final step when the label changed after the switch time."""
    batch = step_states.shape[0]
    correct = 0
    count = 0
    for i in range(batch):
        switch = int(switch_times[i])
        if switch < step_labels.shape[1] and step_labels[i, switch] != step_labels[i, max(switch - 1, 0)]:
            count += 1
            if step_states[i, -1] == step_labels[i, -1]:
                correct += 1
    return correct / count if count else 0.0
