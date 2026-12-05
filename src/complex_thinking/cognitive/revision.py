"""Belief-revision metrics from per-step state predictions.

All quantities are computed from per-step predictions joined to per-step labels
and switch times, so revision behaviour is measured, not assumed.
"""

import torch


def per_step_accuracy(step_predictions: torch.Tensor, step_labels: torch.Tensor) -> torch.Tensor:
    return step_predictions.eq(step_labels).float().mean(dim=1)


def adaptation_latency(
    step_predictions: torch.Tensor, step_labels: torch.Tensor, switch_times: torch.Tensor, max_latency: int | None = None
) -> torch.Tensor:
    """Steps needed after each switch until the prediction matches the label.

    Sequences where the prediction never adapts receive `max_latency`.
    """
    batch, steps = step_predictions.shape
    max_latency = max_latency or steps
    latencies = torch.full((batch,), float(max_latency))
    for i in range(batch):
        switch = int(switch_times[i])
        if switch >= steps:
            latencies[i] = 0.0
            continue
        for t in range(switch, steps):
            if step_predictions[i, t] == step_labels[i, t]:
                latencies[i] = float(t - switch)
                break
    return latencies


def unnecessary_change_rate(
    step_predictions: torch.Tensor, step_labels: torch.Tensor
) -> float:
    """Fraction of prediction flips that occur while the label is constant."""
    prediction_flip = step_predictions[:, 1:] != step_predictions[:, :-1]
    label_constant = step_labels[:, 1:] == step_labels[:, :-1]
    window = prediction_flip & label_constant
    total_flips = prediction_flip.sum().item()
    unnecessary = window.sum().item()
    return unnecessary / total_flips if total_flips else 0.0


def resistance_accuracy(
    step_predictions: torch.Tensor, step_labels: torch.Tensor, reliable_steps: torch.Tensor
) -> float:
    """Accuracy before reliable evidence arrives (label is UNKNOWN there for
    dataset D4, so following the misleading source lowers this number)."""
    batch = step_predictions.shape[0]
    correct = 0
    total = 0
    for i in range(batch):
        cutoff = int(reliable_steps[i])
        if cutoff <= 0:
            continue
        segment = slice(0, cutoff)
        total += cutoff
        correct += step_predictions[i, segment].eq(step_labels[i, segment]).sum().item()
    return correct / total if total else 0.0


def revision_metrics(
    step_predictions: torch.Tensor,
    step_labels: torch.Tensor,
    switch_times: torch.Tensor,
) -> dict:
    batch = step_predictions.shape[0]
    metrics = {
        "revision_accuracy": per_step_accuracy(step_predictions, step_labels).mean().item(),
        "final_accuracy": step_predictions[:, -1].eq(step_labels[:, -1]).float().mean().item(),
        "unnecessary_change_rate": unnecessary_change_rate(step_predictions, step_labels),
        "mean_adaptation_latency": adaptation_latency(step_predictions, step_labels, switch_times).mean().item(),
    }
    pre_switch_correct = 0
    pre_switch_total = 0
    for i in range(batch):
        switch = int(switch_times[i])
        if switch > 0:
            segment = slice(0, switch)
            pre_switch_total += switch
            pre_switch_correct += step_predictions[i, segment].eq(step_labels[i, segment]).sum().item()
    metrics["pre_switch_accuracy"] = pre_switch_correct / pre_switch_total if pre_switch_total else 0.0
    return metrics
