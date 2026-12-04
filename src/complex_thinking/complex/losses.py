"""Loss functions for complex-valued predictions."""

import torch


def complex_mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((prediction - target).abs() ** 2).mean()


def magnitude_loss(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (prediction.abs() - target.abs()).pow(2).mean()


def circular_phase_loss(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """1 - cos(angle difference), averaged over elements with nonzero magnitude."""
    magnitude = target.abs()
    mask = magnitude > eps
    if not mask.any():
        return prediction.sum() * 0.0
    difference = torch.angle(prediction[mask]) - torch.angle(target[mask])
    return (1.0 - torch.cos(difference)).mean()


def phase_aware_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    phase_weight: float = 0.5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Weighted combination of complex MSE and circular phase loss."""
    return complex_mse_loss(prediction, target) + phase_weight * circular_phase_loss(
        prediction, target, eps=eps
    )
