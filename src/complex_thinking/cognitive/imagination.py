"""Counterfactual imagination: hypothesis generation and its evaluation.

The imagination head maps a latent state to a distribution over K candidate
explanations. "Generation" means drawing k hypotheses from that distribution;
they are scored against the analytic consistency mask of each example, so
validity is never assumed from the model's own confidence.
"""

import torch
from torch import nn


class ImaginationHead(nn.Module):
    """Latent features -> logits over K candidate explanations."""

    def __init__(self, in_features: int, n_explanations: int) -> None:
        super().__init__()
        if n_explanations < 2:
            raise ValueError("n_explanations must be >= 2 for hypothesis sets.")
        self.head = nn.Linear(in_features, n_explanations)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

    @staticmethod
    def sample_hypotheses(logits: torch.Tensor, k: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw k hypotheses per example without replacement (Gumbel top-k)."""
        if k > logits.shape[1]:
            raise ValueError("k cannot exceed the number of candidate explanations.")
        gumbel = -torch.log(-torch.log(torch.rand_like(logits) + 1e-12) + 1e-12)
        scores = logits + gumbel
        return torch.topk(scores, k=k, dim=1).indices


def imagination_metrics(
    sampled: torch.Tensor,  # [N, k] sampled hypothesis ids
    true_explanations: torch.Tensor,  # [N]
    consistency: torch.Tensor,  # [N, K]
    logits: torch.Tensor,  # [N, K]
) -> dict:
    k = sampled.shape[1]
    hits = (sampled == true_explanations.unsqueeze(1)).any(dim=1).float()
    valid = torch.gather(consistency, 1, sampled).float().mean(dim=1)
    top1 = logits.argmax(dim=1)
    unique_fraction = (
        (sampled.sort(dim=1).values.diff(dim=1) != 0).float().mean(dim=1)
        if k > 1
        else torch.zeros(sampled.shape[0])
    )
    metrics = {
        "coverage_at_k": hits.mean().item(),
        "top1_accuracy": top1.eq(true_explanations).float().mean().item(),
        "validity": valid.mean().item(),
        "unsupported_rate": 1.0 - valid.mean().item(),
        "diversity": unique_fraction.mean().item(),
        "hypothesis_entropy": hypothesis_entropy(logits).item(),
        "coverage_of_valid": coverage_of_valid(sampled, consistency).item(),
    }
    return metrics


def hypothesis_entropy(logits: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    return -(probabilities * (probabilities + 1e-12).log()).sum(dim=1).mean()


def coverage_of_valid(sampled: torch.Tensor, consistency: torch.Tensor) -> torch.Tensor:
    """Fraction of consistent explanations covered by the generated set."""
    one_hot = torch.zeros_like(consistency)
    one_hot.scatter_(1, sampled, 1.0)
    covered = (one_hot * consistency).sum(dim=1)
    total_valid = consistency.sum(dim=1).clamp(min=1.0)
    return (covered / total_valid).mean()
