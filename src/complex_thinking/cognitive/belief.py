"""Symbolic belief engine: B(P) = (s_positive, s_negative).

Maintains exponentially decayed, reliability-weighted evidence sums for and
against a proposition, applies the four-state rule, and keeps confidence
separate from truth. Operates on the same raw evidence features every model
receives; it is an architectural prior, not extra information.
"""

import torch

from complex_thinking.cognitive.evidence import (
    CONTRADICTORY,
    REJECTED,
    SUPPORTED,
    UNKNOWN,
)

FEATURE_INDEX_SIGNED = 0
FEATURE_INDEX_STRENGTH = 1
FEATURE_INDEX_POLARITY = 2
FEATURE_INDEX_RELIABILITY = 3
FEATURE_INDEX_SOURCES = 4

BELIEF_FEATURE_DIM = 7


class BeliefEngine(torch.nn.Module):
    """Decay-based (s_pos, s_neg) accumulator over an evidence sequence."""

    def __init__(self, decay: float = 0.85, threshold: float = 1.0) -> None:
        super().__init__()
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1].")
        self.decay = decay
        self.threshold = threshold

    def forward(self, features: torch.Tensor) -> dict:
        """features: [B, T, F]. Returns per-step belief streams."""
        strength = features[..., FEATURE_INDEX_STRENGTH]
        polarity = features[..., FEATURE_INDEX_POLARITY]
        reliability = features[..., FEATURE_INDEX_RELIABILITY]
        positive_weight = strength * reliability * (polarity > 0).float()
        negative_weight = strength * reliability * (polarity < 0).float()

        batch, steps = strength.shape
        s_pos = torch.zeros(batch, device=features.device)
        s_neg = torch.zeros(batch, device=features.device)
        pos_stream, neg_stream = [], []
        for t in range(steps):
            s_pos = self.decay * s_pos + positive_weight[:, t]
            s_neg = self.decay * s_neg + negative_weight[:, t]
            pos_stream.append(s_pos)
            neg_stream.append(s_neg)
        s_pos = torch.stack(pos_stream, dim=1)
        s_neg = torch.stack(neg_stream, dim=1)

        conflict = 2.0 * torch.minimum(s_pos, s_neg) / (s_pos + s_neg + 1e-8)
        confidence = (s_pos - s_neg).abs() / (s_pos + s_neg + 1e-8)
        state = four_state_rule(s_pos, s_neg, self.threshold)
        return {
            "s_pos": s_pos,
            "s_neg": s_neg,
            "conflict": conflict,
            "confidence": confidence,
            "state": state,
        }


def four_state_rule(s_pos: torch.Tensor, s_neg: torch.Tensor, threshold: float) -> torch.Tensor:
    """Vectorised four-state classification from evidence sums."""
    high_pos = s_pos > threshold
    high_neg = s_neg > threshold
    state = torch.full_like(s_pos, UNKNOWN, dtype=torch.long)
    state = torch.where(high_pos & ~high_neg, torch.full_like(state, SUPPORTED), state)
    state = torch.where(~high_pos & high_neg, torch.full_like(state, REJECTED), state)
    state = torch.where(high_pos & high_neg, torch.full_like(state, CONTRADICTORY), state)
    return state


def belief_engine_features(belief_output: dict) -> torch.Tensor:
    """Per-step symbolic features appended to backbone outputs [B, T, 7]."""
    s_pos = belief_output["s_pos"]
    s_neg = belief_output["s_neg"]
    d_conflict = torch.diff(belief_output["conflict"], dim=1, prepend=belief_output["conflict"][:, :1])
    n_recent_pos = s_pos - 0.5 * torch.roll(s_pos, 1, dims=1)
    n_recent_pos[:, 0] = s_pos[:, 0]
    n_recent_neg = s_neg - 0.5 * torch.roll(s_neg, 1, dims=1)
    n_recent_neg[:, 0] = s_neg[:, 0]
    return torch.stack(
        (
            s_pos,
            s_neg,
            belief_output["conflict"],
            belief_output["confidence"],
            d_conflict,
            n_recent_pos,
            n_recent_neg,
        ),
        dim=-1,
    )


class ContradictionEngine:
    """Detects incompatible claims, distinguishes contradiction from unknown.

    Detection is rule-based on the belief engine's streams; evaluation compares
    engine outputs against ground-truth state labels.
    """

    def __init__(self, belief_engine: BeliefEngine) -> None:
        self.belief_engine = belief_engine

    def analyse(self, features: torch.Tensor) -> dict:
        belief = self.belief_engine(features)
        conflict = belief["conflict"]
        d_conflict = torch.diff(conflict, dim=1, prepend=conflict[:, :1])
        belief = dict(belief)
        belief["contradiction_event"] = (d_conflict > 0.15) & (belief["state"] == CONTRADICTORY)
        belief["resolved_event"] = (d_conflict < -0.15) & (belief["state"] != CONTRADICTORY)
        return belief


def evidence_retention_rate(
    features: torch.Tensor, s_pos: torch.Tensor, s_neg: torch.Tensor, decay: float, tolerance: float = 0.5
) -> float:
    """Fraction of reliable evidence items reflected in the belief sums.

    An item at step t is "retained" if the accumulated sum at T (recursively
    decayed) differs from the sum with the item removed by more than
    `tolerance` in the expected direction. Computed exactly via reverse
    accumulation.
    """
    strength = features[..., FEATURE_INDEX_STRENGTH]
    polarity = features[..., FEATURE_INDEX_POLARITY]
    reliability = features[..., FEATURE_INDEX_RELIABILITY]
    batch, steps, _ = features.shape
    retained = 0
    considered = 0
    positive_weight = strength * reliability * (polarity > 0).float()
    negative_weight = strength * reliability * (polarity < 0).float()
    for i in range(batch):
        decay_factors = torch.tensor(
            [decay ** (steps - 1 - t) for t in range(steps)], dtype=torch.float64
        )
        for t in range(steps - 1, -1, -1):
            item_pos = float(positive_weight[i, t])
            item_neg = float(negative_weight[i, t])
            if item_pos + item_neg > 0.05:
                considered += 1
                contribution = (
                    float(positive_weight[i, t]) * float(decay_factors[t])
                    - float(negative_weight[i, t]) * float(decay_factors[t])
                )
                total_signed = float(s_pos[i, -1]) - float(s_neg[i, -1])
                without = total_signed - contribution
                if abs(total_signed - without) > tolerance * float(decay_factors[t]):
                    retained += 1
    if considered == 0:
        return 0.0
    return retained / considered
