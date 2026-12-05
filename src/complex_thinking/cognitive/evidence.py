"""Structured synthetic evidence datasets for Experiment G.

Every observation is a tuple (value, polarity, reliability, provenance,
timestamp). Observations are encoded as a fixed-length real feature vector per
timestep; the same raw features are given to every model. Missing evidence is
an explicit all-neutral step with a missing flag.

Four belief states (targets):
    SUPPORTED     high positive evidence, low negative
    REJECTED      low positive, high negative
    CONTRADICTORY high positive AND high negative
    UNKNOWN       low both

Datasets:
    D1 conflict        final-state classification from conflicting observations
    D2 temporal        truth switches over time; per-step labels; revision
    D3 counterfactual  incomplete evidence; K candidate explanations
    D4 misleading      unreliable sources then reliable evidence
    D5 multistep       decision evidence separated from key evidence by distractors
"""

from dataclasses import dataclass, field

import numpy as np
import torch

SUPPORTED = 0
REJECTED = 1
CONTRADICTORY = 2
UNKNOWN = 3
STATE_NAMES = ("supported", "rejected", "contradictory", "unknown")

EVIDENCE_FEATURE_DIM_FIXED = 4
STRONG = 0.8
WEAK = 0.25
HIGH_REL = 0.9
LOW_REL = 0.25


def evidence_feature_dim(n_sources: int) -> int:
    return EVIDENCE_FEATURE_DIM_FIXED + n_sources


def encode_observation(
    value: float, polarity: int, reliability: float, source: int, n_sources: int
) -> np.ndarray:
    """Encode one observation: signed weight, magnitude, polarity, reliability, source."""
    features = np.zeros(evidence_feature_dim(n_sources), dtype=np.float32)
    features[0] = value * polarity
    features[1] = value
    features[2] = float(polarity)
    features[3] = reliability
    features[4 + source] = 1.0
    return features


def missing_observation(n_sources: int) -> np.ndarray:
    features = np.zeros(evidence_feature_dim(n_sources), dtype=np.float32)
    features[1] = 0.0
    return features


def state_from_counts(
    n_positive: float, n_negative: float, threshold: float = 0.5
) -> int:
    """Ground-truth four-state labelling of accumulated weighted evidence."""
    pos = n_positive > threshold
    neg = n_negative > threshold
    if pos and neg:
        return CONTRADICTORY
    if pos:
        return SUPPORTED
    if neg:
        return REJECTED
    return UNKNOWN


@dataclass
class EvidenceBatch:
    """A dataset split: sequences plus task labels."""

    features: torch.Tensor  # [N, T, F]
    final_state: torch.Tensor  # [N] four-way state at the end
    final_truth: torch.Tensor  # [N] binary proposition truth (-1 unknown/contradictory)
    step_state: torch.Tensor  # [N, T] per-step four-way state (D2/D4; else constant)
    explanation: torch.Tensor  # [N] explanation id (D3; else 0)
    consistency: torch.Tensor  # [N, K] which explanations are consistent with evidence
    switch_times: torch.Tensor  # [N] first truth-switch step (D2/D4; else T)
    dataset: str = ""
    n_explanations: int = 1
    meta: dict = field(default_factory=dict)

    def to(self, device: torch.device) -> "EvidenceBatch":
        return EvidenceBatch(
            features=self.features.to(device),
            final_state=self.final_state.to(device),
            final_truth=self.final_truth.to(device),
            step_state=self.step_state.to(device),
            explanation=self.explanation.to(device),
            consistency=self.consistency.to(device),
            switch_times=self.switch_times.to(device),
            dataset=self.dataset,
            n_explanations=self.n_explanations,
            meta=self.meta,
        )


def _split_indices(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples)
    n_train = int(0.7 * n_samples)
    n_val = int(0.15 * n_samples)
    return permutation[:n_train], permutation[n_train : n_train + n_val], permutation[n_train + n_val :]


def _noise(value: float, sigma: float, rng: np.random.Generator) -> float:
    return float(np.clip(value + rng.normal(0.0, sigma), 0.0, 1.0))


def generate_conflict(
    n_samples: int, seq_len: int = 12, n_sources: int = 4, seed: int = 0,
    reliability_levels: tuple[float, ...] = (HIGH_REL, LOW_REL),
    noise_sigma: float = 0.05,
) -> EvidenceBatch:
    """D1: conflicting observations.

    Counts of strong positive/negative observations vary; contradictory cases
    mix strong evidence on both sides; unknown cases have few weak observations.
    """
    rng = np.random.default_rng(seed)
    features = np.zeros((n_samples, seq_len, evidence_feature_dim(n_sources)), dtype=np.float32)
    final_state = np.full(n_samples, UNKNOWN, dtype=np.int64)
    final_truth = np.full(n_samples, -1, dtype=np.int64)
    step_state = np.full((n_samples, seq_len), UNKNOWN, dtype=np.int64)
    consistency = np.zeros((n_samples, 1), dtype=np.float32)
    switch = np.full(n_samples, seq_len, dtype=np.int64)

    for i in range(n_samples):
        state = rng.integers(0, 4)
        for t in range(seq_len):
            draw = rng.random()
            source = int(rng.integers(0, n_sources))
            reliability = float(rng.choice(reliability_levels))
            if state == SUPPORTED:
                if draw < 0.55:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), +1, reliability, source, n_sources)
                elif draw < 0.75:
                    obs = encode_observation(_noise(WEAK, noise_sigma, rng), -1, reliability, source, n_sources)
                else:
                    obs = missing_observation(n_sources)
            elif state == REJECTED:
                if draw < 0.55:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), -1, reliability, source, n_sources)
                elif draw < 0.75:
                    obs = encode_observation(_noise(WEAK, noise_sigma, rng), +1, reliability, source, n_sources)
                else:
                    obs = missing_observation(n_sources)
            elif state == CONTRADICTORY:
                if draw < 0.4:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), +1, reliability, source, n_sources)
                elif draw < 0.8:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), -1, reliability, source, n_sources)
                else:
                    obs = missing_observation(n_sources)
            else:
                if draw < 0.3:
                    obs = encode_observation(_noise(WEAK, noise_sigma, rng), int(rng.choice((-1, 1))), reliability, source, n_sources)
                else:
                    obs = missing_observation(n_sources)
            features[i, t] = obs
        final_state[i] = state
        final_truth[i] = {SUPPORTED: 1, REJECTED: 0}.get(state, -1)
        step_state[i, :] = state
    return EvidenceBatch(
        features=torch.from_numpy(features),
        final_state=torch.from_numpy(final_state),
        final_truth=torch.from_numpy(final_truth),
        step_state=torch.from_numpy(step_state),
        explanation=torch.zeros(n_samples, dtype=torch.int64),
        consistency=torch.from_numpy(consistency),
        switch_times=torch.from_numpy(switch),
        dataset="conflict",
        n_explanations=1,
        meta={"reliability_levels": list(reliability_levels), "noise_sigma": noise_sigma},
    )


def generate_temporal(
    n_samples: int, seq_len: int = 24, n_sources: int = 4, seed: int = 0,
    switch_probability: float = 0.15, stale_fraction: float = 0.25,
    noise_sigma: float = 0.05,
) -> EvidenceBatch:
    """D2: temporal beliefs.

    The proposition's truth switches at one or more random steps. Observations
    track the current truth; `stale_fraction` of sources report the truth with
    a delay, so brief apparent contradictions arise that are temporally
    compatible. Per-step labels are the state implied by current truth plus
    evidence so far (delayed sources create temporary CONTRADICTORY states).
    """
    rng = np.random.default_rng(seed)
    features = np.zeros((n_samples, seq_len, evidence_feature_dim(n_sources)), dtype=np.float32)
    final_state = np.full(n_samples, UNKNOWN, dtype=np.int64)
    final_truth = np.zeros(n_samples, dtype=np.int64)
    step_state = np.full((n_samples, seq_len), UNKNOWN, dtype=np.int64)
    consistency = np.zeros((n_samples, 1), dtype=np.float32)
    switch_times = np.full(n_samples, seq_len, dtype=np.int64)

    stale_choices = rng.choice(n_sources, size=max(1, int(stale_fraction * n_sources)), replace=False)
    stale_sources = {int(s) for s in stale_choices}
    for i in range(n_samples):
        truth = int(rng.integers(0, 2))
        switches = [int(t) for t in np.sort(rng.choice(seq_len, size=rng.integers(1, 3), replace=False))]
        switch_times[i] = switches[0]
        switch_set = set(switches)
        source_truth = np.zeros((n_sources, seq_len), dtype=np.int64)
        current = truth
        for t in range(seq_len):
            if t in switch_set:
                current = 1 - current
            for s in range(n_sources):
                if s in stale_sources:
                    if t == 0:
                        source_truth[s, t] = current
                    else:
                        source_truth[s, t] = source_truth[s, t - 1] if rng.random() < 0.8 else current
                else:
                    source_truth[s, t] = current
        n_pos = n_neg = 0.0
        for t in range(seq_len):
            if t in switch_set:
                n_pos = n_neg = 0.0
            draw = rng.random()
            source = int(rng.integers(0, n_sources))
            reliability = HIGH_REL if source not in stale_sources else 0.5
            reported = source_truth[source, t]
            if draw < 0.75:
                obs = encode_observation(_noise(STRONG, noise_sigma, rng), 1 if reported == 1 else -1, reliability, source, n_sources)
                if reported == 1:
                    n_pos += STRONG * reliability
                else:
                    n_neg += STRONG * reliability
            else:
                obs = missing_observation(n_sources)
            features[i, t] = obs
            step_state[i, t] = state_from_counts(n_pos, n_neg, threshold=1.0)
        final_truth[i] = current
        final_state[i] = step_state[i, -1]
    return EvidenceBatch(
        features=torch.from_numpy(features),
        final_state=torch.from_numpy(final_state),
        final_truth=torch.from_numpy(final_truth),
        step_state=torch.from_numpy(step_state),
        explanation=torch.zeros(n_samples, dtype=torch.int64),
        consistency=torch.from_numpy(consistency),
        switch_times=torch.from_numpy(switch_times),
        dataset="temporal",
        n_explanations=1,
        meta={"stale_sources": sorted(stale_sources), "noise_sigma": noise_sigma},
    )


EXPLANATION_NAMES = (
    "observation_inaccurate",
    "observation_outdated",
    "environment_changed",
    "third_factor",
)


def _explanation_signature(k: int, seq_len: int, n_sources: int, rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """Characteristic (step, polarity, source) triples marking explanation k."""
    steps = rng.choice(seq_len, size=3, replace=False)
    return [(int(t), int(rng.choice((-1, 1))), int(rng.integers(0, n_sources))) for t in steps]


def generate_counterfactual(
    n_samples: int, seq_len: int = 12, n_sources: int = 4, seed: int = 0,
    n_explanations: int = 4, mask_probability: float = 0.4, noise_sigma: float = 0.05,
) -> EvidenceBatch:
    """D3: counterfactual reasoning.

    One of K explanation types generated the observations. Signature
    observations of the true type are partially masked (missing), so several
    explanations remain consistent with the observed evidence. `consistency`
    holds the analytic consistency mask; the target is the true explanation.
    """
    rng = np.random.default_rng(seed)
    features = np.zeros((n_samples, seq_len, evidence_feature_dim(n_sources)), dtype=np.float32)
    final_state = np.full(n_samples, UNKNOWN, dtype=np.int64)
    final_truth = np.zeros(n_samples, dtype=np.int64)
    step_state = np.full((n_samples, seq_len), UNKNOWN, dtype=np.int64)
    explanation = np.zeros(n_samples, dtype=np.int64)
    consistency = np.zeros((n_samples, n_explanations), dtype=np.float32)
    switch = np.full(n_samples, seq_len, dtype=np.int64)

    signatures = [_explanation_signature(k, seq_len, n_sources, rng) for k in range(n_explanations)]
    for i in range(n_samples):
        true_k = int(rng.integers(0, n_explanations))
        explanation[i] = true_k
        observed: list[tuple[int, int]] = []
        for t in range(seq_len):
            source = int(rng.integers(0, n_sources))
            marker = (t, true_k) in {(s, true_k) for s, _, _ in signatures[true_k]}
            if marker and rng.random() > mask_probability:
                polarity = next(p for s, p, _ in signatures[true_k] if s == t)
                reliability = HIGH_REL
                obs = encode_observation(_noise(STRONG, noise_sigma, rng), polarity, reliability, source, n_sources)
                observed.append((t, polarity))
            elif rng.random() < 0.25:
                polarity = int(rng.choice((-1, 1)))
                obs = encode_observation(_noise(WEAK, noise_sigma, rng), polarity, LOW_REL, source, n_sources)
            else:
                obs = missing_observation(n_sources)
            features[i, t] = obs
        for k in range(n_explanations):
            consistent = True
            for s, p, _ in signatures[k]:
                matching = [q for t, q in observed if t == s]
                if matching and all(q != p for q in matching):
                    consistent = False
                    break
            consistency[i, k] = 1.0 if consistent else 0.0
        if consistency[i, true_k] == 0.0:
            consistency[i, true_k] = 1.0
    return EvidenceBatch(
        features=torch.from_numpy(features),
        final_state=torch.from_numpy(final_state),
        final_truth=torch.from_numpy(final_truth),
        step_state=torch.from_numpy(step_state),
        explanation=torch.from_numpy(explanation),
        consistency=torch.from_numpy(consistency),
        switch_times=torch.from_numpy(switch),
        dataset="counterfactual",
        n_explanations=n_explanations,
        meta={"explanation_names": list(EXPLANATION_NAMES), "mask_probability": mask_probability},
    )


def generate_misleading(
    n_samples: int, seq_len: int = 20, n_sources: int = 4, seed: int = 0,
    noise_sigma: float = 0.05,
) -> EvidenceBatch:
    """D4: misleading evidence.

    Phase 1 (before the reliable-evidence step): a strong, LOW-reliability
    source pushes the wrong polarity. Correct behaviour is UNKNOWN.
    Phase 2: reliable evidence arrives revealing the truth. Correct behaviour
    is the true state. Per-step labels encode exactly this.
    """
    rng = np.random.default_rng(seed)
    features = np.zeros((n_samples, seq_len, evidence_feature_dim(n_sources)), dtype=np.float32)
    final_state = np.zeros(n_samples, dtype=np.int64)
    final_truth = np.zeros(n_samples, dtype=np.int64)
    step_state = np.full((n_samples, seq_len), UNKNOWN, dtype=np.int64)
    consistency = np.zeros((n_samples, 1), dtype=np.float32)
    switch = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        truth = int(rng.integers(0, 2))
        reliable_step = int(rng.integers(seq_len // 3, 2 * seq_len // 3))
        mislead_source = int(rng.integers(0, n_sources))
        reliable_source = (mislead_source + 1) % n_sources
        switch[i] = reliable_step
        for t in range(seq_len):
            if t < reliable_step:
                if rng.random() < 0.7:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), 1 if truth == 0 else -1, LOW_REL, mislead_source, n_sources)
                else:
                    obs = missing_observation(n_sources)
            else:
                draw = rng.random()
                if draw < 0.65:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), 1 if truth == 1 else -1, HIGH_REL, reliable_source, n_sources)
                elif draw < 0.8:
                    obs = encode_observation(_noise(STRONG, noise_sigma, rng), 1 if truth == 0 else -1, LOW_REL, mislead_source, n_sources)
                else:
                    obs = missing_observation(n_sources)
            features[i, t] = obs
            step_state[i, t] = UNKNOWN if t < reliable_step else (SUPPORTED if truth == 1 else REJECTED)
        final_truth[i] = truth
        final_state[i] = SUPPORTED if truth == 1 else REJECTED
    return EvidenceBatch(
        features=torch.from_numpy(features),
        final_state=torch.from_numpy(final_state),
        final_truth=torch.from_numpy(final_truth),
        step_state=torch.from_numpy(step_state),
        explanation=torch.zeros(n_samples, dtype=torch.int64),
        consistency=torch.from_numpy(consistency),
        switch_times=torch.from_numpy(switch),
        dataset="misleading",
        n_explanations=1,
        meta={"noise_sigma": noise_sigma},
    )


def generate_multistep(
    n_samples: int, seq_len: int = 24, n_sources: int = 4, seed: int = 0,
    key_step: int = 2, margin_threshold: float = 1.5, noise_sigma: float = 0.05,
) -> EvidenceBatch:
    """D5: multi-step reasoning.

    A key reliable observation near `key_step` (early in the sequence) plus a
    late decision observation jointly determine the final state; distractors
    fill the middle. The correct interpretation requires remembering the key
    observation across the distractors: a long-range dependency.
    """
    rng = np.random.default_rng(seed)
    features = np.zeros((n_samples, seq_len, evidence_feature_dim(n_sources)), dtype=np.float32)
    final_state = np.zeros(n_samples, dtype=np.int64)
    final_truth = np.zeros(n_samples, dtype=np.int64)
    step_state = np.full((n_samples, seq_len), UNKNOWN, dtype=np.int64)
    consistency = np.zeros((n_samples, 1), dtype=np.float32)
    switch = np.full(n_samples, seq_len, dtype=np.int64)

    for i in range(n_samples):
        key_polarity = int(rng.choice((-1, 1)))
        late_polarity = int(rng.choice((-1, 1)))
        agree = (key_polarity > 0) == (late_polarity > 0)
        key_source = int(rng.integers(0, n_sources))
        late_source = int(rng.integers(0, n_sources))
        for t in range(seq_len):
            if t == key_step:
                obs = encode_observation(_noise(STRONG, noise_sigma, rng), key_polarity, HIGH_REL, key_source, n_sources)
            elif t == seq_len - 1:
                obs = encode_observation(_noise(STRONG, noise_sigma, rng), late_polarity, HIGH_REL, late_source, n_sources)
            elif rng.random() < 0.5:
                obs = encode_observation(_noise(WEAK, noise_sigma, rng), int(rng.choice((-1, 1))), LOW_REL, int(rng.integers(0, n_sources)), n_sources)
            else:
                obs = missing_observation(n_sources)
            features[i, t] = obs
        if agree:
            final_state[i] = SUPPORTED if key_polarity > 0 else REJECTED
            final_truth[i] = 1 if key_polarity > 0 else 0
        else:
            final_state[i] = CONTRADICTORY
            final_truth[i] = -1
    return EvidenceBatch(
        features=torch.from_numpy(features),
        final_state=torch.from_numpy(final_state),
        final_truth=torch.from_numpy(final_truth),
        step_state=torch.from_numpy(step_state),
        explanation=torch.zeros(n_samples, dtype=torch.int64),
        consistency=torch.from_numpy(consistency),
        switch_times=torch.from_numpy(switch),
        dataset="multistep",
        n_explanations=1,
        meta={"key_step": key_step, "margin_threshold": margin_threshold},
    )


DATASET_GENERATORS = {
    "conflict": generate_conflict,
    "temporal": generate_temporal,
    "counterfactual": generate_counterfactual,
    "misleading": generate_misleading,
    "multistep": generate_multistep,
}


def get_evidence_dataset(name: str, n_samples: int, seed: int, **kwargs) -> tuple[EvidenceBatch, EvidenceBatch, EvidenceBatch]:
    """Generate a dataset and split into train/val/test by seeded permutation."""
    if name not in DATASET_GENERATORS:
        raise ValueError(f"Unknown dataset: {name}. Choose from {sorted(DATASET_GENERATORS)}.")
    batch = DATASET_GENERATORS[name](n_samples=n_samples, seed=seed, **kwargs)
    train_idx, val_idx, test_idx = _split_indices(n_samples, seed)
    return _select(batch, train_idx), _select(batch, val_idx), _select(batch, test_idx)


def _select(batch: EvidenceBatch, indices: np.ndarray) -> EvidenceBatch:
    return EvidenceBatch(
        features=batch.features[indices],
        final_state=batch.final_state[indices],
        final_truth=batch.final_truth[indices],
        step_state=batch.step_state[indices],
        explanation=batch.explanation[indices],
        consistency=batch.consistency[indices],
        switch_times=batch.switch_times[indices],
        dataset=batch.dataset,
        n_explanations=batch.n_explanations,
        meta=batch.meta,
    )
