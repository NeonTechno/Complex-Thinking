"""Tests for the symbolic belief and contradiction engines."""


import torch

from complex_thinking.cognitive.belief import (
    BELIEF_FEATURE_DIM,
    BeliefEngine,
    ContradictionEngine,
    belief_engine_features,
    four_state_rule,
)
from complex_thinking.cognitive.contradiction import (
    conflict_resolution_accuracy,
    contradiction_detection_metrics,
    prf,
)
from complex_thinking.cognitive.evidence import (
    CONTRADICTORY,
    REJECTED,
    SUPPORTED,
    UNKNOWN,
)


def make_features(signed, strength, polarity, reliability, n_sources=2):
    batch = len(signed)
    steps = len(signed[0])
    features = torch.zeros(batch, steps, 4 + n_sources)
    for i in range(batch):
        for t in range(steps):
            features[i, t, 0] = signed[i][t]
            features[i, t, 1] = strength[i][t]
            features[i, t, 2] = polarity[i][t]
            features[i, t, 3] = reliability[i][t]
    return features


class TestBeliefEngine:
    def test_streams_accumulate_with_decay(self):
        engine = BeliefEngine(decay=1.0)
        features = make_features([[0.8, 0.8]], [[0.8, 0.8]], [[1, 1]], [[1.0, 1.0]])
        output = engine(features)
        assert output["s_pos"][0, 0] == 0.8
        assert abs(output["s_pos"][0, 1] - 1.6) < 1e-6
        assert output["s_neg"].abs().sum() == 0

    def test_decay_bounds(self):
        engine = BeliefEngine(decay=0.5)
        features = make_features(
            [[0.8] * 20], [[0.8] * 20], [[1] * 20], [[1.0] * 20]
        )
        output = engine(features)
        assert output["s_pos"][0, -1] < 1.61

    def test_invalid_decay_raises(self):
        try:
            BeliefEngine(decay=0.0)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")

    def test_four_state_rule(self):
        s_pos = torch.tensor([2.0, 0.1, 2.0, 0.1])
        s_neg = torch.tensor([0.1, 2.0, 2.0, 0.1])
        state = four_state_rule(s_pos, s_neg, threshold=1.0)
        assert state.tolist() == [SUPPORTED, REJECTED, CONTRADICTORY, UNKNOWN]

    def test_conflict_and_confidence(self):
        engine = BeliefEngine(decay=1.0)
        features = make_features(
            [[0.8, -0.8]], [[0.8, 0.8]], [[1, -1]], [[1.0, 1.0]]
        )
        output = engine(features)
        assert abs(output["conflict"][0, -1] - 1.0) < 1e-6
        assert abs(output["confidence"][0, -1] - 0.0) < 1e-6

    def test_confidence_separate_from_state(self):
        engine = BeliefEngine(decay=1.0)
        features = make_features([[0.8, 0.8]], [[0.8, 0.8]], [[1, 1]], [[1.0, 1.0]])
        output = engine(features)
        assert output["state"][0, -1] == SUPPORTED
        assert output["confidence"][0, -1] == 1.0

    def test_engine_features_shape(self):
        engine = BeliefEngine()
        features = make_features([[0.8], [-0.8]], [[0.8], [0.8]], [[1], [-1]], [[1.0], [0.5]])
        output = engine(features)
        composed = belief_engine_features(output)
        assert composed.shape == (2, 1, BELIEF_FEATURE_DIM)
        assert torch.isfinite(composed).all()

    def test_extreme_values_stay_finite(self):
        engine = BeliefEngine()
        features = make_features([[1e6, -1e6]], [[1e6, 1e6]], [[1, -1]], [[1e6, 1e6]])
        output = engine(features)
        assert torch.isfinite(output["s_pos"]).all()
        assert torch.isfinite(output["conflict"]).all()

    def test_all_missing_evidence_gives_unknown(self):
        engine = BeliefEngine()
        features = torch.zeros(3, 5, 8)
        output = engine(features)
        assert (output["state"] == UNKNOWN).all()


class TestContradictionEngine:
    def test_detection_events(self):
        engine = BeliefEngine(decay=1.0)
        contradiction = ContradictionEngine(engine)
        features = make_features(
            [[0.8, 0.8, -0.8], [0.0, 0.0, 0.0]],
            [[0.8, 0.8, 0.8], [0.0, 0.0, 0.0]],
            [[1, 1, -1], [0, 0, 0]],
            [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
        )
        analysis = contradiction.analyse(features)
        assert torch.isfinite(analysis["contradiction_event"].float()).all()

    def test_prf(self):
        predictions = torch.tensor([0, 2, 2, 3])
        labels = torch.tensor([2, 2, 3, 3])
        result = prf(predictions, labels, positive_class=2)
        assert result["precision"] == 0.5
        assert result["recall"] == 0.5
        assert abs(result["f1"] - 0.5) < 1e-9

    def test_contradiction_detection_metrics(self):
        predictions = torch.tensor([CONTRADICTORY, UNKNOWN, UNKNOWN])
        labels = torch.tensor([CONTRADICTORY, CONTRADICTORY, UNKNOWN])
        result = contradiction_detection_metrics(predictions, labels)
        assert result["precision"] == 1.0
        assert result["recall"] == 0.5
        assert abs(result["unknown_vs_contradictory_accuracy"] - 2 / 3) < 1e-5

    def test_no_contradictory_labels_gives_zero_recall(self):
        predictions = torch.tensor([0, 1, 3])
        labels = torch.tensor([0, 1, 3])
        result = contradiction_detection_metrics(predictions, labels)
        assert result["recall"] == 0.0
        assert result["unknown_vs_contradictory_accuracy"] == 1.0

    def test_conflict_resolution_accuracy(self):
        step_states = torch.tensor([[0, 0, 1, 1]])
        step_labels = torch.tensor([[3, 3, 1, 1]])
        switch = torch.tensor([2])
        assert conflict_resolution_accuracy(step_states, step_labels, switch) == 1.0
        step_states_wrong = torch.tensor([[0, 0, 0, 0]])
        assert conflict_resolution_accuracy(step_states_wrong, step_labels, switch) == 0.0
        assert conflict_resolution_accuracy(step_states, step_labels, torch.tensor([9])) == 0.0
