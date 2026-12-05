"""Tests for Experiment G evidence datasets."""

import torch

from complex_thinking.cognitive.evidence import (
    CONTRADICTORY,
    SUPPORTED,
    UNKNOWN,
    EvidenceBatch,
    encode_observation,
    evidence_feature_dim,
    get_evidence_dataset,
    missing_observation,
)


class TestFeatureEncoding:
    def test_layout(self):
        features = encode_observation(0.8, +1, 0.9, 2, 4)
        assert features.shape == (8,)
        assert features[0] == 0.8
        assert features[1] == 0.8
        assert features[2] == 1.0
        assert features[3] == 0.9
        assert features[4:].argmax() == 2

    def test_missing_observation_is_all_neutral(self):
        features = missing_observation(3)
        assert features.shape == (7,)
        assert features[:4].sum() == 0.0
        assert features[4:].sum() == 0.0

    def test_dim_formula(self):
        assert evidence_feature_dim(4) == 8
        assert evidence_feature_dim(1) == 5


class TestDatasetGeneration:
    def test_shapes_and_labels(self):
        for name in ("conflict", "temporal", "counterfactual", "misleading", "multistep"):
            train, val, test = get_evidence_dataset(name, 200, seed=0)
            assert isinstance(train, EvidenceBatch)
            assert train.features.shape[1:] == val.features.shape[1:] == test.features.shape[1:]
            assert train.features.shape[-1] == evidence_feature_dim(4)
            total = train.features.shape[0] + val.features.shape[0] + test.features.shape[0]
            assert total == 200

    def test_splits_are_disjoint(self):
        train, _val, test = get_evidence_dataset("conflict", 200, seed=3)
        train_sequences = {tuple(sequence.flatten().tolist()) for sequence in train.features}
        test_sequences = {tuple(sequence.flatten().tolist()) for sequence in test.features}
        assert not (train_sequences & test_sequences)

    def test_same_seed_reproduces_identically(self):
        a_train, _, a_test = get_evidence_dataset("temporal", 150, seed=7)
        b_train, _, b_test = get_evidence_dataset("temporal", 150, seed=7)
        assert torch.equal(a_train.features, b_train.features)
        assert torch.equal(a_test.step_state, b_test.step_state)

    def test_different_seed_differ(self):
        a, _, _ = get_evidence_dataset("conflict", 150, seed=0)
        b, _, _ = get_evidence_dataset("conflict", 150, seed=1)
        assert not torch.equal(a.features, b.features)

    def test_conflict_covers_all_four_states(self):
        train, _, _ = get_evidence_dataset("conflict", 600, seed=0)
        assert set(train.final_state.unique().tolist()) == {0, 1, 2, 3}

    def test_temporal_contains_contradictory_windows(self):
        train, _, _ = get_evidence_dataset("temporal", 400, seed=0)
        assert (train.step_state == CONTRADICTORY).sum() > 0

    def test_misleading_labels_unknown_before_reliable_evidence(self):
        train, _, _ = get_evidence_dataset("misleading", 100, seed=0)
        for i in range(train.features.shape[0]):
            switch = int(train.switch_times[i])
            assert (train.step_state[i, :switch] == UNKNOWN).all()
            assert train.step_state[i, -1] in (SUPPORTED, 1)

    def test_counterfactual_consistency_includes_truth(self):
        train, _, _ = get_evidence_dataset("counterfactual", 100, seed=0, n_explanations=4)
        for i in range(train.features.shape[0]):
            assert train.consistency[i, train.explanation[i]] == 1.0

    def test_multistep_three_states(self):
        train, _, _ = get_evidence_dataset("multistep", 400, seed=0)
        assert set(train.final_state.unique().tolist()) == {0, 1, CONTRADICTORY}

    def test_features_bounded(self):
        train, _, _ = get_evidence_dataset("conflict", 300, seed=0)
        assert train.features.min() >= -1.0
        assert train.features.max() <= 1.0

    def test_unknown_dataset_raises(self):
        try:
            get_evidence_dataset("nonexistent", 10, seed=0)
        except ValueError as error:
            assert "nonexistent" in str(error)
        else:
            raise AssertionError("expected ValueError")


class TestEdgeCases:
    def test_very_small_dataset(self):
        train, val, test = get_evidence_dataset("conflict", 10, seed=0)
        assert train.features.shape[0] == 7
        assert val.features.shape[0] == 1
        assert test.features.shape[0] == 2

    def test_no_nan_in_generated_features(self):
        for name in ("conflict", "temporal", "counterfactual", "misleading", "multistep"):
            train, val, test = get_evidence_dataset(name, 100, seed=0)
            for split in (train, val, test):
                assert torch.isfinite(split.features).all()
