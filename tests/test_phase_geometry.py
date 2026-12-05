"""Tests for Experiment F statistics and mixed-orientation training."""

import itertools
import math

import torch

from complex_thinking.analysis import holm_correction, paired_comparison
from complex_thinking.data import get_dataset
from complex_thinking.experiment import RunConfig, build_model, count_parameters
from complex_thinking.transforms import rotate


class TestHolmCorrection:
    def test_empty(self):
        assert holm_correction({}) == {}

    def test_single_comparison_unchanged(self):
        assert holm_correction({"a": 0.03}) == {"a": 0.03}

    def test_step_down_ordering(self):
        adjusted = holm_correction({"a": 0.001, "b": 0.02, "c": 0.04})
        assert adjusted["a"] == 0.003
        assert adjusted["b"] == 0.04
        assert adjusted["c"] == 0.04

    def test_never_decreases_and_capped_at_one(self):
        adjusted = holm_correction({"a": 0.6, "b": 0.9, "c": 0.5})
        values = list(adjusted.values())
        assert values == sorted(values)
        assert all(v <= 1.0 for v in values)
        assert all(v >= p for v, p in zip(values, [0.5, 0.6, 0.9]))


class TestPairedComparisonEffectSize:
    def test_cohen_d_sign_and_magnitude(self):
        import numpy as np

        a = np.array([0.9, 0.85, 0.88, 0.91, 0.87])
        b = np.array([0.8, 0.82, 0.79, 0.83, 0.81])
        result = paired_comparison(a, b)
        differences = a - b
        assert result["cohen_d"] == differences.mean() / differences.std(ddof=1)
        assert result["cohen_d"] > 2

    def test_zero_difference_zero_effect(self):
        import numpy as np

        result = paired_comparison(np.ones(5), np.ones(5))
        assert result["cohen_d"] == 0.0
        assert result["p_value"] == 1.0


class TestMixedOrientationTraining:
    def make(self, seed: int = 0):
        from complex_thinking.phase_geometry import (
            MIXED_HELDOUT_ANGLES,
            MIXED_TRAIN_ANGLES,
            make_mixed_orientation_train,
        )

        x_train, y_train, _, _ = get_dataset("two_moons", seed=seed, n_samples=400)
        x_mixed, y_mixed = make_mixed_orientation_train(x_train, y_train, seed)
        return x_train, y_train, x_mixed, y_mixed, MIXED_TRAIN_ANGLES, MIXED_HELDOUT_ANGLES

    def test_preserves_size_and_labels(self):
        x_train, y_train, x_mixed, y_mixed, _, _ = self.make()
        assert x_mixed.shape == x_train.shape
        assert y_mixed.shape == y_train.shape

    def test_every_point_is_a_rotation_by_a_training_angle(self):
        x_train, _, x_mixed, _, train_angles, _ = self.make()
        candidates = torch.stack([rotate(x_train, angle) for angle in train_angles])
        for point in x_mixed:
            distances = (candidates - point.unsqueeze(0)).norm(dim=-1).min()
            assert distances < 1e-5

    def test_held_out_angles_absent(self):
        x_train, _, x_mixed, _, _, heldout_angles = self.make()
        for angle in heldout_angles:
            rotated = rotate(x_train, angle)
            min_distance = (rotated.unsqueeze(1) - x_mixed.unsqueeze(0)).norm(dim=-1).min()
            assert min_distance > 1e-5

    def test_reproducible(self):
        _, _, first, _, _, _ = self.make(seed=4)
        _, _, second, _, _, _ = self.make(seed=4)
        assert torch.allclose(first, second)


class TestGroupAveragePreset:
    def test_group_avg_matches_real_parameter_count(self):
        config = RunConfig()
        group_model = build_model("real_group_avg", config, in_features=2)
        real_model = build_model("real", config, in_features=2)
        assert count_parameters(group_model) == count_parameters(real_model)

    def test_unknown_model_rejected(self):
        config = RunConfig()
        try:
            build_model("nonexistent", config, in_features=2)
        except ValueError as error:
            assert "Unknown model" in str(error)
        else:
            raise AssertionError("expected ValueError")


def test_rotation_grid_covers_0_to_330():
    from complex_thinking.phase_geometry import ROTATION_GRID

    assert ROTATION_GRID[0] == 0.0
    assert ROTATION_GRID[-1] == 330.0
    assert len(ROTATION_GRID) == 12
    assert all(math.isclose(b - a, 30.0) for a, b in itertools.pairwise(ROTATION_GRID))
