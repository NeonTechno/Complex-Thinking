"""Tests for feature-pairing utilities and the pairing-capable models."""

import math

import pytest
import torch

from complex_thinking.experiment import MODEL_PRESETS, RunConfig, build_model
from complex_thinking.models import ComplexMLP, LearnedPairingMLP, PolarFeatureMLP, count_parameters
from complex_thinking.pairing import (
    PAIRING_STRATEGIES,
    apply_pairing,
    correlation_pairing,
    orthogonal_transform,
    pairing_indices,
    pca_transform,
)


def test_pairing_indices_partition_features():
    for strategy in ("adjacent", "strided", "random", "orthogonal"):
        indices = pairing_indices(strategy, 8, seed=0)
        assert indices.shape == (2, 4)
        assert set(indices[0].tolist()).isdisjoint(indices[1].tolist())
        assert set(indices.flatten().tolist()) == set(range(8))


def test_domain_pairing_requires_pairs():
    with pytest.raises(ValueError):
        pairing_indices("domain", 4)
    indices = pairing_indices("domain", 4, domain_pairs=[(1, 3), (0, 2)])
    assert sorted(indices.flatten().tolist()) == [0, 1, 2, 3]


def test_correlation_pairing_requires_reference():
    with pytest.raises(ValueError):
        pairing_indices("correlation", 4)
    x = torch.randn(200, 4)
    indices = correlation_pairing(x)
    assert indices.shape == (2, 2)


def test_apply_pairing_preserves_feature_multiset():
    x = torch.randn(64, 8)
    paired = apply_pairing(x, pairing_indices("random", 8, seed=1))
    assert torch.allclose(torch.sort(x, dim=1).values, torch.sort(paired, dim=1).values)


def test_polar_feature_mlp_forward_shapes():
    x = torch.randn(16, 8)
    for variant, per_pair in (("polar_cossin", 3), ("phase_only", 2), ("magnitude_only", 1)):
        model = PolarFeatureMLP(width=8, num_classes=2, in_features=8, variant=variant)
        logits = model(x)
        assert logits.shape == (16, 2)
    model = PolarFeatureMLP(width=8, num_classes=2, in_features=8)
    with pytest.raises(ValueError):
        model(torch.randn(16, 7))
    with pytest.raises(ValueError):
        PolarFeatureMLP(variant="invalid")


def test_polar_features_match_manual_computation():
    x = torch.tensor([[3.0, 4.0]])
    model = PolarFeatureMLP(width=4, num_classes=2, in_features=2)
    features = model.polar_features(x)
    expected = torch.tensor([[math.log(6.0), 0.6, 0.8]])
    assert torch.allclose(features, expected, atol=1e-4)


def test_learned_pairing_parameter_count_additive():
    model = LearnedPairingMLP(width=8, num_classes=2, in_features=8, depth=2)
    inner = ComplexMLP(width=8, num_classes=2, in_features=8, depth=2)
    projection = sum(p.numel() for p in model.projection.parameters())
    assert count_parameters(model) == projection + count_parameters(inner)


def test_learned_pairing_forward():
    model = LearnedPairingMLP(width=8, num_classes=2, in_features=8, depth=2)
    logits = model(torch.randn(4, 8))
    assert logits.shape == (4, 2)
    with pytest.raises(ValueError):
        model(torch.randn(4, 6))


def test_new_presets_build_and_forward():
    config = RunConfig(models=[])
    for name in (
        "real_polar",
        "real_polar_matched",
        "real_polar_phase_only",
        "real_polar_magnitude_only",
        "complex_learned_pairing",
    ):
        assert name in MODEL_PRESETS
        for in_features in (2, 8):
            model = build_model(name, config, in_features=in_features)
            logits = model(torch.randn(4, in_features))
            assert logits.shape == (4, 2)


def test_real_polar_matched_close_to_complex_capacity():
    config = RunConfig(models=[])
    complex_model = build_model("complex", config, in_features=2)
    polar_matched = build_model("real_polar_matched", config, in_features=2)
    ratio = count_parameters(polar_matched) / count_parameters(complex_model)
    assert 0.8 < ratio < 1.25


def test_orthogonal_transform_preserves_geometry():
    x = torch.randn(128, 8)
    y = orthogonal_transform(x, seed=2)
    assert torch.allclose(x @ x.T, y @ y.T, atol=1e-3)


def test_pca_transform_shapes():
    x = torch.randn(64, 8)
    transformed, components = pca_transform(x)
    assert transformed.shape == x.shape
    assert components.shape == (8, 8)


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        pairing_indices("diagonal", 4)
    assert "diagonal" not in PAIRING_STRATEGIES
