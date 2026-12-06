"""Tests for noise geometry: generation, calibration and invariance claims."""

import math

import pytest
import torch

from complex_thinking.noise_geometry import (
    NOISE_LEVELS,
    NOISE_TYPES,
    angular_sigma,
    apply_noise,
    calibrate_noise,
    from_complex,
    geometry_statistics,
    perturb_features,
    representation_distortion,
    to_complex,
)


def sample_z(n: int = 50_000, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    magnitude = torch.rand(n, generator=generator) * 2.0 + 0.5
    angle = torch.rand(n, generator=generator) * 2 * math.pi
    return magnitude * torch.exp(1j * angle)


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_angular_noise_preserves_magnitude_only_for_angular(noise_type):
    z = sample_z()
    noisy = apply_noise(z, noise_type, 0.1, generator=torch.Generator().manual_seed(1))
    if noise_type == "angular":
        assert torch.allclose(noisy.abs(), z.abs(), atol=1e-6)
    else:
        assert not torch.allclose(noisy.abs(), z.abs(), atol=1e-3)


def test_radial_noise_preserves_phase_on_surviving_points():
    z = sample_z()
    noisy = apply_noise(z, "radial", 0.1, generator=torch.Generator().manual_seed(1))
    surviving = noisy.abs() > 0
    crossing_rate = float((~surviving).float().mean())
    assert crossing_rate < 0.1, "only the smallest-magnitude points may reach the origin"
    delta = torch.remainder(torch.angle(noisy) - torch.angle(z) + math.pi, 2 * math.pi) - math.pi
    assert float(delta[surviving].abs().max()) < 1e-6


def test_energy_calibration_exact_for_all_families_and_levels():
    z = sample_z(100_000)
    signal_energy = float((z.abs() ** 2).mean())
    for noise_type in NOISE_TYPES:
        for level, rho in NOISE_LEVELS.items():
            noisy = apply_noise(z, noise_type, rho, generator=torch.Generator().manual_seed(2))
            achieved = float(((noisy - z).abs() ** 2).mean()) / signal_energy
            assert abs(achieved - rho) < 0.02, f"{noise_type} {level}: {achieved} vs {rho}"


def test_angular_sigma_formula_matches_direct_energy():
    z = sample_z(200_000)
    for rho in (0.1, 0.5, 0.9):
        sigma = angular_sigma(rho)
        generator = torch.Generator().manual_seed(3)
        eps = torch.randn(z.shape[0], generator=generator) * sigma
        noisy = z * torch.exp(1j * eps)
        achieved = float(((noisy - z).abs() ** 2).mean() / (z.abs() ** 2).mean())
        predicted = 2.0 * (1.0 - math.exp(-(sigma**2) / 2.0))
        assert abs(achieved - predicted) < 0.02


def test_angular_sigma_rejects_invalid_ratios():
    with pytest.raises(ValueError):
        angular_sigma(2.0)
    with pytest.raises(ValueError):
        angular_sigma(-0.1)


def test_zero_energy_ratio_is_identity():
    z = sample_z()
    for noise_type in NOISE_TYPES:
        noisy = apply_noise(z, noise_type, 0.0)
        assert torch.equal(noisy, z)


def test_apply_noise_is_reproducible_given_seed():
    z = sample_z()
    first = apply_noise(z, "combined", 0.1, generator=torch.Generator().manual_seed(5))
    second = apply_noise(z, "combined", 0.1, generator=torch.Generator().manual_seed(5))
    assert torch.equal(first, second)


def test_calibrate_noise_rejects_zero_signal():
    with pytest.raises(ValueError):
        calibrate_noise(torch.zeros(10, dtype=torch.cfloat), "radial", 0.1)


def test_calibrate_noise_rejects_unknown_type():
    with pytest.raises(ValueError):
        calibrate_noise(sample_z(10), "isotropic", 0.1)


def test_representation_distortion_zero_for_invariant_features():
    z = sample_z()
    noisy = apply_noise(z, "angular", 0.5, generator=torch.Generator().manual_seed(4))
    assert representation_distortion(z, noisy, "magnitude") < 1e-12
    assert representation_distortion(z, noisy, "phase") > 1e-6


def test_geometry_statistics_returns_finite_values():
    z = sample_z()
    for noise_type in NOISE_TYPES:
        noisy = apply_noise(z, noise_type, 0.1, generator=torch.Generator().manual_seed(6))
        stats = geometry_statistics(z, noisy)
        assert set(stats) >= {
            "radial_noise_var",
            "angular_noise_var",
            "noise_energy_ratio",
            "phase_stability",
            "predictor_magnitude_over_phase",
        }
        assert all(math.isfinite(v) for v in stats.values())


def test_geometry_statistics_detects_angular_radial_ratio():
    z = sample_z()
    angular = apply_noise(z, "angular", 0.1, generator=torch.Generator().manual_seed(7))
    radial = apply_noise(z, "radial", 0.1, generator=torch.Generator().manual_seed(7))
    stats_angular = geometry_statistics(z, angular)
    stats_radial = geometry_statistics(z, radial)
    assert stats_angular["angular_radial_ratio"] > 1.0
    assert stats_radial["angular_radial_ratio"] < 1.0


def test_perturb_features_preserves_shape_and_extra_columns():
    x = torch.randn(32, 4)
    out = perturb_features(x, "angular", 0.1, seed=0)
    assert out.shape == x.shape
    assert torch.equal(out[:, 2:], x[:, 2:])


def test_from_complex_roundtrip():
    x = torch.randn(16, 2)
    z = to_complex(x)
    assert torch.allclose(from_complex(z), x)
    with pytest.raises(ValueError):
        to_complex(torch.randn(4, 1))
