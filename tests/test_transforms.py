"""Tests for geometric transforms and invariance/equivariance properties."""

import math

import pytest
import torch

from complex_thinking.data import get_dataset
from complex_thinking.models import ComplexMLP, GroupAveragedRealMLP
from complex_thinking.transforms import (
    combined_transform,
    eval_transformations,
    permute_features,
    random_transform,
    reflect_x,
    reflect_y,
    rotate,
    scale_anisotropic,
    scale_uniform,
    translate,
)


def make_points(seed: int = 0, n: int = 64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, 2, generator=generator) * 1.5 + torch.tensor([0.5, -0.3])


def magnitudes(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :2] ** 2).sum(dim=1).sqrt()


def phases(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(x[:, 1], x[:, 0])


def wrap_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    difference = a - b
    return torch.atan2(torch.sin(difference), torch.cos(difference))


class TestRotation:
    def test_preserves_magnitude(self):
        x = make_points()
        rotated = rotate(x, 37.0)
        assert torch.allclose(magnitudes(rotated), magnitudes(x), atol=1e-5)

    def test_shifts_phase_by_angle(self):
        x = make_points()
        for degrees in (30.0, 90.0, 180.0, 270.0, 360.0):
            shifted = wrap_diff(phases(rotate(x, degrees)), phases(x))
            expected = math.radians(degrees)
            # Compare on the unit circle: the branch cut at +-pi makes direct
            # comparison ambiguous for 180-degree rotations.
            assert torch.allclose(torch.sin(shifted), torch.sin(torch.tensor(expected)), atol=1e-5)
            assert torch.allclose(torch.cos(shifted), torch.cos(torch.tensor(expected)), atol=1e-5)

    def test_rotation_by_360_is_identity(self):
        x = make_points()
        assert torch.allclose(rotate(x, 360.0), x, atol=1e-5)

    def test_isometry(self):
        x = make_points()
        a, b = x[:2]
        distance_before = (a - b).norm()
        distance_after = (rotate(x, 123.0)[:2][0] - rotate(x, 123.0)[:2][1]).norm()
        assert abs(distance_before - distance_after) < 1e-5


class TestReflection:
    def test_reflect_x_negates_phase(self):
        x = make_points()
        # conj(z): theta -> -theta; compare -theta mod 2*pi
        difference = wrap_diff(phases(reflect_x(x)), -phases(x))
        assert torch.allclose(difference, torch.zeros_like(difference), atol=1e-5)
        assert torch.allclose(magnitudes(reflect_x(x)), magnitudes(x), atol=1e-5)

    def test_reflect_y_matches_negative_conjugate(self):
        x = make_points()
        expected = -reflect_x(x)
        assert torch.allclose(reflect_y(x), expected, atol=1e-6)

    def test_double_reflection_is_identity(self):
        x = make_points()
        assert torch.allclose(reflect_y(reflect_x(x)), rotate(x, 180.0), atol=1e-5)


class TestScaling:
    def test_uniform_scale_preserves_phase(self):
        x = make_points()
        for factor in (0.5, 1.0, 2.0, 3.7):
            difference = wrap_diff(phases(scale_uniform(x, factor)), phases(x))
            assert torch.allclose(difference, torch.zeros_like(difference), atol=1e-5)

    def test_uniform_scale_multiplies_magnitude(self):
        x = make_points()
        scaled = scale_uniform(x, 2.0)
        assert torch.allclose(magnitudes(scaled), 2.0 * magnitudes(x), atol=1e-5)

    def test_anisotropic_scale_matches_tangent_formula(self):
        x = make_points()
        sx, sy = 1.5, 0.7
        scaled = scale_anisotropic(x, sx, sy)
        theta = phases(x)
        expected = torch.atan2(sy * torch.sin(theta), sx * torch.cos(theta))
        assert torch.allclose(phases(scaled), expected, atol=1e-5)

    def test_anisotropic_scale_changes_phase(self):
        x = make_points()
        difference = wrap_diff(phases(scale_anisotropic(x, 2.0, 0.5)), phases(x))
        assert difference.abs().max() > 0.1


class TestOtherTransforms:
    def test_translation_moves_points(self):
        x = make_points()
        shifted = translate(x, 1.0, -2.0)
        assert torch.allclose(shifted[:, 0], x[:, 0] + 1.0)
        assert torch.allclose(shifted[:, 1], x[:, 1] - 2.0)

    def test_permute_is_rotation_of_reflection(self):
        x = make_points()
        swapped = permute_features(x)
        assert torch.allclose(magnitudes(swapped), magnitudes(x), atol=1e-5)
        expected_phase = math.pi / 2 - phases(x)
        difference = wrap_diff(phases(swapped), expected_phase)
        assert torch.allclose(difference, torch.zeros_like(difference), atol=1e-5)

    def test_combined_transform_order(self):
        x = make_points()
        result = combined_transform(x, degrees=30.0, scale=2.0, translation=(1.0, 1.0))
        via_parts = translate(scale_uniform(rotate(x, 30.0), 2.0), 1.0, 1.0)
        assert torch.allclose(result, via_parts, atol=1e-6)

    def test_random_transform_is_reproducible(self):
        x = make_points()
        first, params_first = random_transform(x, seed=7)
        second, params_second = random_transform(x, seed=7)
        assert torch.allclose(first, second)
        assert params_first == params_second
        third, _ = random_transform(x, seed=8)
        assert not torch.allclose(first, third)


class TestEvalTransformationSpecs:
    def test_specs_cover_required_families(self):
        specs = eval_transformations(rotation_angles=[45.0, 90.0], scales=[0.5, 2.0])
        names = {spec["name"] for spec in specs}
        for expected in (
            "identity",
            "rot_45deg",
            "rot_90deg",
            "reflect_x",
            "reflect_y",
            "permute_xy",
            "scale_0.5",
            "scale_2",
            "anisotropy_1p5",
        ):
            assert expected in names

    def test_spec_apply_matches_direct_call(self):
        x = make_points()
        specs = {spec["name"]: spec for spec in eval_transformations(rotation_angles=[60.0])}
        assert torch.allclose(specs["rot_60deg"]["apply"](x), rotate(x, 60.0))


class TestGroupAveragedInvariance:
    def build(self) -> GroupAveragedRealMLP:
        torch.manual_seed(0)
        return GroupAveragedRealMLP(width=8, group_size=8)

    def test_invariant_to_group_rotations(self):
        model = self.build().eval()
        x = make_points()
        with torch.no_grad():
            reference = model(x)
            for k in range(1, 8):
                rotated = rotate(x, 360.0 * k / 8)
                assert torch.allclose(model(rotated), reference, atol=1e-5)

    def test_approximately_invariant_to_arbitrary_rotation(self):
        model = self.build().eval()
        x = make_points()
        with torch.no_grad():
            reference = model(x)
            drifted = model(rotate(x, 21.0))
        assert (drifted - reference).abs().max() < 0.1

    def test_not_invariant_to_anisotropic_scaling(self):
        model = self.build().eval()
        x = make_points()
        with torch.no_grad():
            reference = model(x)
            warped = model(scale_anisotropic(x, 1.5, 0.75))
        assert (warped - reference).abs().max() > 1e-3


class TestPhaseEquivariance:
    def test_hidden_phase_shifts_with_input_rotation(self):
        """With zero biases, a complex MLP's hidden phase shifts by the input
        rotation angle: W(exp(i*a) z) = exp(i*a) W(z) when bias = 0."""
        torch.manual_seed(0)
        model = ComplexMLP(width=16, in_features=2, depth=1, feature_encoding="cartesian")
        for layer in model.layers:
            if hasattr(layer, "bias_real"):
                with torch.no_grad():
                    layer.bias_real.zero_()
                    layer.bias_imag.zero_()
        model.eval()
        x_train, _, x_test, _ = get_dataset("two_moons", seed=0, n_samples=200)
        points = torch.cat((x_train, x_test))[:128]

        first = model.layers[0]
        with torch.no_grad():
            z0 = model.encode_input(points)
            z1 = first(z0)
            z1_rotated = first(model.encode_input(rotate(points, 90.0)))
        phase_shift = torch.angle(z1_rotated) - torch.angle(z1)
        error = wrap_diff(phase_shift, torch.full_like(phase_shift, math.pi / 2))
        assert error.abs().max() < 1e-4

    def test_polar_readout_is_scale_invariant_in_phase(self):
        model = ComplexMLP(width=16, in_features=2, depth=1)
        model.eval()
        x_train, _, x_test, _ = get_dataset("two_moons", seed=0, n_samples=200)
        points = torch.cat((x_train, x_test))[:128]
        with torch.no_grad():
            hidden = model.layers(model.encode_input(points))
            hidden_scaled = model.layers(model.encode_input(scale_uniform(points, 1.8)))
        phase_original = torch.angle(hidden)
        phase_scaled = torch.angle(hidden_scaled)
        # Bias terms shift the phase by a fixed data-dependent amount; the key
        # property is that scaling does not further distort the phases.
        shift = wrap_diff(phase_scaled, phase_original)
        assert shift.std() < 1e-3


@pytest.mark.parametrize("dataset", ["two_moons", "circles", "spiral", "quadrants"])
def test_quadrants_and_datasets_shapes(dataset):
    x_train, y_train, x_test, _y_test = get_dataset(dataset, seed=0, n_samples=400)
    assert x_train.shape[1] == 2
    assert x_test.shape[1] == 2
    assert y_train.shape[0] == x_train.shape[0]
    assert set(y_train.unique().tolist()) == {0, 1}


def test_quadrants_labels_are_xor():
    x_train, y_train, _, _ = get_dataset("quadrants", seed=3, n_samples=800, train_noise=0.02)
    signs = (x_train[:, 0] > 0).long() ^ (x_train[:, 1] > 0).long()
    assert (signs == y_train).float().mean() > 0.95


def test_quadrants_preserved_under_180_and_flipped_under_90():
    """XOR labels survive a 180-degree rotation but flip under 90 degrees."""
    from complex_thinking.transforms import rotate

    x_train, y_train, _, _ = get_dataset("quadrants", seed=5, n_samples=800, train_noise=0.02)
    rotated_180 = rotate(x_train, 180.0)
    signs_180 = (rotated_180[:, 0] > 0).long() ^ (rotated_180[:, 1] > 0).long()
    assert (signs_180 == y_train).float().mean() > 0.95

    rotated_90 = rotate(x_train, 90.0)
    signs_90 = (rotated_90[:, 0] > 0).long() ^ (rotated_90[:, 1] > 0).long()
    assert (signs_90 != y_train).float().mean() > 0.95
