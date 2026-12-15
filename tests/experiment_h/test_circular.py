"""Tests for circular statistics."""

import math

import torch

from complex_thinking.circular import (
    angular_difference,
    circular_distance,
    circular_mean,
    circular_std,
    circular_variance,
    resultant_length,
    wrap_to_pi,
)


def test_angular_distance_across_boundary():
    angles = torch.tensor([math.pi, -math.pi])
    assert float(circular_distance(angles[0], angles[1])) < 1e-6


def test_wrap_to_pi_principal_branch_and_idempotence():
    angles = torch.tensor([-7.0, -math.pi, -0.1, 0.0, 0.1, math.pi, 3.5, 7.0])
    wrapped = wrap_to_pi(angles)
    assert ((wrapped >= -math.pi) & (wrapped < math.pi)).all()
    assert torch.equal(wrap_to_pi(wrapped), wrapped)


def test_angular_difference_wraps():
    assert abs(float(angular_difference(torch.tensor([math.pi]), torch.tensor([-math.pi])))) < 1e-6


def test_resultant_length_range_and_extremes():
    concentrated = torch.randn(100_000) * 0.02
    uniform = torch.rand(100_000) * 2 * math.pi - math.pi
    r_conc = float(resultant_length(concentrated))
    r_unif = float(resultant_length(uniform))
    assert 0.99 < r_conc <= 1.0
    assert r_unif < 0.02


def test_circular_variance_complement():
    angles = torch.randn(50_000) * 0.1
    v = float(circular_variance(angles))
    r = float(resultant_length(angles))
    assert abs((1.0 - v) - r) < 1e-9


def test_circular_mean_of_symmetric_phases():
    angles = torch.cat((torch.tensor([1.0]), torch.tensor([-1.0])))
    assert abs(float(circular_mean(angles))) < 1e-6


def test_circular_std_matches_wrapped_normal_sigma():
    sigma = 0.2
    angles = torch.randn(200_000) * sigma
    assert abs(float(circular_std(angles)) - sigma) < 0.02
