"""Circular statistics with correct wrapping at the -pi / +pi boundary.

Raw angular differences must never be treated as Euclidean differences: the
angles pi and -pi are identical points on the circle but a distance of 2*pi
apart in linear coordinates. Every function here reduces angular quantities
to the principal branch (-pi, pi] before computing means, variances or
distances.
"""

import math

import torch


def wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
    """Map angles to the principal branch (-pi, pi]."""
    return torch.remainder(angles + math.pi, 2 * math.pi) - math.pi


def angular_difference(angles_a: torch.Tensor, angles_b: torch.Tensor) -> torch.Tensor:
    """Wrapped difference a - b in (-pi, pi]."""
    return wrap_to_pi(angles_a - angles_b)


def circular_mean(angles: torch.Tensor) -> torch.Tensor:
    """Circular mean over the last dimension: arg of the mean resultant.

    mean = arg( sum_k exp(i * theta_k) )
    """
    return torch.angle(torch.exp(1j * angles.to(torch.float64)).mean(dim=-1))


def resultant_length(angles: torch.Tensor) -> torch.Tensor:
    """Mean resultant length R in [0, 1]; R ~ 1 means phases are concentrated."""
    return torch.exp(1j * angles.to(torch.float64)).mean(dim=-1).abs()


def circular_variance(angles: torch.Tensor) -> torch.Tensor:
    """Circular variance V = 1 - R in [0, 1]."""
    return 1.0 - resultant_length(angles)


def circular_std(angles: torch.Tensor) -> torch.Tensor:
    """Circular standard deviation sqrt(-2 * log(R)) in radians."""
    resultant = resultant_length(angles).clamp(min=1e-12)
    return torch.sqrt(-2.0 * torch.log(resultant))


def circular_distance(angles_a: torch.Tensor, angles_b: torch.Tensor) -> torch.Tensor:
    """Elementwise wrapped absolute distance |a - b|_circle in [0, pi]."""
    return angular_difference(angles_a, angles_b).abs()


def circular_mean_resultant_test_p_value(angles_groups: list[torch.Tensor]) -> float:
    """Watson-Williams style test that several angle groups share a mean.

    Uses the standard large-sample F approximation with the pooled mean
    resultant length. Returns an approximate p-value; intended as a
    descriptive summary for visualisation, not a substitute for exact
    circular tests.
    """
    import numpy as np
    from scipy import stats as scipy_stats

    means = []
    resultants = []
    sizes = []
    for angles in angles_groups:
        flat = angles.reshape(-1).to(torch.float64)
        z = torch.exp(1j * flat)
        means.append(float(torch.angle(z.mean())))
        resultants.append(float(z.abs().mean()))
        sizes.append(int(flat.numel()))
    k = len(angles_groups)
    if k < 2 or min(sizes) < 2:
        return float("nan")
    r_bar = float(np.average(resultants, weights=sizes))
    if r_bar <= 1e-6:
        return float("nan")
    component = 1.0 + 3.0 / (8.0 * r_bar**2)
    numerator = 2.0 * component * (sum(size * resultant**2 for size, resultant in zip(sizes, resultants, strict=True)) - r_bar**2 * sum(sizes))
    denominator = (k - 1) - component * (sum(size * resultant**2 for size, resultant in zip(sizes, resultants, strict=True)) - r_bar**2 * sum(sizes)) / max(sum(sizes) - k, 1)
    if denominator <= 0:
        return float("nan")
    f_stat = (numerator / (k - 1)) / (denominator / (sum(sizes) - k))
    return float(1.0 - scipy_stats.f.cdf(f_stat, k - 1, sum(sizes) - k))
