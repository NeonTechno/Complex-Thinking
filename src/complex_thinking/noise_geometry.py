"""Noise geometry: energy-matched radial / angular / combined / Cartesian noise.

Observations are treated as complex numbers z = r * exp(i theta) with
r = |z| and theta = arg z. Four perturbation families are provided, all
calibrated to the same perturbation-to-signal energy ratio

    rho = E[|dz|^2] / E[|z|^2]

so that comparisons between noise types are meaningful:

- radial:    z' = max(r + eps_r, 0) * exp(i theta), eps_r ~ N(0, s_r^2)
             E[|dz|^2] = s_r^2            =>  s_r = sqrt(rho * E[r^2])
             (magnitudes are clamped at zero: a physically realised radial
             perturbation cannot push a point through the origin, which
             would flip its phase by pi)
- angular:   z' = r * exp(i (theta + eps_t)),   eps_t ~ N(0, s_t^2)
             E[|dz|^2] = 2 E[r^2] (1 - exp(-s_t^2 / 2))
                                          =>  s_t^2 = -2 ln(1 - rho / 2)
             (exact for Gaussian eps_t; requires rho < 2)
- combined:  half of the energy budget in each component
- cartesian: z' = z + eps_x + i eps_y,          eps ~ N(0, s^2) each
             E[|dz|^2] = 2 s^2            =>  s = sqrt(rho * E[r^2] / 2)

The exact angular calibration matters at high noise: the small-angle
approximation |dz|^2 ~ r^2 eps^2 underestimates the perturbation energy once
s_t approaches 1 radian.
"""

import math

import torch

from complex_thinking.models import complex_to_features

NOISE_TYPES = ("radial", "angular", "combined", "cartesian")
NOISE_LEVELS: dict[str, float] = {
    "very_low": 0.01,
    "moderate": 0.1,
    "high": 0.5,
    "extreme": 1.0,
}
NOISE_LEVEL_ORDER = ("clean", "very_low", "moderate", "high", "extreme")


def to_complex(x: torch.Tensor) -> torch.Tensor:
    """Interpret a [batch, >=2] real tensor's first two columns as z = x + i y."""
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Expected a tensor of shape [batch, >=2].")
    return torch.complex(x[:, 0], x[:, 1])


def from_complex(z: torch.Tensor) -> torch.Tensor:
    """Return a [batch, 2] real tensor (real, imag) from a complex batch."""
    return torch.stack((z.real, z.imag), dim=-1)


def angular_sigma(energy_ratio: float) -> float:
    """Gaussian angular std achieving the requested energy ratio (exact formula)."""
    if not 0.0 <= energy_ratio < 2.0:
        raise ValueError("angular energy ratio must lie in [0, 2).")
    return math.sqrt(-2.0 * math.log(1.0 - energy_ratio / 2.0))


def calibrate_noise(
    z: torch.Tensor, noise_type: str, energy_ratio: float
) -> dict[str, float]:
    """Return the sigma parameters realising `energy_ratio` for the given data."""
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unknown noise type: {noise_type}")
    signal_energy = float((z.abs() ** 2).mean())
    if signal_energy <= 0:
        raise ValueError("Signal energy is zero; noise cannot be calibrated.")
    budget = energy_ratio * signal_energy
    if noise_type == "radial":
        return {"sigma_r": math.sqrt(budget), "sigma_theta": 0.0}
    if noise_type == "angular":
        return {"sigma_r": 0.0, "sigma_theta": angular_sigma(energy_ratio)}
    if noise_type == "combined":
        half = energy_ratio / 2.0
        return {"sigma_r": math.sqrt(half * signal_energy), "sigma_theta": angular_sigma(half)}
    return {"sigma_xy": math.sqrt(budget / 2.0), "sigma_r": 0.0, "sigma_theta": 0.0}


def _construct(
    z: torch.Tensor,
    noise_type: str,
    params: dict[str, float],
    unit: dict[str, torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Build the perturbed batch for a given scale on the calibrated sigmas."""
    magnitude = z.abs()
    angle = torch.angle(z)
    if noise_type == "cartesian":
        eps_x = unit["eps_x"] * params["sigma_xy"] * scale
        eps_y = unit["eps_y"] * params["sigma_xy"] * scale
        return z + torch.complex(eps_x, eps_y)
    if noise_type == "radial":
        new_magnitude = (magnitude + unit["eps_r"] * params["sigma_r"] * scale).clamp(min=0.0)
        return new_magnitude * torch.exp(1j * angle)
    if noise_type == "angular":
        new_angle = angle + unit["eps_t"] * params["sigma_theta"] * scale
        return magnitude * torch.exp(1j * new_angle)
    new_magnitude = (magnitude + unit["eps_r"] * params["sigma_r"] * scale).clamp(min=0.0)
    new_angle = angle + unit["eps_t"] * params["sigma_theta"] * scale
    return new_magnitude * torch.exp(1j * new_angle)


def apply_noise(
    z: torch.Tensor,
    noise_type: str,
    energy_ratio: float,
    generator: torch.Generator | None = None,
    calibrate: bool = True,
) -> torch.Tensor:
    """Perturb a complex batch with the requested noise family at matched energy.

    The unit noise draws are sampled once; a scalar multiplier on the
    calibrated sigmas is then found by bisection so that the realised
    perturbation-to-signal energy ratio equals the requested one. The closed
    forms in ``calibrate_noise`` are exact for angular and Cartesian noise
    but overshoot for radial and combined noise, where magnitude clamping at
    zero discards part of the perturbation energy; the bisection corrects
    all families to the same realised energy, which is what makes the four
    families comparable.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unknown noise type: {noise_type}")
    if energy_ratio <= 0:
        return z.clone()
    params = calibrate_noise(z, noise_type, energy_ratio)
    dtype = z.real.dtype
    unit: dict[str, torch.Tensor] = {}
    if noise_type in ("radial", "combined"):
        unit["eps_r"] = torch.randn(z.shape, generator=generator, dtype=dtype, device=z.device)
    if noise_type in ("angular", "combined"):
        unit["eps_t"] = torch.randn(z.shape, generator=generator, dtype=dtype, device=z.device)
    if noise_type == "cartesian":
        unit["eps_x"] = torch.randn(z.shape, generator=generator, dtype=dtype, device=z.device)
        unit["eps_y"] = torch.randn(z.shape, generator=generator, dtype=dtype, device=z.device)
    scale = 1.0
    if calibrate and energy_ratio > 0:
        signal_energy = float((z.abs() ** 2).mean())
        target = energy_ratio * signal_energy

        def realised(candidate: float) -> float:
            noisy = _construct(z, noise_type, params, unit, candidate)
            return float(((noisy - z).abs() ** 2).mean())

        lower, upper = 0.0, 4.0
        for _ in range(60):
            scale = 0.5 * (lower + upper)
            if realised(scale) < target:
                lower = scale
            else:
                upper = scale
        scale = 0.5 * (lower + upper)
    return _construct(z, noise_type, params, unit, scale)


def perturb_features(
    x: torch.Tensor, noise_type: str, energy_ratio: float, seed: int
) -> torch.Tensor:
    """Apply complex-domain noise to a real [batch, >=2] tensor (first two columns)."""
    z = to_complex(x)
    generator = torch.Generator().manual_seed(seed + 40_000)
    z_noisy = apply_noise(z, noise_type, energy_ratio, generator=generator)
    if x.shape[1] == 2:
        return from_complex(z_noisy)
    out = x.clone()
    out[:, :2] = from_complex(z_noisy)
    return out


def representation_distortion(
    z_clean: torch.Tensor, z_noisy: torch.Tensor, encoding: str
) -> float:
    """Relative feature distortion D = E[|f(z') - f(z)|^2] / E[|f(z)|^2]."""
    f_clean = complex_to_features(z_clean.to(torch.cfloat), encoding)
    f_noisy = complex_to_features(z_noisy.to(torch.cfloat), encoding)
    delta_energy = float(((f_noisy - f_clean) ** 2).sum(dim=-1).mean())
    clean_energy = float((f_clean**2).sum(dim=-1).mean())
    if clean_energy <= 1e-12:
        return float("inf") if delta_energy > 0 else 0.0
    return delta_energy / clean_energy


def geometry_statistics(z_clean: torch.Tensor, z_noisy: torch.Tensor) -> dict[str, float]:
    """Geometry statistics linking noise structure to representation damage.

    Includes the candidate predictor statistic: the ratio of magnitude-feature
    distortion to phase-feature distortion. Values above 1 mean the noise
    damages magnitude information more than phase information, which is the
    regime where phase-aware readouts are predicted to help.
    """
    r_clean = z_clean.abs()
    r_noisy = z_noisy.abs()
    theta_clean = torch.angle(z_clean)
    theta_noisy = torch.angle(z_noisy)

    radial_var = float(((r_noisy - r_clean) ** 2).mean())
    wrapped = torch.remainder(theta_noisy - theta_clean + math.pi, 2 * math.pi) - math.pi
    angular_var = float((wrapped**2).mean())
    radial_signal = float((r_clean**2).mean())

    signal_energy = float((z_clean.abs() ** 2).mean())
    noise_energy = float(((z_noisy - z_clean).abs() ** 2).mean())
    measured_energy_ratio = noise_energy / max(signal_energy, 1e-12)
    origin_crossing_rate = float((z_noisy.abs() == 0).float().mean())

    phase_stability = float(torch.exp(1j * wrapped).mean().abs())
    magnitude_signal = float(r_clean.mean())
    magnitude_cv = float((r_noisy - r_clean).std() / max(magnitude_signal, 1e-12))

    d_cartesian = representation_distortion(z_clean, z_noisy, "cartesian")
    d_magnitude = representation_distortion(z_clean, z_noisy, "magnitude")
    d_phase = representation_distortion(z_clean, z_noisy, "phase")
    d_polar_cossin = representation_distortion(z_clean, z_noisy, "polar_cossin")

    return {
        "radial_noise_var": radial_var,
        "angular_noise_var": angular_var,
        "noise_energy_ratio": measured_energy_ratio,
        "snr": 1.0 / max(measured_energy_ratio, 1e-12),
        "origin_crossing_rate": origin_crossing_rate,
        "radial_to_signal": radial_var / max(radial_signal, 1e-12),
        "angular_to_signal": angular_var / max(radial_signal, 1e-12),
        "angular_radial_ratio": angular_var / max(radial_var, 1e-12),
        "phase_stability": phase_stability,
        "magnitude_cv": magnitude_cv,
        "distortion_cartesian": d_cartesian,
        "distortion_magnitude": d_magnitude,
        "distortion_phase": d_phase,
        "distortion_polar_cossin": d_polar_cossin,
        "predictor_magnitude_over_phase": d_magnitude / max(d_phase, 1e-12),
        "predictor_phase_over_cartesian": d_phase / max(d_cartesian, 1e-12),
    }


__all__ = [
    "NOISE_LEVELS",
    "NOISE_LEVEL_ORDER",
    "NOISE_TYPES",
    "angular_sigma",
    "apply_noise",
    "calibrate_noise",
    "from_complex",
    "geometry_statistics",
    "perturb_features",
    "representation_distortion",
    "to_complex",
]
