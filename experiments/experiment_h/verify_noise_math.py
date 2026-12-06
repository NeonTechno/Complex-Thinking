"""Numerical verification of the mathematical claims made in Experiment H.

Every claim that the research report states as a mathematical identity or a
calibration property is checked here numerically, with tolerances. The
script prints a pass/fail table and writes a JSON record.

Claims verified:

C1  Radial noise preserves the phase of every point exactly.
C2  Angular noise preserves the magnitude of every point exactly.
C3  The energy-ratio calibration achieves the requested
    rho = E[|dz|^2]/E[|z|^2] within sampling tolerance for all four noise
    families and all four levels.
C4  The exact angular sigma formula sigma^2 = -2 ln(1 - rho/2) reproduces
    E[|dz|^2]/E[r^2] = 2 (1 - exp(-sigma^2/2)) to first order in sampling
    error.
C5  wrap_to_pi maps onto the principal branch [-pi, pi).
C6  Circular variance V = 1 - R and circular std sqrt(-2 log R) are
    consistent (std = 0 iff R = 1; large std when phases are spread).
C7  First-order phase response to cartesian noise:
    dtheta ~= Im(conj(z) * dz) / |z|^2, with relative error vanishing as
    the noise level decreases (the 1/r amplification law).
C8  Under pure angular noise the magnitude feature log1p(|z|) has exactly
    zero distortion, while the phase features have positive distortion.
C9  apply_pairing realizes the requested pairing as a feature permutation
    and preserves the feature multiset.
C10 count_parameters(LearnedPairingMLP) equals the projection parameters
    plus the inner ComplexMLP parameters.
"""

import json
import math
import sys
from pathlib import Path

import torch

from complex_thinking.circular import circular_std, circular_variance, wrap_to_pi
from complex_thinking.models import ComplexMLP, LearnedPairingMLP, count_parameters
from complex_thinking.noise_geometry import (
    NOISE_LEVELS,
    NOISE_TYPES,
    angular_sigma,
    apply_noise,
    geometry_statistics,
    representation_distortion,
)
from complex_thinking.pairing import apply_pairing, pairing_indices

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_z(n: int = 200_000, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    magnitude = torch.rand(n, generator=generator) * 2.0 + 0.5
    angle = torch.rand(n, generator=generator) * 2 * math.pi
    return magnitude * torch.exp(1j * angle)


def check_c1() -> dict:
    z = _sample_z()
    noisy = apply_noise(z, "radial", 0.5, generator=torch.Generator().manual_seed(1))
    nonzero = noisy.abs() > 0
    delta = wrap_to_pi(torch.angle(noisy) - torch.angle(z))
    max_delta = float(delta[nonzero].abs().max())
    crossing_rate = float((~nonzero).float().mean())
    return {
        "max_phase_deviation_surviving_points": max_delta,
        "origin_crossing_rate": crossing_rate,
        "pass": max_delta < 1e-5,
    }


def check_c2() -> dict:
    z = _sample_z()
    noisy = apply_noise(z, "angular", 0.5, generator=torch.Generator().manual_seed(1))
    max_delta = float((noisy.abs() - z.abs()).abs().max())
    return {"max_magnitude_deviation": max_delta, "pass": max_delta < 1e-5}


def check_c3() -> dict:
    z = _sample_z()
    failures = {}
    for noise_type in NOISE_TYPES:
        for level, rho in NOISE_LEVELS.items():
            noisy = apply_noise(z, noise_type, rho, generator=torch.Generator().manual_seed(2))
            achieved = float(((noisy - z).abs() ** 2).mean() / (z.abs() ** 2).mean())
            failures[f"{noise_type}_{level}"] = abs(achieved - rho)
    return {
        "max_calibration_error": max(failures.values()),
        "pass": max(failures.values()) < 0.01,
        "detail": failures,
    }


def check_c4() -> dict:
    z = _sample_z()
    worst = 0.0
    for rho in (0.05, 0.2, 0.5, 0.9):
        sigma = angular_sigma(rho)
        generator = torch.Generator().manual_seed(3)
        eps = torch.randn(z.shape[0], generator=generator) * sigma
        noisy = z * torch.exp(1j * eps)
        achieved = float(((noisy - z).abs() ** 2).mean() / (z.abs() ** 2).mean())
        predicted = 2.0 * (1.0 - math.exp(-(sigma**2) / 2.0))
        worst = max(worst, abs(achieved - predicted))
    return {"max_formula_error": worst, "pass": worst < 0.02}


def check_c5() -> dict:
    angles = torch.tensor([-3.5, -math.pi, -0.1, 0.0, 0.1, math.pi, 3.5, 7.0, -7.0])
    wrapped = wrap_to_pi(angles)
    in_range = bool(((wrapped >= -math.pi) & (wrapped < math.pi)).all())
    twice_wrapped_equal = bool(
        torch.allclose(wrap_to_pi(wrap_to_pi(angles)), wrapped, atol=1e-12)
    )
    return {"in_principal_branch": in_range, "idempotent": twice_wrapped_equal, "pass": in_range and twice_wrapped_equal}


def check_c6() -> dict:
    sigma = 0.05
    concentrated = torch.randn(100_000) * sigma
    uniform = torch.rand(100_000) * 2 * math.pi - math.pi
    v_conc = float(circular_variance(concentrated))
    v_unif = float(circular_variance(uniform))
    std_conc = float(circular_std(concentrated))
    identity_error = abs(std_conc - sigma)
    return {
        "circular_variance_concentrated": v_conc,
        "circular_variance_uniform": v_unif,
        "circular_std_concentrated": std_conc,
        "wrapped_normal_identity_error": identity_error,
        "pass": v_conc < 0.05 and v_unif > 0.9 and identity_error < 0.02,
    }


def check_c7() -> dict:
    z = _sample_z()
    relative_errors = []
    for sigma in (0.05, 0.01, 0.002):
        generator = torch.Generator().manual_seed(4)
        dz = (torch.randn(z.shape[0], generator=generator) + 1j * torch.randn(z.shape[0], generator=generator)) * (sigma / math.sqrt(2))
        z_noisy = z + dz
        actual = wrap_to_pi(torch.angle(z_noisy) - torch.angle(z))
        predicted = (torch.conj(z) * dz).imag / (z.abs() ** 2)
        error = float((actual - predicted).norm() / actual.norm())
        relative_errors.append(error)
    decreasing = all(a > b for a, b in zip(relative_errors, relative_errors[1:]))
    return {"relative_errors": relative_errors, "decreasing": decreasing, "pass": decreasing and relative_errors[-1] < 0.05}


def check_c8() -> dict:
    z = _sample_z()
    noisy = apply_noise(z, "angular", 0.5, generator=torch.Generator().manual_seed(5))
    d_magnitude = representation_distortion(z, noisy, "magnitude")
    d_phase = representation_distortion(z, noisy, "phase")
    return {
        "magnitude_distortion": d_magnitude,
        "phase_distortion": d_phase,
        "pass": d_magnitude < 1e-12 < d_phase,
    }


def check_c9() -> dict:
    x = torch.randn(64, 8)
    indices = pairing_indices("random", 8, seed=3)
    paired = apply_pairing(x, indices)
    same_multiset = bool(
        torch.allclose(torch.sort(x, dim=1).values, torch.sort(paired, dim=1).values)
    )
    first_pairs = indices[0].tolist()
    second_pairs = indices[1].tolist()
    disjoint = set(first_pairs).isdisjoint(set(second_pairs)) and set(first_pairs) | set(second_pairs) == set(range(8))
    return {
        "multiset_preserved": same_multiset,
        "pairs_partition_features": disjoint,
        "pass": same_multiset and disjoint,
    }


def check_c10() -> dict:
    model = LearnedPairingMLP(width=8, num_classes=2, in_features=8, depth=2)
    inner = ComplexMLP(width=8, num_classes=2, in_features=8, depth=2)
    projection_params = sum(p.numel() for p in model.projection.parameters())
    total = count_parameters(model)
    expected = projection_params + count_parameters(inner)
    return {"total": total, "expected": expected, "pass": total == expected}


CHECKS = {
    "C1_radial_preserves_phase": check_c1,
    "C2_angular_preserves_magnitude": check_c2,
    "C3_energy_calibration": check_c3,
    "C4_angular_sigma_formula": check_c4,
    "C5_wrap_principal_branch": check_c5,
    "C6_circular_variance_identity": check_c6,
    "C7_cartesian_phase_amplification": check_c7,
    "C8_magnitude_feature_angular_invariance": check_c8,
    "C9_pairing_is_permutation": check_c9,
    "C10_learned_pairing_parameter_count": check_c10,
}


def main() -> int:
    torch.set_num_threads(1)
    results = {name: check() for name, check in CHECKS.items()}
    all_pass = all(result["pass"] for result in results.values())
    for name, result in results.items():
        status = "PASS" if result["pass"] else "FAIL"
        print(f"[{status}] {name}")
    out_path = REPO_ROOT / "results" / "experiment_h" / "noise_math_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"written to {out_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
