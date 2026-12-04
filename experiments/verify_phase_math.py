"""Numerical verification of the phase-geometry mathematics.

Verifies, on sampled points, every analytic claim made in
``docs/PHASE_GEOMETRY.md`` and the ``transforms`` module docstring:

  1. Rotation z -> exp(i a) z: |z| invariant, arg shifts by exactly a.
  2. Uniform scaling z -> s z: arg invariant, |z| scaled by s.
  3. Reflection z -> conj(z): arg -> -arg.
  4. Feature permutation z -> i conj(z): arg -> pi/2 - arg.
  5. Anisotropic scaling: arg -> atan2(sy sin t, sx cos t) (exact formula).
  6. Translation: arg(z + t) != arg(z) + const (nonlinear phase distortion).
  7. Phase readout equivariance of a zero-bias complex layer:
     arg(W exp(i a) z) - arg(W z) = a.

Writes results to results/analysis/phase_math_verification.json and prints a
human-readable table. Every number is computed, not asserted from theory.
"""

import json
import math
import sys
from pathlib import Path

import torch

from complex_thinking.models import ComplexLinear
from complex_thinking.transforms import (
    permute_features,
    reflect_x,
    rotate,
    scale_anisotropic,
    scale_uniform,
    translate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def phases(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(x[:, 1], x[:, 0])


def mags(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :2] ** 2).sum(dim=1).sqrt()


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def max_abs(a: torch.Tensor) -> float:
    return float(a.abs().max())


def main() -> int:
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 2, generator=generator) * 1.5
    x = x[mags(x) > 0.1]
    results: dict[str, dict] = {}

    for degrees in (30.0, 90.0, 137.0, 180.0, 270.0):
        rotated = rotate(x, degrees)
        results[f"rotation_{degrees:g}deg"] = {
            "max_magnitude_error": max_abs(mags(rotated) - mags(x)),
            "max_phase_shift_error": max_abs(
                wrap(phases(rotated) - phases(x) - math.radians(degrees))
            ),
        }

    for factor in (0.4, 2.5):
        scaled = scale_uniform(x, factor)
        results[f"uniform_scale_{factor:g}"] = {
            "max_phase_error": max_abs(wrap(phases(scaled) - phases(x))),
            "max_magnitude_ratio_error": max_abs(mags(scaled) / mags(x) - factor),
        }

    reflected = reflect_x(x)
    results["reflection_x"] = {
        "max_phase_error": max_abs(wrap(phases(reflected) + phases(x))),
        "max_magnitude_error": max_abs(mags(reflected) - mags(x)),
    }

    permuted = permute_features(x)
    expected = math.pi / 2 - phases(x)
    results["feature_permutation"] = {
        "max_phase_error": max_abs(wrap(phases(permuted) - expected)),
        "max_magnitude_error": max_abs(mags(permuted) - mags(x)),
    }

    sx, sy = 1.5, 0.7
    aniso = scale_anisotropic(x, sx, sy)
    theta = phases(x)
    expected_phase = torch.atan2(sy * torch.sin(theta), sx * torch.cos(theta))
    results["anisotropic_scale_sx1.5_sy0.7"] = {
        "max_phase_formula_error": max_abs(wrap(phases(aniso) - expected_phase)),
        "mean_abs_phase_distortion": float(wrap(phases(aniso) - theta).abs().mean()),
    }

    for t in ((0.1, 0.1), (1.0, 0.5)):
        shifted = translate(x, *t)
        delta = wrap(phases(shifted) - phases(x))
        results[f"translation_{t[0]:g}_{t[1]:g}"] = {
            "phase_shift_std": float(delta.std()),
            "max_deviation_from_constant_shift": max_abs(delta - delta.mean()),
            "interpretation": "nonzero std proves arg(z+t) is not a constant phase shift",
        }

    torch.manual_seed(1)
    layer = ComplexLinear(1, 4)
    with torch.no_grad():
        layer.bias_real.zero_()
        layer.bias_imag.zero_()
    z = torch.polar(mags(x), phases(x)).to(torch.cfloat).unsqueeze(-1)
    for degrees in (37.0, 123.0):
        alpha = math.radians(degrees)
        with torch.no_grad():
            w_z = layer(z)
            w_rot_z = layer(z * torch.exp(torch.tensor(complex(0, alpha))))
        shift = wrap(torch.angle(w_rot_z) - torch.angle(w_z))
        results[f"zero_bias_layer_equivariance_{degrees:g}deg"] = {
            "max_phase_shift_error": max_abs(wrap(shift - alpha)),
        }

    results["summary"] = {
        "n_points": int(x.shape[0]),
        "all_rotation_magnitude_errors_below_1e-4": all(
            results[key]["max_magnitude_error"] < 1e-4
            for key in list(results)
            if key.startswith("rotation_")
        ),
    }

    for key, value in results.items():
        if key == "summary":
            continue
        print(key)
        for name, number in value.items():
            if isinstance(number, float):
                print(f"  {name}: {number:.3e}")
            else:
                print(f"  {name}: {number}")

    output = REPO_ROOT / "results" / "analysis" / "phase_math_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWritten to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
