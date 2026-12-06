"""Experiment H ablations - input-level phase ablations under noise geometry.

Runs the H1 protocol (train once, evaluate under energy-matched noise) with
the phase-ablation and encoding-ablation model variants:

  complex_input_zero_phase    magnitude-only input (phase zeroed at input)
  complex_input_random_phase  per-sample random phase at input
  complex_input_shuffle_phase phase shuffled across the batch at input
  complex_input_magnitude     magnitude-only input encoding
  real_polar_phase_only       real model on (cos theta, sin theta) only
  real_polar_magnitude_only   real model on log r only

compared against complex_phase, complex and real_matched. Any difference
between a phase-ablated variant and its parent is attributable to the phase
information, not to complex arithmetic, since architecture and budget are
held fixed.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.experiment_h.radial_angular_noise import run_h1

ABLATION_MODELS = [
    "complex",
    "complex_phase",
    "real_matched",
    "complex_input_zero_phase",
    "complex_input_random_phase",
    "complex_input_shuffle_phase",
    "complex_input_magnitude",
    "real_polar_phase_only",
    "real_polar_magnitude_only",
]


def run_ablations(args: argparse.Namespace) -> None:
    args.models = ",".join(ABLATION_MODELS)
    run_h1(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="two_moons,spiral")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-noise", type=float, default=0.15)
    parser.add_argument("--n-samples", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--run-id", default="H1-ablations-20seed")
    run_ablations(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
