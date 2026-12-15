"""Experiment H orchestrator.

Subcommands run the individual experiments; each writes its own run
directory under results/runs/ and never overwrites previous results.

  h1       radial vs angular vs combined vs cartesian noise (main experiment)
  h2       noise-geometry predictor analysis over an H1 run
  h3       feature pairing in higher dimensions
  h4       real-world signal validation (UCR GunPoint)
  h5       transformation generalisation (F driver + augmentation study)
  ablations input-level phase ablations under the H1 protocol
  verify   numerical verification of the mathematical claims
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    h1 = subparsers.add_parser("h1", help="radial/angular/combined/cartesian noise")
    h1.add_argument("--datasets", default="two_moons,circles,spiral")
    h1.add_argument("--n-seeds", type=int, default=20)
    h1.add_argument("--seed-start", type=int, default=0)
    h1.add_argument("--epochs", type=int, default=100)
    h1.add_argument("--width", type=int, default=32)
    h1.add_argument("--depth", type=int, default=2)
    h1.add_argument("--learning-rate", type=float, default=1e-3)
    h1.add_argument("--train-noise", type=float, default=0.15)
    h1.add_argument("--n-samples", type=int, default=2400)
    h1.add_argument("--workers", type=int, default=5)
    h1.add_argument("--run-id", default="H1-main-20seed")

    h2 = subparsers.add_parser("h2", help="noise geometry predictor analysis")
    h2.add_argument("--h1-run-dir", required=True)
    h2.add_argument("--holdout-mode", choices=("dataset_and_level", "dataset"), default="dataset_and_level")
    h2.add_argument("--run-id", default="H2-predictor")

    h3 = subparsers.add_parser("h3", help="feature pairing in higher dimensions")
    h3.add_argument("--datasets", default="conflict,distractors")
    h3.add_argument("--n-seeds", type=int, default=20)
    h3.add_argument("--seed-start", type=int, default=0)
    h3.add_argument("--epochs", type=int, default=100)
    h3.add_argument("--workers", type=int, default=5)
    h3.add_argument("--run-id", default="H3-pairing-20seed")

    h4 = subparsers.add_parser("h4", help="real-world signals (GunPoint)")
    h4.add_argument("--n-seeds", type=int, default=20)
    h4.add_argument("--seed-start", type=int, default=0)
    h4.add_argument("--epochs", type=int, default=300)
    h4.add_argument("--width", type=int, default=16)
    h4.add_argument("--workers", type=int, default=5)
    h4.add_argument("--run-id", default="H4-gunpoint-20seed")

    h5 = subparsers.add_parser("h5", help="transformation generalisation")
    h5.add_argument("--datasets", default="two_moons,circles,spiral")
    h5.add_argument("--datasets-part-b", default="two_moons,circles,spiral")
    h5.add_argument("--n-seeds", type=int, default=20)
    h5.add_argument("--seed-start", type=int, default=0)
    h5.add_argument("--epochs", type=int, default=100)
    h5.add_argument("--workers", type=int, default=5)
    h5.add_argument("--run-id", default="H5-transforms-20seed")

    ablations = subparsers.add_parser("ablations", help="input phase ablations")
    ablations.add_argument("--datasets", default="two_moons,spiral")
    ablations.add_argument("--n-seeds", type=int, default=20)
    ablations.add_argument("--seed-start", type=int, default=0)
    ablations.add_argument("--epochs", type=int, default=100)
    ablations.add_argument("--width", type=int, default=32)
    ablations.add_argument("--depth", type=int, default=2)
    ablations.add_argument("--learning-rate", type=float, default=1e-3)
    ablations.add_argument("--train-noise", type=float, default=0.15)
    ablations.add_argument("--n-samples", type=int, default=2400)
    ablations.add_argument("--workers", type=int, default=5)
    ablations.add_argument("--run-id", default="H1-ablations-20seed")

    subparsers.add_parser("verify", help="numerical mathematical checks")
    args = parser.parse_args()

    if args.command == "h1":
        from experiments.experiment_h.radial_angular_noise import run_h1

        run_h1(args)
    elif args.command == "h2":
        from experiments.experiment_h.noise_geometry_analysis import run_h2

        run_h2(args)
    elif args.command == "h3":
        from experiments.experiment_h.feature_pairing import run_h3

        run_h3(args)
    elif args.command == "h4":
        from experiments.experiment_h.real_world_signals import run_h4

        run_h4(args)
    elif args.command == "h5":
        from experiments.experiment_h.transformation_generalisation import run_h5

        run_h5(args)
    elif args.command == "ablations":
        from experiments.experiment_h.run_ablations import run_ablations

        run_ablations(args)
    elif args.command == "verify":
        from experiments.experiment_h.verify_noise_math import main as verify_main

        raise SystemExit(verify_main())


if __name__ == "__main__":
    sys.exit(main())
