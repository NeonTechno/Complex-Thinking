"""Command-line interface for reproducible pilot runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from complex_thinking.experiment import run_one


def run_command(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for model_name in ("real", "complex"):
            row = run_one(
                model_name=model_name,
                seed=seed,
                epochs=args.epochs,
                width=args.width,
                learning_rate=args.learning_rate,
                train_noise=args.train_noise,
                test_noise=args.test_noise,
                n_samples=args.samples,
            )
            rows.append(row)
            print(
                f"{model_name:7s} seed={seed:3d} "
                f"accuracy={row['accuracy']:.4f} nll={row['nll']:.4f} "
                f"ece={row['ece']:.4f} params={row['parameters']}"
            )

    fields = list(rows[0].keys())
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    config = {key: value for key, value in vars(args).items() if key != "func"}
    summary = {"config": config, "models": {}}
    for name in ("real", "complex"):
        model_rows = [row for row in rows if row["model"] == name]
        summary["models"][name] = {}
        for metric in ("accuracy", "nll", "ece", "parameters", "training_seconds"):
            values = [float(row[metric]) for row in model_rows]
            summary["models"][name][metric] = {
                "mean": mean(values),
                "std": stdev(values) if len(values) > 1 else 0.0,
            }

    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    print(f"\\nSaved results to {output.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="complex-thinking")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run the real-vs-complex pilot benchmark")
    run.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    run.add_argument("--epochs", type=int, default=50)
    run.add_argument("--width", type=int, default=32)
    run.add_argument("--learning-rate", type=float, default=1e-3)
    run.add_argument("--train-noise", type=float, default=0.15)
    run.add_argument("--test-noise", type=float, default=0.35)
    run.add_argument("--samples", type=int, default=2400)
    run.add_argument("--output", default="results/pilot")
    run.set_defaults(func=run_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
