"""Command-line interface for reproducible experiments."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

from complex_thinking.analysis import aggregate, collect_rows, compare_models
from complex_thinking.experiment import (
    MODEL_PRESETS,
    RunConfig,
    run_config_once,
)
from complex_thinking.runs import (
    environment_metadata,
    prepare_output_dir,
    save_json,
)

METRICS = ("accuracy", "nll", "ece", "brier", "aurc", "sel_acc_80")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def apply_overrides(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    if args.models:
        config.models = args.models
    if args.seeds:
        config.seeds = args.seeds
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.width is not None:
        config.width = args.width
    if args.depth is not None:
        config.depth = args.depth
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.train_noise is not None:
        config.train_noise = args.train_noise
    if args.test_noise is not None:
        config.test_noise = args.test_noise
    if args.samples is not None:
        config.n_samples = args.samples
    if args.conflict_probability is not None:
        config.conflict_probability = args.conflict_probability
    if args.dataset:
        config.dataset = args.dataset
    return config


def run_command(args: argparse.Namespace) -> None:
    values: dict = {}
    if args.config:
        values = load_config(args.config)
    known = {
        "models",
        "dataset",
        "seeds",
        "epochs",
        "width",
        "depth",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "train_noise",
        "test_noise",
        "n_samples",
        "conflict_probability",
        "model_kwargs",
        "save_checkpoints",
    }
    values = {key: value for key, value in values.items() if key in known}
    if "seeds" in values:
        values["seeds"] = [int(s) for s in values["seeds"]]
    if "model_kwargs" in values:
        values["model_kwargs"] = {
            model: kwargs
            for model, kwargs in values["model_kwargs"].items()
            if model in MODEL_PRESETS
        }
    config = RunConfig(**values)
    config = apply_overrides(config, args)

    for model_name in config.models:
        if model_name not in MODEL_PRESETS:
            raise SystemExit(
                f"Unknown model '{model_name}'. Available: {sorted(MODEL_PRESETS)}"
            )

    output = prepare_output_dir(Path(args.output), args.run_id)
    rows = []
    for seed in config.seeds:
        for model_name in config.models:
            result = run_config_once(
                config, model_name, seed, return_model=config.save_checkpoints
            )
            model_object = result.pop("model_object", None)
            rows.append(result)
            print(
                f"{model_name:28s} seed={seed:3d} "
                f"accuracy={result['accuracy']:.4f} nll={result['nll']:.4f} "
                f"ece={result['ece']:.4f} params={result['parameters']}"
            )
            if config.save_checkpoints and model_object is not None:
                torch.save(model_object.state_dict(), output / f"{model_name}_seed{seed}.pt")

    fields = list(rows[0].keys())
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {"config": config.to_dict(), "models": {}}
    for name in config.models:
        model_rows = [row for row in rows if row["model"] == name]
        summary["models"][name] = {}
        for metric in METRICS + ("parameters", "training_seconds"):
            values_list = [float(row[metric]) for row in model_rows]
            mean = sum(values_list) / len(values_list)
            variance = (
                sum((v - mean) ** 2 for v in values_list) / (len(values_list) - 1)
                if len(values_list) > 1
                else 0.0
            )
            summary["models"][name][metric] = {
                "mean": mean,
                "std": variance**0.5,
            }

    save_json(output / "summary.json", summary)
    save_json(output / "config.json", config.to_dict())
    save_json(output / "environment.json", environment_metadata())
    print(f"Run {output.name} saved to {output.resolve()}")


def collect_run_dirs(paths: list[str]) -> list[Path]:
    sources: list[Path] = []
    for path in paths:
        base = Path(path)
        if base.is_dir() and (base / "metrics.csv").exists():
            sources.append(base)
        else:
            sources.extend(sorted(p for p in base.glob("**/metrics.csv")))
    return sources


def compare_command(args: argparse.Namespace) -> None:
    rows = collect_rows(collect_run_dirs(args.runs))
    if not rows:
        raise SystemExit("No metrics.csv files found under the given paths.")
    metrics = args.metrics.split(",") if args.metrics else list(METRICS)
    summaries = aggregate(rows, group_keys=args.group_by.split(","), metrics=metrics)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(summaries[0].keys()))
    writer.writeheader()
    writer.writerows(summaries)


def report_command(args: argparse.Namespace) -> None:
    rows = collect_rows(collect_run_dirs(args.runs))
    if not rows:
        raise SystemExit("No metrics.csv files found under the given paths.")
    metrics = args.metrics.split(",") if args.metrics else list(METRICS)
    summaries = aggregate(rows, ["model"], metrics)
    lines = ["# Experiment report", ""]
    lines.append(f"Rows analysed: {len(rows)}")
    lines.append("")
    lines.append("| model | n | " + " | ".join(f"{m} (mean±std)" for m in metrics) + " |")
    lines.append("|" + "---|" * (len(metrics) + 2))
    for entry in summaries:
        cells = [str(entry["model"]), str(entry["n_seeds"])]
        for metric in metrics:
            cells.append(
                f"{entry[f'{metric}_mean']:.4f} ± {entry[f'{metric}_std']:.4f}"
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    if len(summaries) >= 2 and args.baseline and args.treatment:
        comparison = compare_models(rows, args.treatment, args.baseline, metrics)
        lines.append(f"## Paired comparison: {args.treatment} vs {args.baseline}")
        lines.append("")
        for metric, result in comparison.items():
            if metric == "n_shared_seeds":
                continue
            lines.append(
                f"- **{metric}**: Δ={result['mean_diff']:.4f} "
                f"± {result['ci95_half_width']:.4f} (95% CI), "
                f"permutation p={result['p_value']:.4f}"
            )
    report = "\n".join(lines) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        print(f"Report written to {output.resolve()}")
    else:
        print(report)


def list_command(args: argparse.Namespace) -> None:
    base = Path(args.path)
    if not base.exists():
        raise SystemExit(f"Path does not exist: {base}")
    for config_path in sorted(base.glob("*/config.json")):
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        print(
            f"{config_path.parent.name}  models={','.join(config.get('models', []))} "
            f"dataset={config.get('dataset')} seeds={len(config.get('seeds', []))}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="complex-thinking")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run a controlled experiment")
    run.add_argument("--models", nargs="+", default=None)
    run.add_argument("--config", type=str, default=None, help="JSON config file")
    run.add_argument("--seeds", nargs="+", type=int, default=None)
    run.add_argument("--epochs", type=int, default=None)
    run.add_argument("--width", type=int, default=None)
    run.add_argument("--depth", type=int, default=None)
    run.add_argument("--learning-rate", type=float, default=None)
    run.add_argument("--weight-decay", type=float, default=None)
    run.add_argument("--batch-size", type=int, default=None)
    run.add_argument("--train-noise", type=float, default=None)
    run.add_argument("--test-noise", type=float, default=None)
    run.add_argument("--samples", type=int, default=None)
    run.add_argument("--conflict-probability", type=float, default=None)
    run.add_argument("--dataset", type=str, default=None)
    run.add_argument("--output", default="results/runs")
    run.add_argument("--run-id", type=str, default=None)
    run.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    run.set_defaults(func=run_command)

    compare = subparsers.add_parser("compare", help="aggregate metrics across runs")
    compare.add_argument("runs", nargs="+")
    compare.add_argument("--group-by", default="model")
    compare.add_argument("--metrics", default=None)
    compare.set_defaults(func=compare_command)

    report = subparsers.add_parser("report", help="generate a Markdown report")
    report.add_argument("runs", nargs="+")
    report.add_argument("--metrics", default=None)
    report.add_argument("--baseline", default=None)
    report.add_argument("--treatment", default=None)
    report.add_argument("--output", default=None)
    report.set_defaults(func=report_command)

    listing = subparsers.add_parser("list", help="list recorded runs")
    listing.add_argument("--path", default="results/runs")
    listing.set_defaults(func=list_command)

    from complex_thinking.lab_cli import build_lab_parser

    build_lab_parser(subparsers)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
