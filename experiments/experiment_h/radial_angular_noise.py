"""Experiment H1 - radial versus angular noise for phase-aware models.

Each model is trained once per (dataset, seed) on the standard training set
(cartesian train noise 0.15, the frozen Experiment F protocol) and then
evaluated on 17 test conditions: clean plus {radial, angular, combined,
cartesian} x {very_low, moderate, high, extreme}, all calibrated to the same
perturbation-to-signal energy ratio rho = E[|dz|^2] / E[|z|^2].

For every (dataset, seed, noise_type, level) the geometry statistics of the
perturbed test set are recorded alongside the model metrics, so Experiment
H2 can join performance deltas to noise geometry without rerunning anything.
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from complex_thinking.analysis import aggregate
from complex_thinking.data import get_dataset
from complex_thinking.experiment import (
    MODEL_PRESETS,
    RunConfig,
    build_model,
    set_seed,
    train_model,
)
from complex_thinking.metrics import classification_metrics
from complex_thinking.models import count_parameters
from complex_thinking.noise_geometry import (
    NOISE_LEVELS,
    NOISE_LEVEL_ORDER,
    NOISE_TYPES,
    apply_noise,
    geometry_statistics,
    to_complex,
)
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json

REPO_ROOT = Path(__file__).resolve().parents[2]

H1_MODELS = [
    "real",
    "real_matched",
    "complex",
    "complex_phase_only",
    "complex_no_phase",
    "complex_phase",
    "real_polar",
    "real_polar_matched",
]

METRIC_FIELDS = [
    "accuracy",
    "nll",
    "ece",
    "brier",
    "aurc",
    "sel_acc_80",
    "mean_confidence",
    "mean_entropy",
]


def evaluate_conditions(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Evaluate on clean plus all noise conditions; return (metric rows, geometry rows)."""
    model.eval()
    metric_rows: list[dict] = []
    geometry_rows: list[dict] = []
    z_clean = to_complex(x_test)
    conditions = [("clean", "clean", 0.0)] + [
        (noise_type, level, NOISE_LEVELS[level])
        for noise_type in NOISE_TYPES
        for level in NOISE_LEVELS
    ]
    with torch.no_grad():
        for noise_type, level, energy_ratio in conditions:
            if noise_type == "clean":
                x_eval = x_test
                z_noisy = z_clean
            else:
                generator = torch.Generator().manual_seed(seed + 40_000)
                z_noisy = apply_noise(z_clean, noise_type, energy_ratio, generator=generator)
                x_eval = torch.stack((z_noisy.real, z_noisy.imag), dim=-1)
            logits = model(x_eval)
            metrics = classification_metrics(logits, y_test)
            metric_rows.append(
                {
                    "noise_type": noise_type,
                    "noise_level": level,
                    "energy_ratio": energy_ratio,
                    **metrics,
                }
            )
            if noise_type != "clean":
                geometry_rows.append(
                    {
                        "noise_type": noise_type,
                        "noise_level": level,
                        "energy_ratio_target": energy_ratio,
                        **geometry_statistics(z_clean, z_noisy),
                    }
                )
    return metric_rows, geometry_rows


def run_job(payload: dict) -> dict:
    """Train all models for one (dataset, seed); evaluate on all conditions."""
    torch.set_num_threads(1)
    seed = payload["seed"]
    dataset = payload["dataset"]
    models = payload["models"]
    config = RunConfig(
        epochs=payload["epochs"],
        width=payload["width"],
        depth=payload["depth"],
        learning_rate=payload["learning_rate"],
        train_noise=payload["train_noise"],
        test_noise=0.0,
        n_samples=payload["n_samples"],
    )
    set_seed(seed)
    x_train, y_train, x_test, y_test = get_dataset(dataset, seed, **config.dataset_kwargs())
    metric_rows: list[dict] = []
    geometry_rows: list[dict] = []
    for model_name in models:
        set_seed(seed)
        model = build_model(model_name, config, in_features=x_train.shape[1])
        parameter_count = count_parameters(model)
        training_seconds = train_model(
            model,
            x_train,
            y_train,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            batch_size=config.batch_size,
        )
        rows, geometry = evaluate_conditions(model, x_test, y_test, seed)
        for row in rows:
            metric_rows.append(
                {
                    "dataset": dataset,
                    "model": model_name,
                    "seed": seed,
                    "parameters": parameter_count,
                    "training_seconds": round(training_seconds, 4),
                    **row,
                }
            )
        if model_name == "complex_phase":
            for row in geometry:
                geometry_rows.append({"dataset": dataset, "seed": seed, **row})
    return {"metric_rows": metric_rows, "geometry_rows": geometry_rows}


def run_h1(args: argparse.Namespace) -> Path:
    models = args.models.split(",") if isinstance(args.models, str) else list(args.models)
    datasets = args.datasets.split(",") if isinstance(args.datasets, str) else list(args.datasets)
    for model in models:
        if model not in MODEL_PRESETS:
            raise SystemExit(f"Unknown model: {model}. Choose from {sorted(MODEL_PRESETS)}.")
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    output = prepare_output_dir(REPO_ROOT / "results" / "runs", args.run_id)
    save_json(
        output / "config.json",
        {
            "experiment": "H1_radial_angular_noise",
            "models": models,
            "datasets": datasets,
            "seeds": seeds,
            "noise_types": list(NOISE_TYPES),
            "noise_levels": NOISE_LEVELS,
            "train_noise": args.train_noise,
            "epochs": args.epochs,
            "width": args.width,
            "depth": args.depth,
            "learning_rate": args.learning_rate,
            "n_samples": args.n_samples,
            "environment": environment_metadata(),
        },
    )
    jobs = [
        {
            "dataset": dataset,
            "seed": seed,
            "models": models,
            "epochs": args.epochs,
            "width": args.width,
            "depth": args.depth,
            "learning_rate": args.learning_rate,
            "train_noise": args.train_noise,
            "n_samples": args.n_samples,
        }
        for dataset in datasets
        for seed in seeds
    ]
    metric_fieldnames = [
        "dataset",
        "model",
        "seed",
        "noise_type",
        "noise_level",
        "energy_ratio",
        "parameters",
        "training_seconds",
        *METRIC_FIELDS,
    ]
    geometry_fieldnames = None
    started = time.perf_counter()
    with (
        (output / "metrics.csv").open("w", encoding="utf-8", newline="") as metric_handle,
        (output / "geometry_statistics.csv").open("w", encoding="utf-8", newline="") as geo_handle,
    ):
        metric_writer = csv.DictWriter(
            metric_handle, fieldnames=metric_fieldnames, extrasaction="ignore"
        )
        metric_writer.writeheader()
        geometry_writer = None
        completed = 0
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for result in pool.map(run_job, jobs):
                    for row in result["metric_rows"]:
                        metric_writer.writerow(row)
                    if result["geometry_rows"]:
                        if geometry_writer is None:
                            geometry_fieldnames = list(result["geometry_rows"][0].keys())
                            geometry_writer = csv.DictWriter(geo_handle, fieldnames=geometry_fieldnames)
                            geometry_writer.writeheader()
                        geometry_writer.writerows(result["geometry_rows"])
                    completed += 1
                    print(
                        f"[H1] job {completed}/{len(jobs)} done ({time.perf_counter() - started:.0f}s)",
                        flush=True,
                    )
        else:
            for job in jobs:
                result = run_job(job)
                for row in result["metric_rows"]:
                    metric_writer.writerow(row)
                if result["geometry_rows"]:
                    if geometry_writer is None:
                        geometry_fieldnames = list(result["geometry_rows"][0].keys())
                        geometry_writer = csv.DictWriter(geo_handle, fieldnames=geometry_fieldnames)
                        geometry_writer.writeheader()
                    geometry_writer.writerows(result["geometry_rows"])
                completed += 1
                print(f"[H1] job {completed}/{len(jobs)} done", flush=True)

    with (output / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summaries = aggregate(
        rows,
        group_keys=["dataset", "model", "noise_type", "noise_level"],
        metrics=METRIC_FIELDS,
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        if summaries:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    print(f"[H1] results written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(H1_MODELS))
    parser.add_argument("--datasets", default="two_moons,circles,spiral")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-noise", type=float, default=0.15)
    parser.add_argument("--n-samples", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_h1(args)


if __name__ == "__main__":
    sys.exit(main())
