"""Experiment H5 - transformation generalisation, extended beyond Experiment F.

Part A reuses the Experiment F driver unchanged (settings unseen_rotation,
single_transforms, combined_shift, mixed_rotation) with an extended model set
that adds the explicit polar-feature real models (real_polar,
real_polar_matched), so F's generalisation findings can be re-examined under
the H1 fairness controls.

Part B trains augmentation variants: every epoch, each training point is
rotated by a fresh uniform angle in [0, 360) degrees (same epoch budget, so
the compute is matched). For circles and the two-arm spiral, rotation is
label-preserving (the class structure is rotation-symmetric); for two_moons
it is not, so rotation augmentation changes the effective training
distribution. Part B measures the resulting clean-accuracy versus
transformation-robustness trade-off and separates it from architectural
invariance. Evaluation adds a noise-plus-rotation condition (rotation by 60
degrees followed by matched-energy cartesian noise, rho = 0.1).
"""

import argparse
import csv
import json
import subprocess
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
from complex_thinking.noise_geometry import NOISE_LEVELS, apply_noise, to_complex
from complex_thinking.phase_geometry import ROTATION_GRID
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json
from complex_thinking.transforms import (
    eval_transformations,
    permute_features,
    reflect_x,
    reflect_y,
    scale_anisotropic,
    translate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

EXTENDED_MODELS = [
    "real",
    "real_matched",
    "complex",
    "complex_phase",
    "complex_phase_only",
    "complex_no_phase",
    "real_polar",
    "real_polar_matched",
    "real_group_avg",
]

AUGMENTATION_MODELS = ["real", "real_matched", "complex", "complex_phase", "real_polar"]

SINGLE_TRANSFORM_SPECS = [
    {"name": "identity", "apply": lambda x: x, "parameters": {}},
    {"name": "reflect_x", "apply": reflect_x, "parameters": {"axis": "x"}},
    {"name": "reflect_y", "apply": reflect_y, "parameters": {"axis": "y"}},
    {"name": "permute_xy", "apply": permute_features, "parameters": {"permutation": [1, 0]}},
    {
        "name": "anisotropic_sx1.5",
        "apply": lambda x: scale_anisotropic(x, 1.5, 1.0),
        "parameters": {"sx": 1.5, "sy": 1.0},
    },
    {
        "name": "anisotropic_sy1.5",
        "apply": lambda x: scale_anisotropic(x, 1.0, 1.5),
        "parameters": {"sx": 1.0, "sy": 1.5},
    },
    {
        "name": "translate_0.5_0.5",
        "apply": lambda x: translate(x, 0.5, 0.5),
        "parameters": {"tx": 0.5, "ty": 0.5},
    },
]


def rotate_each(x: torch.Tensor, degrees: torch.Tensor) -> torch.Tensor:
    """Rotate every row of a [batch, >=2] tensor by its own angle (degrees)."""
    angle = degrees.to(x.dtype) * torch.pi / 180.0
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    out = x.clone()
    out[:, 0] = cos_a * x[:, 0] - sin_a * x[:, 1]
    out[:, 1] = sin_a * x[:, 0] + cos_a * x[:, 1]
    return out


def eval_specs_part_b() -> list[dict]:
    specs = [{"name": "identity", "apply": lambda x: x, "parameters": {}}]
    specs += eval_transformations(rotation_angles=ROTATION_GRID)
    specs += SINGLE_TRANSFORM_SPECS[1:]

    def noise_plus_rotation(x: torch.Tensor) -> torch.Tensor:
        rotated = rotate_each(x, torch.full((x.shape[0],), 60.0))
        z = to_complex(rotated)
        generator = torch.Generator().manual_seed(123_456)
        noisy = apply_noise(z, "cartesian", NOISE_LEVELS["moderate"], generator=generator)
        return torch.stack((noisy.real, noisy.imag), dim=-1)

    specs.append(
        {
            "name": "rot60_plus_cartesian_0.1",
            "apply": noise_plus_rotation,
            "parameters": {"degrees": 60.0, "cartesian_rho": NOISE_LEVELS["moderate"]},
        }
    )
    return specs


def run_augmented_job(payload: dict) -> list[dict]:
    torch.set_num_threads(1)
    seed = payload["seed"]
    dataset = payload["dataset"]
    epochs = payload["epochs"]
    config = RunConfig(
        epochs=epochs,
        width=32,
        depth=2,
        learning_rate=1e-3,
        train_noise=0.15,
        test_noise=0.0,
        n_samples=2400,
    )
    set_seed(seed)
    x_train, y_train, x_test, y_test = get_dataset(dataset, seed, **config.dataset_kwargs())
    specs = eval_specs_part_b()
    rows = []
    for model_name in AUGMENTATION_MODELS:
        for augmentation in (False, True):
            set_seed(seed)
            model = build_model(model_name, config, in_features=x_train.shape[1])
            parameter_count = count_parameters(model)
            start = time.perf_counter()
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            loss_fn = torch.nn.CrossEntropyLoss()
            generator = torch.Generator().manual_seed(seed + 110_000)
            model.train()
            for _ in range(epochs):
                if augmentation:
                    angles = torch.rand(x_train.shape[0], generator=generator) * 360.0
                    x_epoch = rotate_each(x_train, angles)
                else:
                    x_epoch = x_train
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_epoch), y_train)
                loss.backward()
                optimizer.step()
            training_seconds = time.perf_counter() - start
            model.eval()
            with torch.no_grad():
                for spec in specs:
                    logits = model(spec["apply"](x_test))
                    metrics = classification_metrics(logits, y_test)
                    rows.append(
                        {
                            "dataset": dataset,
                            "model": model_name,
                            "augmented": augmentation,
                            "seed": seed,
                            "parameters": parameter_count,
                            "training_seconds": round(training_seconds, 4),
                            "transform": spec["name"],
                            "transform_parameters": json.dumps(
                                spec["parameters"], sort_keys=True
                            ),
                            **metrics,
                        }
                    )
    return rows


def run_part_b(args: argparse.Namespace, output: Path) -> None:
    datasets = args.datasets_part_b.split(",")
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    jobs = [
        {"dataset": dataset, "seed": seed, "epochs": args.epochs}
        for dataset in datasets
        for seed in seeds
    ]
    fieldnames = [
        "dataset",
        "model",
        "augmented",
        "seed",
        "transform",
        "transform_parameters",
        "parameters",
        "training_seconds",
        "accuracy",
        "nll",
        "ece",
        "brier",
        "aurc",
        "sel_acc_80",
        "mean_confidence",
        "mean_entropy",
    ]
    started = time.perf_counter()
    with (output / "metrics_augmentation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        completed = 0
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for rows in pool.map(run_augmented_job, jobs):
                    writer.writerows(rows)
                    completed += 1
                    print(
                        f"[H5b] job {completed}/{len(jobs)} done ({time.perf_counter() - started:.0f}s)",
                        flush=True,
                    )
        else:
            for job in jobs:
                writer.writerows(run_augmented_job(job))
                completed += 1
                print(f"[H5b] job {completed}/{len(jobs)} done", flush=True)
    with (output / "metrics_augmentation.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summaries = aggregate(
        rows,
        group_keys=["dataset", "model", "augmented", "transform"],
        metrics=["accuracy", "nll", "ece", "brier"],
    )
    with (output / "summary_augmentation.csv").open("w", encoding="utf-8", newline="") as handle:
        if summaries:
            csv_writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            csv_writer.writeheader()
            csv_writer.writerows(summaries)


def run_h5(args: argparse.Namespace) -> Path:
    output = prepare_output_dir(REPO_ROOT / "results" / "runs", args.run_id)
    save_json(
        output / "config.json",
        {
            "experiment": "H5_transformation_generalisation",
            "part_a": {
                "driver": "experiments/run_phase_geometry.py",
                "models": EXTENDED_MODELS,
                "settings": args.settings.split(","),
                "datasets": args.datasets.split(","),
                "n_seeds": args.n_seeds,
                "seed_start": args.seed_start,
            },
            "part_b": {
                "models": AUGMENTATION_MODELS,
                "datasets": args.datasets_part_b.split(","),
                "augmentation": "uniform random rotation per sample per epoch, [0, 360) degrees",
                "n_seeds": args.n_seeds,
                "seed_start": args.seed_start,
                "note": "rotation is label-preserving for circles and the two-arm spiral but not for two_moons",
            },
            "epochs": args.epochs,
            "environment": environment_metadata(),
        },
    )
    part_a_cmd = [
        sys.executable,
        str(REPO_ROOT / "experiments" / "run_phase_geometry.py"),
        "--models", ",".join(EXTENDED_MODELS),
        "--datasets", args.datasets,
        "--settings", args.settings,
        "--n-seeds", str(args.n_seeds),
        "--seed-start", str(args.seed_start),
        "--epochs", str(args.epochs),
        "--run-id", output.name + "-partA",
    ]
    print(f"[H5a] launching F driver: {' '.join(part_a_cmd)}", flush=True)
    subprocess.run(part_a_cmd, check=True, cwd=str(REPO_ROOT))
    print("[H5a] part A complete", flush=True)
    run_part_b(args, output)
    print(f"[H5] results written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default="two_moons,circles,spiral",
        help="Part A datasets (F driver settings unseen_rotation, single_transforms, "
        "combined_shift, mixed_rotation are always run)",
    )
    parser.add_argument("--settings", default="unseen_rotation,single_transforms,combined_shift,mixed_rotation")
    parser.add_argument("--datasets-part-b", default="two_moons,circles,spiral")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_h5(args)


if __name__ == "__main__":
    sys.exit(main())
