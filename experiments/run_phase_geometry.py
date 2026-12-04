"""Experiment F - Phase Geometry and Coordinate Invariance.

Research question: does the phase-aware complex representation provide a
robust geometric inductive bias, or is its apparent advantage an artifact of
the coordinate system the data happens to be encoded in?

Design:
  - Models A-F plus a rotation-invariant control (see MODEL_PRESETS and
    docs/PHASE_GEOMETRY.md).
  - Generalisation settings:
      same_distribution : train and evaluate on the original coordinates.
      unseen_rotation   : train once, evaluate under rotations 0-330 degrees.
      mixed_rotation    : train on mixed orientations, evaluate on held-out
                          orientations (transformations applied at TRAINING
                          time here, unlike every other setting).
      unseen_scale      : train once, evaluate under uniform rescaling.
      single_transforms : reflection x/y, feature permutation, anisotropic
                          scaling, translation.
      combined_shift    : rotation + scaling + translation applied together.
  - Paired by seed: every model sees identical data and identical splits.
  - The transformation used for every evaluation row is recorded exactly.

No test data is used for any hyperparameter decision; hyperparameters are
inherited from the frozen Mission-1 protocol (Adam lr=1e-3, 100 epochs,
width 32, depth 2, full-batch).
"""

import argparse
import csv
import json
import sys
import time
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
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json
from complex_thinking.transforms import (
    combined_transform,
    eval_transformations,
    permute_features,
    reflect_x,
    reflect_y,
    rotate,
    scale_anisotropic,
    translate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS = [
    "real",
    "real_matched",
    "complex",
    "complex_phase",
    "complex_phase_only",
    "complex_no_phase",
    "complex_input_zero_phase",
    "real_group_avg",
]

ROTATION_GRID = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0]
MIXED_TRAIN_ANGLES = [0.0, 30.0, 90.0, 150.0, 210.0, 270.0, 330.0]
MIXED_HELDOUT_ANGLES = [60.0, 120.0, 180.0, 240.0, 300.0]
SCALE_GRID = [0.5, 0.75, 1.25, 1.5, 2.0]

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

COMBINED_SPECS = [
    {"name": "identity", "apply": lambda x: x, "parameters": {}},
    {
        "name": "rot45_scale1.25_shift0.3-0.2",
        "apply": lambda x: combined_transform(x, 45.0, 1.25, (0.3, -0.2)),
        "parameters": {"degrees": 45.0, "scale": 1.25, "tx": 0.3, "ty": -0.2},
    },
    {
        "name": "rot90_scale0.75_shift-0.3_0.2",
        "apply": lambda x: combined_transform(x, 90.0, 0.75, (-0.3, 0.2)),
        "parameters": {"degrees": 90.0, "scale": 0.75, "tx": -0.3, "ty": 0.2},
    },
    {
        "name": "rot135_scale1.5_shift0.5_0.5",
        "apply": lambda x: combined_transform(x, 135.0, 1.5, (0.5, 0.5)),
        "parameters": {"degrees": 135.0, "scale": 1.5, "tx": 0.5, "ty": 0.5},
    },
    {
        "name": "rot270_scale1.25_aniso1.33",
        "apply": lambda x: combined_transform(x, 270.0, 1.25, (0.0, 0.0), anisotropy=1.33),
        "parameters": {"degrees": 270.0, "scale": 1.25, "anisotropy": 1.33},
    },
]


def rotation_specs(angles: list[float]) -> list[dict]:
    return eval_transformations(rotation_angles=angles)


def scale_specs(scales: list[float]) -> list[dict]:
    return eval_transformations(scales=scales)


SETTINGS: dict[str, dict] = {
    "same_distribution": {
        "train": "original",
        "eval_specs": lambda: [SINGLE_TRANSFORM_SPECS[0]],
    },
    "unseen_rotation": {
        "train": "original",
        "eval_specs": lambda: rotation_specs(ROTATION_GRID),
    },
    "unseen_scale": {
        "train": "original",
        "eval_specs": lambda: scale_specs(SCALE_GRID),
    },
    "single_transforms": {
        "train": "original",
        "eval_specs": lambda: SINGLE_TRANSFORM_SPECS,
    },
    "combined_shift": {
        "train": "original",
        "eval_specs": lambda: COMBINED_SPECS,
    },
    "mixed_rotation": {
        "train": "mixed_angles",
        "eval_specs": lambda: rotation_specs([0.0] + MIXED_HELDOUT_ANGLES),
    },
}


def make_mixed_orientation_train(
    x_train: torch.Tensor, y_train: torch.Tensor, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign each training point one rotation angle from MIXED_TRAIN_ANGLES.

    The mixed-orientation training set has exactly the same size as the
    original one, so the training budget is unchanged. Held-out angles in
    MIXED_HELDOUT_ANGLES never appear in training.
    """
    generator = torch.Generator().manual_seed(seed + 20_000)
    choices = torch.tensor(MIXED_TRAIN_ANGLES)
    indices = torch.randint(0, len(choices), (x_train.shape[0],), generator=generator)
    rotated_parts = []
    labels_parts = []
    for index, degrees in enumerate(choices.tolist()):
        mask = indices == index
        if mask.any():
            rotated_parts.append(rotate(x_train[mask], degrees))
            labels_parts.append(y_train[mask])
    x_mixed = torch.cat(rotated_parts, dim=0)
    y_mixed = torch.cat(labels_parts, dim=0)
    permutation = torch.randperm(x_mixed.shape[0], generator=generator)
    return x_mixed[permutation], y_mixed[permutation]


def evaluate_specs(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    specs: list[dict],
) -> list[dict]:
    model.eval()
    rows = []
    with torch.no_grad():
        for spec in specs:
            transformed = spec["apply"](x_test)
            logits = model(transformed)
            metrics = classification_metrics(logits, y_test)
            rows.append(
                {
                    "transform": spec["name"],
                    "transform_parameters": json.dumps(spec["parameters"], sort_keys=True),
                    **metrics,
                }
            )
    return rows


def run_experiment(args: argparse.Namespace) -> Path:
    output = prepare_output_dir(REPO_ROOT / "results" / "runs", args.run_id)
    config = RunConfig(
        epochs=args.epochs,
        width=args.width,
        depth=args.depth,
        learning_rate=args.learning_rate,
        train_noise=args.train_noise,
        test_noise=args.test_noise,
        n_samples=args.n_samples,
    )
    models = args.models.split(",") if isinstance(args.models, str) else args.models
    for model in models:
        if model not in MODEL_PRESETS:
            raise SystemExit(f"Unknown model: {model}. Choose from {sorted(MODEL_PRESETS)}.")
    datasets = args.datasets.split(",") if isinstance(args.datasets, str) else args.datasets
    settings = args.settings.split(",") if isinstance(args.settings, str) else args.settings

    save_json(
        output / "config.json",
        {
            "experiment": "phase_geometry_F",
            "models": models,
            "datasets": datasets,
            "settings": settings,
            "seeds": list(range(args.seed_start, args.seed_start + args.n_seeds)),
            "n_seeds": args.n_seeds,
            "seed_start": args.seed_start,
            "rotation_grid": ROTATION_GRID,
            "mixed_train_angles": MIXED_TRAIN_ANGLES,
            "mixed_heldout_angles": MIXED_HELDOUT_ANGLES,
            "scale_grid": SCALE_GRID,
            "epochs": config.epochs,
            "width": config.width,
            "depth": config.depth,
            "learning_rate": config.learning_rate,
            "train_noise": config.train_noise,
            "test_noise": config.test_noise,
            "n_samples": config.n_samples,
            "settings_definition": {
                name: {"training": spec["train"]} for name, spec in SETTINGS.items()
            },
            "environment": environment_metadata(),
        },
    )

    metrics_path = output / "metrics.csv"
    fieldnames = [
        "dataset",
        "setting",
        "model",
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
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for dataset in datasets:
            for seed in range(args.seed_start, args.seed_start + args.n_seeds):
                set_seed(seed)
                config.dataset = dataset
                x_train, y_train, x_test, y_test = get_dataset(
                    dataset, seed, **config.dataset_kwargs()
                )
                x_mixed, y_mixed = make_mixed_orientation_train(x_train, y_train, seed)
                training_sets = {
                    "original": (x_train, y_train),
                    "mixed_angles": (x_mixed, y_mixed),
                }
                active_modes = sorted({SETTINGS[setting]["train"] for setting in settings})
                for training_mode in active_modes:
                    training_data = training_sets[training_mode]
                    mode_settings = [
                        setting
                        for setting in settings
                        if SETTINGS[setting]["train"] == training_mode
                    ]
                    for model_name in models:
                        set_seed(seed)
                        model = build_model(model_name, config, in_features=x_train.shape[1])
                        parameter_count = count_parameters(model)
                        training_seconds = train_model(
                            model,
                            training_data[0],
                            training_data[1],
                            epochs=config.epochs,
                            learning_rate=config.learning_rate,
                            weight_decay=config.weight_decay,
                            batch_size=config.batch_size,
                        )
                        for setting in mode_settings:
                            specs = SETTINGS[setting]["eval_specs"]()
                            for row in evaluate_specs(model, x_test, y_test, specs):
                                writer.writerow(
                                    {
                                        "dataset": dataset,
                                        "setting": setting,
                                        "model": model_name,
                                        "seed": seed,
                                        "parameters": parameter_count,
                                        "training_seconds": round(training_seconds, 4),
                                        **row,
                                    }
                                )
                handle.flush()
                print(
                    f"[phaseF] {dataset} seed {seed + 1}/{args.seed_start + args.n_seeds} done "
                    f"({time.perf_counter() - started:.0f}s elapsed)",
                    flush=True,
                )

    rows = []
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summaries = aggregate(
        rows,
        group_keys=["dataset", "setting", "model", "transform"],
        metrics=["accuracy", "nll", "ece", "brier"],
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        if summaries:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    print(f"[phaseF] results written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--datasets", default="two_moons")
    parser.add_argument("--settings", default=",".join(SETTINGS.keys()))
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-noise", type=float, default=0.15)
    parser.add_argument("--test-noise", type=float, default=0.35)
    parser.add_argument("--n-samples", type=int, default=2400)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
