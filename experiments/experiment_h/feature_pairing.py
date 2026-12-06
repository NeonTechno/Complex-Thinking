"""Experiment H3 - feature pairing in higher dimensions.

Experiment F always used two-dimensional inputs where the complex pairing
(x, y) is forced. Here the input dimension is larger and the pairing becomes
a design choice. Two datasets isolate the effect:

- ``conflict``:   the repository's four-feature two-view dataset; the
                  domain-informed pairing groups each view (0,1) and (2,3).
- ``distractors``: two-moons features (0,1) plus six independent Gaussian
                  distractor features. The domain-informed pairing pairs the
                  two informative features together; a random pairing mixes
                  them with distractors and should destroy the advantage if
                  pairing carries the effect.

Strategies: adjacent, domain, correlation (greedy maximal-|corr| pairing on
train data), orthogonal (seeded orthogonal rotation then adjacent), pca
(principal components then adjacent), random (three independent pairing
seeds), learned (trainable linear projection then complex formation), and
unpaired real baselines (real, real_matched).

Every configuration is evaluated on: identity, a randomly permuted test
feature order (pairing robustness), and matched-energy cartesian noise.
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from complex_thinking.analysis import aggregate
from complex_thinking.data import make_moons_split
from complex_thinking.experiment import (
    MODEL_PRESETS,
    RunConfig,
    build_model,
    set_seed,
    train_model,
)
from complex_thinking.metrics import classification_metrics
from complex_thinking.models import count_parameters
from complex_thinking.pairing import (
    apply_pairing,
    correlation_pairing,
    orthogonal_transform,
    pairing_indices,
    pca_transform,
)
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json

REPO_ROOT = Path(__file__).resolve().parents[2]

PAIRING_MODELS = ["complex", "complex_phase"]
UNPAIRED_MODELS = ["real", "real_matched"]
RANDOM_SEEDS = [0, 1, 2]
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

DOMAIN_PAIRS = {
    "conflict": [(0, 1), (2, 3)],
    "distractors": [(0, 1), (2, 3), (4, 5), (6, 7)],
}


def make_distractors_split(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-moons (0,1) plus six independent Gaussian distractor features."""
    x_train, y_train, x_test, y_test = make_moons_split(seed)
    rng = np.random.default_rng(seed + 90_000)
    noise_train = torch.tensor(
        rng.normal(0.0, 1.0, (x_train.shape[0], 6)), dtype=torch.float32
    )
    noise_test = torch.tensor(
        rng.normal(0.0, 1.0, (x_test.shape[0], 6)), dtype=torch.float32
    )
    return (
        torch.cat((x_train, noise_train), dim=-1),
        y_train,
        torch.cat((x_test, noise_test), dim=-1),
        y_test,
    )


def make_conflict_split(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from complex_thinking.data import get_dataset

    return get_dataset("conflict", seed, train_noise=0.15, test_noise=0.35, n_samples=2400)


DATASETS = {"conflict": make_conflict_split, "distractors": make_distractors_split}


def pairing_configs(n_features: int, reference: torch.Tensor, seed: int) -> list[dict]:
    """Return the (name, column permutation or transform) plan for one dataset."""
    configs = []
    domain = pairing_indices(
        "domain", n_features, domain_pairs=DOMAIN_PAIRS[
            "conflict" if n_features == 4 else "distractors"
        ]
    )
    configs.append({"strategy": "adjacent", "indices": pairing_indices("adjacent", n_features)})
    configs.append({"strategy": "domain", "indices": domain})
    configs.append(
        {"strategy": "correlation", "indices": correlation_pairing(reference, seed=seed)}
    )
    for random_seed in RANDOM_SEEDS:
        configs.append(
            {
                "strategy": f"random_s{random_seed}",
                "indices": pairing_indices("random", n_features, seed=random_seed),
            }
        )
    return configs


def evaluate_conditions(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    seed: int,
    prepare: callable,
) -> list[dict]:
    """Evaluate identity, permuted features and cartesian noise (energy rho=0.1)."""
    model.eval()
    rows = []
    conditions = [("identity", x_test)]
    generator = torch.Generator().manual_seed(seed + 95_000)
    permutation = torch.randperm(x_test.shape[1], generator=generator)
    conditions.append(("feature_permuted", x_test[:, permutation]))
    z = torch.complex(x_test[:, 0::2], x_test[:, 1::2])
    eps = torch.randn(x_test.shape, generator=generator, dtype=torch.float32)
    sigma = 0.1 * float((z.abs() ** 2).mean()) ** 0.5 / 2 ** 0.5
    conditions.append(("cartesian_0.1", x_test + sigma * eps))
    with torch.no_grad():
        for name, raw in conditions:
            logits = model(prepare(raw))
            metrics = classification_metrics(logits, y_test)
            rows.append({"condition": name, **metrics})
    return rows


def run_job(payload: dict) -> dict:
    torch.set_num_threads(1)
    seed = payload["seed"]
    dataset = payload["dataset"]
    config = RunConfig(
        epochs=payload["epochs"],
        width=payload["width"],
        depth=payload["depth"],
        learning_rate=payload["learning_rate"],
        train_noise=0.15,
        test_noise=0.35,
        n_samples=payload["n_samples"],
    )
    set_seed(seed)
    x_train, y_train, x_test, y_test = DATASETS[dataset](seed)
    reference = x_train
    n_features = x_train.shape[1]

    plans: list[dict] = []
    for entry in pairing_configs(n_features, reference, seed):
        plans.append(entry)
    for transform_name, transform_fn in (
        ("orthogonal", lambda data: orthogonal_transform(data, seed=seed)),
        ("pca", lambda data: pca_transform(data, seed=seed)[0]),
    ):
        plans.append({"strategy": transform_name, "transform": transform_fn})
    plans.append({"strategy": "learned", "transform": lambda data: data})
    for model_name in UNPAIRED_MODELS:
        plans.append({"strategy": "unpaired", "model": model_name, "transform": lambda data: data})

    rows = []
    for plan in plans:
        if plan.get("strategy") == "learned":
            model_names = ["complex_learned_pairing"]
        elif "model" in plan:
            model_names = [plan["model"]]
        else:
            model_names = PAIRING_MODELS
        for model_name in model_names:
            set_seed(seed)
            model = build_model(model_name, config, in_features=n_features)
            parameter_count = count_parameters(model)
            if "transform" in plan:
                prepare = plan["transform"]
            else:
                indices = plan["indices"]
                prepare = lambda data: apply_pairing(data, indices)
            train_model(
                model,
                prepare(x_train),
                y_train,
                epochs=config.epochs,
                learning_rate=config.learning_rate,
            )
            for row in evaluate_conditions(model, x_test, y_test, seed, prepare):
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model_name,
                        "strategy": plan["strategy"],
                        "seed": seed,
                        "parameters": parameter_count,
                        **row,
                    }
                )
    return rows


def run_h3(args: argparse.Namespace) -> Path:
    datasets = args.datasets.split(",") if isinstance(args.datasets, str) else list(args.datasets)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    output = prepare_output_dir(REPO_ROOT / "results" / "runs", args.run_id)
    save_json(
        output / "config.json",
        {
            "experiment": "H3_feature_pairing",
            "datasets": datasets,
            "seeds": seeds,
            "pairing_models": PAIRING_MODELS,
            "unpaired_models": UNPAIRED_MODELS,
            "random_pairing_seeds": RANDOM_SEEDS,
            "epochs": args.epochs,
            "width": args.width,
            "depth": args.depth,
            "environment": environment_metadata(),
        },
    )
    jobs = [
        {"dataset": dataset, "seed": seed, "epochs": args.epochs, "width": args.width,
         "depth": args.depth, "learning_rate": args.learning_rate, "n_samples": args.n_samples}
        for dataset in datasets
        for seed in seeds
    ]
    fieldnames = [
        "dataset",
        "model",
        "strategy",
        "seed",
        "condition",
        "parameters",
        *METRIC_FIELDS,
    ]
    started = time.perf_counter()
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        completed = 0
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for rows in pool.map(run_job, jobs):
                    writer.writerows(rows)
                    completed += 1
                    print(f"[H3] job {completed}/{len(jobs)} done ({time.perf_counter() - started:.0f}s)", flush=True)
        else:
            for job in jobs:
                writer.writerows(run_job(job))
                completed += 1
                print(f"[H3] job {completed}/{len(jobs)} done", flush=True)

    with (output / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summaries = aggregate(
        rows,
        group_keys=["dataset", "model", "strategy", "condition"],
        metrics=METRIC_FIELDS,
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        if summaries:
            csv_writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            csv_writer.writeheader()
            csv_writer.writerows(summaries)
    print(f"[H3] results written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="conflict,distractors")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--n-samples", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_h3(args)


if __name__ == "__main__":
    sys.exit(main())
