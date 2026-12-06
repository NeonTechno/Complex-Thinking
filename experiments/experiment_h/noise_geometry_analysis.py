"""Experiment H2 - noise geometry as a predictor of the phase-aware advantage.

Joins the geometry statistics recorded by H1 to the observed performance
deltas and asks whether a statistic computable from the data alone predicts
the phase-aware advantage

    delta = accuracy(complex_phase) - accuracy(real_matched)

Candidate statistics (all recorded by H1's geometry_statistics):
  - predictor_magnitude_over_phase: distortion of magnitude features divided
    by distortion of phase features (>1 means phase is damaged less).
  - predictor_phase_over_cartesian: phase-feature distortion relative to the
    real model's raw feature distortion.
  - angular_radial_ratio, phase_stability, magnitude_cv, snr.

Protocol: the regression and the correlation analysis are fit on the
training configurations (two_moons and circles) and evaluated on the held-out
configurations (spiral, and the extreme noise level of the training
datasets). The evaluation is honest about failure: correlations are reported
with p-values and the held-out predictions are compared to observed values.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from complex_thinking.analysis import load_metrics_csv, paired_comparison
from complex_thinking.runs import prepare_output_dir, save_json

REPO_ROOT = Path(__file__).resolve().parents[2]

TRAIN_DATASETS = ("two_moons", "circles")
HELDOUT_DATASETS = ("spiral",)
HELDOUT_LEVELS = ("extreme",)
CANDIDATE_PREDICTORS = (
    "predictor_magnitude_over_phase",
    "predictor_phase_over_cartesian",
    "angular_radial_ratio",
    "phase_stability",
    "magnitude_cv",
    "snr",
    "distortion_phase",
    "distortion_magnitude",
)


def load_run(run_dir: Path) -> tuple[list[dict], list[dict]]:
    metrics = load_metrics_csv(run_dir / "metrics.csv")
    geometry = load_metrics_csv(run_dir / "geometry_statistics.csv")
    return metrics, geometry


def build_configuration_table(
    metrics: list[dict], geometry: list[dict]
) -> list[dict]:
    """One row per (dataset, noise_type, level): seed-joined delta + mean stats."""
    geometry_mean: dict[tuple, dict] = {}
    geometry_per_seed: dict[tuple, dict] = {}
    for row in geometry:
        key = (row["dataset"], row["noise_type"], row["noise_level"])
        per_seed = geometry_per_seed.setdefault(key, {})
        per_seed[row["seed"]] = row
    for key, per_seed in geometry_per_seed.items():
        values = list(per_seed.values())
        geometry_mean[key] = {
            k: float(np.mean([float(v[k]) for v in values]))
            for k in values[0]
            if k not in ("dataset", "seed", "noise_type", "noise_level")
        }

    accuracy: dict[tuple, dict[int, float]] = {}
    nll: dict[tuple, dict[int, float]] = {}
    for row in metrics:
        key = (row["dataset"], row["model"], row["noise_type"], row["noise_level"])
        accuracy.setdefault(key, {})[int(row["seed"])] = float(row["accuracy"])
        nll.setdefault(key, {})[int(row["seed"])] = float(row["nll"])

    datasets = {key[0] for key in accuracy}
    noise_keys = {
        (row["dataset"], row["noise_type"], row["noise_level"]) for row in metrics
        if row["model"] == "complex_phase"
    }
    table = []
    for dataset in sorted(datasets):
        for noise_type, noise_level in sorted(
            {(k[1], k[2]) for k in noise_keys if k[0] == dataset}
        ):
            key_phase = (dataset, "complex_phase", noise_type, noise_level)
            key_real = (dataset, "real_matched", noise_type, noise_level)
            shared = sorted(set(accuracy.get(key_phase, {})) & set(accuracy.get(key_real, {})))
            if not shared:
                continue
            delta_acc = np.array([accuracy[key_phase][s] for s in shared]) - np.array(
                [accuracy[key_real][s] for s in shared]
            )
            delta_nll = np.array([nll[key_phase][s] for s in shared]) - np.array(
                [nll[key_real][s] for s in shared]
            )
            geo_key = (dataset, noise_type, noise_level)
            entry = {
                "dataset": dataset,
                "noise_type": noise_type,
                "noise_level": noise_level,
                "n_seeds": len(shared),
                "delta_accuracy": float(delta_acc.mean()),
                "delta_accuracy_std": float(delta_acc.std(ddof=1)) if len(shared) > 1 else 0.0,
                "delta_nll": float(delta_nll.mean()),
            }
            if noise_type != "clean" and geo_key in geometry_mean:
                entry.update(geometry_mean[geo_key])
            table.append(entry)
    return table


def correlations(table: list[dict]) -> list[dict]:
    rows = []
    for predictor in CANDIDATE_PREDICTORS:
        xs, ys = [], []
        for row in table:
            if predictor in row:
                xs.append(float(row[predictor]))
                ys.append(float(row["delta_accuracy"]))
        if len(xs) < 4:
            continue
        spearman = scipy_stats.spearmanr(xs, ys)
        pearson = scipy_stats.pearsonr(xs, ys)
        rows.append(
            {
                "predictor": predictor,
                "n_configs": len(xs),
                "spearman_rho": float(spearman.statistic),
                "spearman_p": float(spearman.pvalue),
                "pearson_r": float(pearson.statistic),
                "pearson_p": float(pearson.pvalue),
            }
        )
    return rows


def linear_predictor_fit(train_rows: list[dict], predictor: str) -> dict:
    """Ordinary least squares fit delta_accuracy ~ a * predictor + b."""
    xs = np.array([float(row[predictor]) for row in train_rows if predictor in row])
    ys = np.array([float(row["delta_accuracy"]) for row in train_rows if predictor in row])
    if len(xs) < 3:
        return {}
    design = np.stack((np.ones_like(xs), xs), axis=1)
    coefficients, *_ = np.linalg.lstsq(design, ys, rcond=None)
    fitted = design @ coefficients
    ss_res = float(((ys - fitted) ** 2).sum())
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    return {
        "intercept": float(coefficients[0]),
        "slope": float(coefficients[1]),
        "r2_train": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def evaluate_holdout(
    fit: dict, holdout_rows: list[dict], predictor: str
) -> dict:
    if not fit:
        return {}
    xs = np.array([float(row[predictor]) for row in holdout_rows if predictor in row])
    ys = np.array([float(row["delta_accuracy"]) for row in holdout_rows if predictor in row])
    if len(xs) == 0:
        return {}
    predictions = fit["intercept"] + fit["slope"] * xs
    errors = predictions - ys
    ss_res = float((errors**2).sum())
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    return {
        "n_holdout": int(len(xs)),
        "r2_holdout": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mean_abs_error": float(np.abs(errors).mean()),
        "rank_correlation": float(scipy_stats.spearmanr(xs, ys).statistic)
        if len(xs) >= 3 and np.std(xs) > 0
        else float("nan"),
        "sign_agreement": float(
            np.mean(np.sign(predictions) == np.sign(ys))
        ),
    }


def run_h2(args: argparse.Namespace) -> Path:
    run_dir = Path(args.h1_run_dir)
    metrics, geometry = load_run(run_dir)
    table = build_configuration_table(metrics, geometry)
    train_rows = [
        row
        for row in table
        if row["dataset"] in TRAIN_DATASETS
        and row["noise_type"] != "clean"
        and row["noise_level"] not in HELDOUT_LEVELS
    ]
    holdout_rows = [
        row
        for row in table
        if row["dataset"] in HELDOUT_DATASETS
        or row["noise_level"] in HELDOUT_LEVELS
    ] if args.holdout_mode == "dataset_and_level" else [
        row for row in table if row["dataset"] in HELDOUT_DATASETS
    ]

    output = prepare_output_dir(REPO_ROOT / "results" / "experiment_h" / "analysis", args.run_id)
    correlations_train = correlations(train_rows)
    correlations_all = correlations([row for row in table if row["noise_type"] != "clean"])
    evaluations = []
    for predictor in CANDIDATE_PREDICTORS:
        fit = linear_predictor_fit(train_rows, predictor)
        evaluation = evaluate_holdout(fit, holdout_rows, predictor)
        if fit:
            evaluations.append({"predictor": predictor, **fit, **evaluation})

    save_json(
        output / "configuration_table.json",
        {"table": table, "train_datasets": TRAIN_DATASETS, "holdout": holdout_rows},
    )
    save_json(
        output / "predictor_analysis.json",
        {
            "candidate_predictors": list(CANDIDATE_PREDICTORS),
            "correlations_train_configs": correlations_train,
            "correlations_all_configs": correlations_all,
            "linear_predictor_evaluation": evaluations,
        },
    )
    with (output / "configuration_table.csv").open("w", encoding="utf-8", newline="") as handle:
        if table:
            fieldnames = sorted({k for row in table for k in row})
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(table)
    print(f"[H2] analysis written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h1-run-dir", required=True)
    parser.add_argument(
        "--holdout-mode",
        choices=("dataset_and_level", "dataset"),
        default="dataset_and_level",
    )
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_h2(args)


if __name__ == "__main__":
    sys.exit(main())
