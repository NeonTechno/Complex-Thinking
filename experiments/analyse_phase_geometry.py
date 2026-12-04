"""Statistical analysis for Experiment F (phase geometry and invariance).

Reads one or more ``results/runs/phaseF-*`` directories, aggregates metrics,
runs paired sign-flip permutation tests (models share seeds and data splits),
applies Holm-Bonferroni correction to the primary comparison family, and
writes:

  - ``results/analysis/phase_geometry_analysis.md``
  - ``results/analysis/phase_geometry_paired_tests.csv``
  - ``results/analysis/phase_geometry_summary.csv``
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from complex_thinking.analysis import aggregate, holm_correction, paired_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = REPO_ROOT / "results" / "runs"
ANALYSIS_ROOT = REPO_ROOT / "results" / "analysis"

BASELINE = "real_matched"
PRIMARY_MODELS = ["complex_phase", "complex_phase_only", "real_group_avg", "complex"]
PRIMARY_TRANSFORMS = [
    "identity",
    "rot_90deg",
    "rot_180deg",
    "scale_0.5",
    "scale_2",
    "reflect_x",
]
METRICS = ["accuracy", "nll", "ece", "brier"]


def load_rows(run_dirs: list[Path]) -> list[dict]:
    rows = []
    seen = set()
    for directory in run_dirs:
        path = directory / "metrics.csv"
        if not path.exists():
            raise SystemExit(f"Missing metrics file: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                row["run"] = directory.name
                key = tuple(
                    (name, value)
                    for name, value in row.items()
                    if name not in ("run", "training_seconds")
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
    return rows


def mixed_rotation_tests(rows: list[dict], dataset: str) -> list[dict]:
    """Paired tests on held-out angles after mixed-orientation training.

    For every seed the metric is averaged over the held-out rotation angles,
    then compared against ``real_matched`` on identical seeds.
    """
    output = []
    heldout = {"rot_60deg", "rot_120deg", "rot_180deg", "rot_240deg", "rot_300deg"}

    def per_seed(model: str, metric: str) -> dict[int, float]:
        values: dict[int, list[float]] = {}
        for row in rows:
            if (
                row["dataset"] == dataset
                and row["setting"] == "mixed_rotation"
                and row["model"] == model
                and row["transform"] in heldout
            ):
                values.setdefault(int(row["seed"]), []).append(float(row[metric]))
        return {
            seed: float(np.mean(vals)) for seed, vals in values.items() if len(vals) == len(heldout)
        }

    baseline = per_seed(BASELINE, "accuracy")
    if not baseline:
        return []
    for model in ("complex_phase", "complex_phase_only", "complex", "real"):
        if model == BASELINE:
            continue
        values = per_seed(model, "accuracy")
        shared = sorted(set(values) & set(baseline))
        if len(shared) < 5:
            continue
        comparison = paired_comparison(
            np.array([values[s] for s in shared]),
            np.array([baseline[s] for s in shared]),
        )
        output.append(
            {
                "dataset": dataset,
                "setting": "mixed_rotation",
                "transform": "heldout_mean",
                "model": model,
                "baseline": BASELINE,
                "metric": "accuracy",
                **comparison,
            }
        )
    return output


def paired_values(rows: list[dict], model: str, key: tuple, metric: str) -> np.ndarray:
    subset = [
        row
        for row in rows
        if row["model"] == model and (row["dataset"], row["setting"], row["transform"]) == key
    ]
    by_seed = {int(row["seed"]): float(row[metric]) for row in subset}
    return np.array([by_seed[seed] for seed in sorted(by_seed)])


def paired_table(rows: list[dict], dataset: str, setting: str, transform: str) -> list[dict]:
    key = (dataset, setting, transform)
    seeds_baseline = {
        int(row["seed"])
        for row in rows
        if row["model"] == BASELINE and (row["dataset"], row["setting"], row["transform"]) == key
    }
    if not seeds_baseline:
        return []
    output = []
    for model in PRIMARY_MODELS:
        if model == BASELINE:
            continue
        for metric in METRICS:
            values_a = paired_values(rows, model, key, metric)
            values_b = paired_values(rows, BASELINE, key, metric)
            if len(values_a) == 0 or len(values_a) != len(values_b):
                continue
            comparison = paired_comparison(values_a, values_b)
            output.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "transform": transform,
                    "model": model,
                    "baseline": BASELINE,
                    "metric": metric,
                    **comparison,
                }
            )
    return output


def degradation_summary(rows: list[dict], dataset: str) -> list[dict]:
    """Accuracy at identity vs under each transformation family, per model."""
    output = []

    def mean_acc(model: str, setting: str, transform: str) -> tuple[float, int] | None:
        values = [
            float(row["accuracy"])
            for row in rows
            if row["dataset"] == dataset
            and row["setting"] == setting
            and row["transform"] == transform
            and row["model"] == model
        ]
        if not values:
            return None
        return float(np.mean(values)), len(values)

    models = sorted({row["model"] for row in rows if row["dataset"] == dataset})
    for model in models:
        entry: dict = {"dataset": dataset, "model": model}
        identity = mean_acc(model, "same_distribution", "identity")
        if identity is None:
            continue
        entry["n_seeds"] = identity[1]
        entry["acc_identity"] = identity[0]
        for name, setting, transform in (
            ("acc_rot90", "unseen_rotation", "rot_90deg"),
            ("acc_rot180", "unseen_rotation", "rot_180deg"),
            ("acc_rot270", "unseen_rotation", "rot_270deg"),
            ("acc_reflect_x", "single_transforms", "reflect_x"),
            ("acc_permute", "single_transforms", "permute_xy"),
            ("acc_aniso", "single_transforms", "anisotropic_sx1.5"),
            ("acc_scale0.5", "unseen_scale", "scale_0.5"),
            ("acc_scale2", "unseen_scale", "scale_2"),
            ("acc_combined", "combined_shift", "rot90_scale0.75_shift-0.3_0.2"),
        ):
            value = mean_acc(model, setting, transform)
            if value is not None:
                entry[name] = value[0]
                entry[f"drop_{name[4:]}"] = identity[0] - value[0]
        rotation_values = [
            float(row["accuracy"])
            for row in rows
            if row["dataset"] == dataset
            and row["setting"] == "unseen_rotation"
            and row["model"] == model
            and row["transform"].startswith("rot_")
            and row["transform"] != "rot_0deg"
        ]
        if rotation_values:
            entry["acc_rot_mean"] = float(np.mean(rotation_values))
            entry["drop_rot_mean"] = identity[0] - float(np.mean(rotation_values))
        mixed_values = [
            float(row["accuracy"])
            for row in rows
            if row["dataset"] == dataset
            and row["setting"] == "mixed_rotation"
            and row["model"] == model
            and row["transform"] != "rot_0deg"
        ]
        if mixed_values:
            entry["acc_mixed_heldout"] = float(np.mean(mixed_values))
        output.append(entry)
    return output


def fmt(value: float) -> str:
    return f"{value:.4f}"


def write_markdown(
    path: Path,
    run_names: list[str],
    summaries: list[dict],
    degradation: list[dict],
    primary_tests: list[dict],
    adjusted: dict[str, float],
) -> None:
    lines = [
        "# Experiment F — Phase Geometry and Coordinate Invariance",
        "",
        f"Runs analysed: {', '.join(f'`{name}`' for name in run_names)}",
        "",
        "All accuracy values are means over seeds with paired data splits; the paired",
        "sign-flip permutation tests compare each model against the parameter-matched",
        f"real baseline (`{BASELINE}`) on identical seeds. Effect size is paired",
        "Cohen's d (mean difference / standard deviation of differences). The primary",
        "comparison family (identity, 90/180-degree rotation, 0.5x/2x scaling, x-axis",
        "reflection; accuracy metric) is corrected with Holm-Bonferroni.",
        "",
    ]
    for dataset in sorted({entry["dataset"] for entry in summaries}):
        lines.append(f"## Dataset: {dataset}")
        lines.append("")
        lines.append("### Accuracy by transform (setting: unseen_rotation)")
        lines.append("")
        subset = [
            entry
            for entry in summaries
            if entry["dataset"] == dataset and entry["setting"] == "unseen_rotation"
        ]
        transforms = sorted({entry["transform"] for entry in subset})
        models = sorted({entry["model"] for entry in subset})
        header = "| transform | " + " | ".join(models) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(models) + 1))
        for transform in transforms:
            cells = []
            for model in models:
                match = [
                    entry
                    for entry in subset
                    if entry["transform"] == transform and entry["model"] == model
                ]
                cells.append(fmt(match[0]["accuracy_mean"]) if match else "—")
            lines.append(f"| {transform} | " + " | ".join(cells) + " |")
        lines.append("")

        deg = [entry for entry in degradation if entry["dataset"] == dataset]
        if deg:
            lines.append("### Robustness degradation (accuracy drop from identity)")
            lines.append("")
            columns = [
                "acc_identity",
                "drop_rot_mean",
                "drop_rot90",
                "drop_rot180",
                "drop_reflect_x",
                "drop_permute",
                "drop_aniso",
                "drop_scale0.5",
                "drop_scale2",
                "drop_combined",
                "acc_mixed_heldout",
            ]
            lines.append("| model | n | " + " | ".join(columns) + " |")
            lines.append("|" + "---|" * (len(columns) + 2))
            for entry in deg:
                cells = [fmt(entry[column]) if column in entry else "—" for column in columns]
                lines.append(
                    f"| {entry['model']} | {entry.get('n_seeds', '—')} | "
                    + " | ".join(cells)
                    + " |"
                )
            lines.append("")

    lines.append("## Primary paired comparisons (accuracy, Holm-corrected family)")
    lines.append("")
    lines.append(
        "| dataset | transform | model | mean diff | 95% CI | p (raw) | p (Holm) | Cohen's d |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for test in primary_tests:
        key = f"{test['dataset']}|{test['setting']}|{test['transform']}|{test['model']}|accuracy"
        adjusted_p = adjusted.get(key, float("nan"))
        ci = f"±{test['ci95_half_width']:.4f}"
        lines.append(
            f"| {test['dataset']} | {test['transform']} | {test['model']} "
            f"| {test['mean_diff']:+.4f} | {ci} | {test['p_value']:.2e} "
            f"| {adjusted_p:.3f} | {test['cohen_d']:+.2f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Run directory names under results/runs (default: all phaseF-* except smoke).",
    )
    args = parser.parse_args()

    if args.runs:
        run_dirs = [RUNS_ROOT / name for name in args.runs]
    else:
        run_dirs = sorted(
            path
            for path in RUNS_ROOT.glob("phaseF-*")
            if path.is_dir() and "smoke" not in path.name
        )
        if not run_dirs:
            raise SystemExit("No phaseF-* run directories found.")
    run_names = [directory.name for directory in run_dirs]

    rows = load_rows(run_dirs)
    datasets = sorted({row["dataset"] for row in rows})

    summaries = aggregate(
        rows,
        group_keys=["dataset", "setting", "model", "transform"],
        metrics=METRICS,
    )
    with (ANALYSIS_ROOT / "phase_geometry_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    degradation: list[dict] = []
    for dataset in datasets:
        degradation.extend(degradation_summary(rows, dataset))

    primary_tests: list[dict] = []
    for dataset in datasets:
        for transform in PRIMARY_TRANSFORMS:
            setting = (
                "same_distribution"
                if transform == "identity"
                else "unseen_rotation"
                if transform.startswith("rot_")
                else "unseen_scale"
                if transform.startswith("scale_")
                else "single_transforms"
            )
            primary_tests.extend(paired_table(rows, dataset, setting, transform))
        primary_tests.extend(mixed_rotation_tests(rows, dataset))

    adjusted = holm_correction(
        {
            f"{test['dataset']}|{test['setting']}|{test['transform']}|{test['model']}|{test['metric']}": test[
                "p_value"
            ]
            for test in primary_tests
            if test["metric"] == "accuracy"
        }
    )

    with (ANALYSIS_ROOT / "phase_geometry_paired_tests.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fieldnames = [
            "dataset",
            "setting",
            "transform",
            "model",
            "baseline",
            "metric",
            "mean_diff",
            "std_diff",
            "ci95_half_width",
            "p_value",
            "cohen_d",
            "n",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for test in primary_tests:
            writer.writerow({key: test.get(key, "") for key in fieldnames})

    write_markdown(
        ANALYSIS_ROOT / "phase_geometry_analysis.md",
        run_names,
        summaries,
        degradation,
        [test for test in primary_tests if test["metric"] == "accuracy"],
        adjusted,
    )
    print(f"Analysed {len(rows)} rows from {len(run_names)} runs -> {ANALYSIS_ROOT}")


if __name__ == "__main__":
    sys.exit(main())
