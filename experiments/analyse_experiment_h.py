"""Statistical analysis for Experiment H.

Produces, per experiment run directory:

- paired comparisons (complex_phase vs real_matched, complex_phase vs
  real_polar, complex vs real_matched) on identical seeds with sign-flip
  permutation tests, 95% CIs, Cohen's d and Holm correction;
- a parameter/compute cost table per model;
- per-seed rows retained so every number is traceable.

Outputs are written to results/experiment_h/analysis/<run-id>/.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from complex_thinking.analysis import holm_correction, paired_comparison
from complex_thinking.runs import environment_metadata, save_json

REPO_ROOT = Path(__file__).resolve().parents[1]

COMPARISONS = {
    "phase_vs_real_matched": ("complex_phase", "real_matched"),
    "phase_vs_real_polar": ("complex_phase", "real_polar"),
    "complex_vs_real_matched": ("complex", "real_matched"),
}


def joined_values(rows: list[dict], model: str, metric: str, key_fields: tuple[str, ...]) -> dict[tuple, dict[int, float]]:
    values: dict[tuple, dict[int, float]] = defaultdict(dict)
    for row in rows:
        if row["model"] == model:
            key = tuple(row[k] for k in key_fields)
            values[key][int(row["seed"])] = float(row[metric])
    return values


def analyse_metrics(rows: list[dict], key_fields: tuple[str, ...], permutations: int) -> list[dict]:
    entries = []
    p_values: dict[str, float] = {}
    raw_results: dict[str, dict] = {}
    for comparison_name, (model_a, model_b) in COMPARISONS.items():
        values_a = joined_values(rows, model_a, "accuracy", key_fields)
        values_b = joined_values(rows, model_b, "accuracy", key_fields)
        for key in sorted(set(values_a) & set(values_b)):
            shared = sorted(set(values_a[key]) & set(values_b[key]))
            if len(shared) < 5:
                continue
            a = np.array([values_a[key][s] for s in shared])
            b = np.array([values_b[key][s] for s in shared])
            result = paired_comparison(a, b, permutations=permutations, seed=0)
            label = f"{comparison_name}|{'|'.join(key)}"
            raw_results[label] = {
                "comparison": comparison_name,
                **dict(zip(key_fields, key, strict=True)),
                "model_a": model_a,
                "model_b": model_b,
                **result,
            }
            p_values[label] = result["p_value"]
    adjusted = holm_correction(p_values)
    for label, p_adj in adjusted.items():
        raw_results[label]["p_holm"] = p_adj
    entries = [raw_results[label] for label in sorted(raw_results)]
    return entries


def cost_table(rows: list[dict]) -> list[dict]:
    costs: dict[str, dict] = {}
    for row in rows:
        model = row["model"]
        entry = costs.setdefault(model, {"parameters": set(), "training_seconds": [], "n_rows": 0})
        entry["parameters"].add(int(row["parameters"]))
        if "training_seconds" in row:
            entry["training_seconds"].append(float(row["training_seconds"]))
        entry["n_rows"] += 1
    table = []
    for model, entry in sorted(costs.items()):
        seconds = entry["training_seconds"]
        table.append(
            {
                "model": model,
                "parameters": sorted(entry["parameters"])[0],
                "mean_training_seconds_per_fit": float(np.mean(seconds)) if seconds else float("nan"),
                "n_rows": entry["n_rows"],
            }
        )
    return table


def run_analysis(args: argparse.Namespace) -> Path:
    run_dir = Path(args.run_dir)
    rows = []
    with (run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    key_fields = tuple(args.key_fields.split(",")) if args.key_fields else ("dataset", "noise_type", "noise_level")
    output = REPO_ROOT / "results" / "experiment_h" / "analysis" / args.run_id
    output.mkdir(parents=True, exist_ok=True)

    comparisons = analyse_metrics(rows, key_fields, args.permutations)
    costs = cost_table(rows)
    with (output / "paired_comparisons.csv").open("w", encoding="utf-8", newline="") as handle:
        if comparisons:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0].keys()))
            writer.writeheader()
            writer.writerows(comparisons)
    with (output / "cost_table.csv").open("w", encoding="utf-8", newline="") as handle:
        if costs:
            writer = csv.DictWriter(handle, fieldnames=list(costs[0].keys()))
            writer.writeheader()
            writer.writerows(costs)
    save_json(
        output / "statistical_analysis.json",
        {
            "source_run": str(run_dir),
            "key_fields": list(key_fields),
            "permutations": args.permutations,
            "n_comparisons": len(comparisons),
            "comparisons": comparisons,
            "costs": costs,
            "environment": environment_metadata(),
        },
    )
    print(f"[analysis] written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--key-fields", default="dataset,noise_type,noise_level")
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = Path(args.run_dir).name
    run_analysis(args)


if __name__ == "__main__":
    sys.exit(main())
