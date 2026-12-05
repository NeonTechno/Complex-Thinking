"""Statistical analysis for Experiment G.

Aggregates raw per-seed metrics, runs seed-joined paired permutation tests with
Holm correction, and writes machine-readable summaries plus human-readable
tables under results/experiment_g/analysis/.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from complex_thinking.analysis import holm_correction, paired_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]

ABLATION_MODELS = [
    "ccd_no_phase",
    "ccd_no_magnitude",
    "ccd_no_belief",
    "ccd_no_contradiction",
    "ccd_no_imagination",
    "ccd_no_revision",
    "ccd_no_recurrence",
    "ccd_random_phase",
    "ccd_shuffled_provenance",
]

METRIC_BY_TASK = {
    "final": ["accuracy", "nll", "ece", "brier", "precision", "recall", "f1",
              "unknown_vs_contradictory_accuracy"],
    "seq": ["step_accuracy", "final_accuracy", "pre_switch_accuracy",
            "mean_adaptation_latency", "unnecessary_change_rate",
            "conflict_resolution_accuracy", "precision", "recall", "f1"],
    "explanation": ["coverage_at_k", "top1_accuracy", "validity", "unsupported_rate",
                    "diversity", "hypothesis_entropy", "coverage_of_valid"],
}


def numeric(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return np.array(values, dtype=float)


def load_rows(paths):
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["task"], row["model"])].append(row)
    summaries = []
    for (dataset, task, model), group in sorted(groups.items()):
        entry = {"dataset": dataset, "task": task, "model": model, "n_seeds": len(group)}
        for metric in METRIC_BY_TASK[task]:
            values = numeric(group, metric)
            if values.size == 0:
                continue
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
            entry[f"{metric}_ci95"] = (
                float(1.96 * values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
            )
        parameters = numeric(group, "parameters")
        entry["parameters_mean"] = float(parameters.mean()) if parameters.size else 0.0
        training = numeric(group, "training_seconds")
        entry["training_seconds_mean"] = float(training.mean()) if training.size else 0.0
        summaries.append(entry)
    return summaries


def paired_tests(rows, pairs, metrics=None, permutations=10000):
    by_model_dataset_seed = defaultdict(dict)
    for row in rows:
        by_model_dataset_seed[(row["dataset"], row["model"])][int(row["seed"])] = row
    results = []
    for dataset in sorted({row["dataset"] for row in rows}):
        task = next(row["task"] for row in rows if row["dataset"] == dataset)
        dataset_metrics = metrics or METRIC_BY_TASK[task]
        raw_p = {}
        for model_a, model_b in pairs:
            seeds_a = by_model_dataset_seed.get((dataset, model_a), {})
            seeds_b = by_model_dataset_seed.get((dataset, model_b), {})
            shared = sorted(set(seeds_a) & set(seeds_b))
            if not shared:
                continue
            for metric in dataset_metrics:
                try:
                    values_a = np.array([float(seeds_a[s][metric]) for s in shared])
                    values_b = np.array([float(seeds_b[s][metric]) for s in shared])
                except (KeyError, ValueError):
                    continue
                if not (np.isfinite(values_a).all() and np.isfinite(values_b).all()):
                    continue
                result = paired_comparison(values_a, values_b, permutations=permutations)
                result.update({
                    "dataset": dataset,
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "n_shared_seeds": len(shared),
                })
                results.append(result)
                raw_p[f"{dataset}|{model_a}>{model_b}|{metric}"] = result["p_value"]
    adjusted = holm_correction(raw_p)
    for result in results:
        key = f"{result['dataset']}|{result['model_a']}>{result['model_b']}|{result['metric']}"
        result["p_holm"] = adjusted.get(key, result["p_value"])
    return results


def write_csv(path, rows, fields=None):
    fields = fields or sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_table(summaries, dataset, task, metrics, extra=("parameters_mean",)):
    lines = []
    header = f"{'model':24s} " + " ".join(f"{m[:14]:>14s}" for m in metrics) + f" {'params':>8s}"
    lines.append(header)
    for entry in summaries:
        if entry["dataset"] != dataset or entry["task"] != task:
            continue
        cells = []
        for metric in metrics:
            mean = entry.get(f"{metric}_mean")
            std = entry.get(f"{metric}_std", 0.0)
            cells.append(f"{mean:.3f}±{std:.3f}" if mean is not None else "—")
        params = entry.get("parameters_mean", 0)
        lines.append(f"{entry['model']:24s} " + " ".join(f"{c:>14s}" for c in cells) + f" {params:8.0f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--pairs", nargs="*", default=None)
    args = parser.parse_args()

    rows = load_rows(
        run_dir / "metrics.csv" if run_dir.is_dir() else run_dir for run_dir in args.run_dirs
    )
    out_dir = args.run_dirs[0].parent / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = aggregate(rows)
    write_csv(out_dir / "summary_by_model_dataset.csv", summaries)

    pairs = args.pairs
    if not pairs:

        pairs = [
            ("complex_rnn", "real_rnn_matched"),
            ("complex_rnn", "real_gru_matched"),
            ("complex_rnn_phase", "real_gru_matched"),
            ("complex_rnn_phase", "real_rnn_matched"),
            ("ccd", "hybrid_ns_matched"),
            ("ccd", "real_rnn_matched"),
            ("complex_belief_rnn", "real_belief_rnn"),
            ("hybrid_ns_matched", "real_rnn_matched"),
            ("imag_complex", "imag_real"),
            ("attn_phase", "attn_real"),
            ("ccd", "real_gru_matched"),
            *[("ccd", ablation) for ablation in ABLATION_MODELS],
        ]
    pair_tuples = [tuple(p.split(">")) if ">" in p else tuple(p) for p in pairs]
    tests = paired_tests(rows, pair_tuples, permutations=args.permutations)
    write_csv(out_dir / "paired_tests.csv", tests)

    with (out_dir / "summary_by_model_dataset.json").open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2)
    with (out_dir / "paired_tests.json").open("w", encoding="utf-8") as handle:
        json.dump(tests, handle, indent=2)

    report_lines = ["# Experiment G statistical analysis", ""]
    table_specs = [
        ("conflict", "final", ["accuracy", "f1", "ece"]),
        ("temporal", "seq", ["step_accuracy", "mean_adaptation_latency", "unnecessary_change_rate"]),
        ("counterfactual", "explanation", ["coverage_at_k", "validity", "diversity"]),
        ("misleading", "seq", ["step_accuracy", "pre_switch_accuracy", "mean_adaptation_latency"]),
        ("multistep", "final", ["accuracy", "f1", "ece"]),
    ]
    for dataset, task, metrics in table_specs:
        report_lines.append(f"## {dataset} ({task})")
        report_lines.append("```")
        report_lines.append(format_table(summaries, dataset, task, metrics))
        report_lines.append("```")
        report_lines.append("")
    report_lines.append("## Paired comparisons (sign-flip permutation, Holm-corrected)")
    report_lines.append("")
    report_lines.append("| dataset | comparison | metric | mean diff | 95% CI half | p | p_holm | cohen_d |")
    report_lines.append("|---|---|---|---|---|---|---|---|")
    for result in sorted(tests, key=lambda r: (r["dataset"], r["model_a"], r["metric"])):
        if abs(result["mean_diff"]) < 1e-12:
            continue
        report_lines.append(
            f"| {result['dataset']} | {result['model_a']} − {result['model_b']} "
            f"| {result['metric']} | {result['mean_diff']:+.4f} "
            f"| ±{result['ci95_half_width']:.4f} | {result['p_value']:.2g} "
            f"| {result['p_holm']:.2g} | {result['cohen_d']:+.2f} |"
        )
    (out_dir / "ANALYSIS.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"analysis written to {out_dir}")


if __name__ == "__main__":
    main()
