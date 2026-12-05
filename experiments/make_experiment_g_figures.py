"""Figures for Experiment G.

Reads the analysis summary CSV plus the advanced-experiment outputs and writes
PNG figures to figures/experiment_g/.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_summary(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def grouped_accuracy_figure(summaries, out_dir):
    datasets = ["conflict", "temporal", "counterfactual", "misleading", "multistep"]
    metric = {
        "conflict": "accuracy", "temporal": "step_accuracy",
        "counterfactual": "coverage_at_k", "misleading": "step_accuracy",
        "multistep": "accuracy",
    }
    models = [
        "symbolic_belief_only", "real_mlp", "real_rnn", "real_rnn_matched",
        "real_gru_matched", "complex_rnn", "complex_rnn_phase", "hybrid_ns_matched",
        "ccd",
    ]
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.6), sharey=False)
    for ax, dataset in zip(axes, datasets):
        values, errors, labels = [], [], []
        for model in models:
            row = next(
                (r for r in summaries if r["dataset"] == dataset and r["model"] == model), None
            )
            key = metric[dataset]
            if row and row.get(f"{key}_mean") not in (None, ""):
                values.append(float(row[f"{key}_mean"]))
                errors.append(float(row.get(f"{key}_ci95", 0.0)))
                labels.append(model)
            else:
                values.append(0.0)
                errors.append(0.0)
                labels.append(model)
        positions = np.arange(len(labels))
        colors = ["#888" if m.startswith(("real", "symbolic")) else "#4c72b0" for m in labels]
        ax.bar(positions, values, yerr=errors, color=colors, capsize=2)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_title(dataset)
        ax.set_ylim(0, 1.05)
    fig.suptitle("Experiment G: headline metric per dataset (mean ± 95% CI over seeds)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_expG_main_metrics.png", dpi=160)
    plt.close(fig)


def ablation_figure(summaries, out_dir):
    ablations = [
        "ccd", "ccd_no_phase", "ccd_no_magnitude", "ccd_no_belief",
        "ccd_no_contradiction", "ccd_no_imagination", "ccd_no_revision",
        "ccd_no_recurrence", "ccd_random_phase", "ccd_shuffled_provenance",
    ]
    datasets = ["conflict", "temporal", "counterfactual", "misleading", "multistep"]
    metric = {
        "conflict": "accuracy", "temporal": "step_accuracy",
        "counterfactual": "coverage_at_k", "misleading": "step_accuracy",
        "multistep": "accuracy",
    }
    fig, axes = plt.subplots(1, 5, figsize=(25, 4.4))
    for ax, dataset in zip(axes, datasets):
        values, errors, labels = [], [], []
        for model in ablations:
            row = next(
                (r for r in summaries if r["dataset"] == dataset and r["model"] == model), None
            )
            key = metric[dataset]
            if row and row.get(f"{key}_mean") not in (None, ""):
                values.append(float(row[f"{key}_mean"]))
                errors.append(float(row.get(f"{key}_ci95", 0.0)))
            else:
                values.append(np.nan)
                errors.append(0.0)
            labels.append(model.replace("ccd", "C").replace("_", " "))
        positions = np.arange(len(labels))
        ax.bar(positions, values, yerr=errors, color="#55a868", capsize=2)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_title(dataset)
        ax.set_ylim(0, 1.05)
    fig.suptitle("Experiment G ablations (mean ± 95% CI)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_expG_ablations.png", dpi=160)
    plt.close(fig)


def memory_figure(run_dir, out_dir):
    path = run_dir / "memory_persistence.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model in sorted({r["model"] for r in rows}):
        points = sorted(
            (float(r["distance"]), float(r["accuracy"])) for r in rows if r["model"] == model
        )
        by_distance = defaultdict(list)
        for distance, accuracy in points:
            by_distance[distance].append(accuracy)
        distances = sorted(by_distance)
        means = [np.mean(by_distance[d]) for d in distances]
        ax.plot(distances, means, marker="o", label=model, markersize=3)
    ax.set_xlabel("distance between key and decision evidence (steps)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Memory persistence (Experiment G 7.2)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_expG_memory_persistence.png", dpi=160)
    plt.close(fig)


def phase_trajectory_figure(run_dir, out_dir):
    path = run_dir / "phase_trajectories.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (dataset, payload) in zip(axes, data.items()):
        window = payload["window_half"]
        steps = np.arange(-window, window)
        ax.plot(steps, payload["mean_cos_phase_around_switch"], marker="o", label="mean cos phase")
        ax2 = ax.twinx()
        ax2.plot(steps, payload["mean_magnitude_around_switch"], marker="s",
                 color="tab:orange", label="mean magnitude")
        ax.set_xlabel("steps relative to first truth switch / reliable evidence")
        ax.set_title(dataset)
        ax2.set_ylabel("magnitude")
        ax.set_ylabel("mean cos(phase)")
    fig.suptitle("Complex latent trajectories around evidence transitions (7.1)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_expG_phase_trajectories.png", dpi=160)
    plt.close(fig)


def generalisation_figure(run_dir, out_dir):
    path = run_dir / "generalisation.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    regimes = sorted({r["regime"] for r in rows})
    models = sorted({r["model"] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(models)
    for index, model in enumerate(models):
        values = []
        errors = []
        for regime in regimes:
            accuracies = [
                float(r["accuracy"]) for r in rows
                if r["model"] == model and r["regime"] == regime
            ]
            values.append(np.mean(accuracies))
            errors.append(np.std(accuracies) / np.sqrt(len(accuracies)) if len(accuracies) > 1 else 0)
        positions = np.arange(len(regimes)) + index * width
        ax.bar(positions, values, width=width, label=model, yerr=errors, capsize=2)
    ax.set_xticks(np.arange(len(regimes)) + width * (len(models) - 1) / 2)
    ax.set_xticklabels(regimes, fontsize=8)
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Generalisation to unseen evidence regimes (7.5)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_expG_generalisation.png", dpi=160)
    plt.close(fig)


def effect_size_figure(analysis_dir, out_dir):
    path = analysis_dir / "paired_tests.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rows = [
        r for r in rows
        if r["metric"] in ("accuracy", "step_accuracy", "coverage_at_k")
    ]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    labels = [f"{r['dataset']}: {r['model_a']} − {r['model_b']}" for r in rows]
    effects = [float(r["cohen_d"]) for r in rows]
    colors = ["#4c72b0" if e > 0 else "#c44e52" for e in effects]
    positions = np.arange(len(rows))
    ax.barh(positions, effects, color=colors)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=6)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Cohen's d (paired)")
    ax.set_title("Paired effect sizes on headline metrics")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_expG_effect_sizes.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True,
                        help="analysis/summary_by_model_dataset.csv")
    parser.add_argument("--advanced-run", type=Path, default=None,
                        help="expG-advanced run directory")
    args = parser.parse_args()
    out_dir = REPO_ROOT / "figures" / "experiment_g"
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir = args.summary.parent

    summaries = load_summary(args.summary)
    grouped_accuracy_figure(summaries, out_dir)
    ablation_figure(summaries, out_dir)
    effect_size_figure(analysis_dir, out_dir)
    if args.advanced_run:
        memory_figure(args.advanced_run, out_dir)
        phase_trajectory_figure(args.advanced_run, out_dir)
        generalisation_figure(args.advanced_run, out_dir)
    print(f"figures written to {out_dir}")


if __name__ == "__main__":
    main()
