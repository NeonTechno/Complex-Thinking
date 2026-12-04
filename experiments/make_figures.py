"""Generate publication figures from experiment runs into figures/."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from complex_thinking.analysis import aggregate, collect_rows

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

COLORS = {
    "real": "#1f77b4",
    "real_matched": "#aec7e8",
    "complex": "#d62728",
    "complex_phase": "#2ca02c",
}


def latest(prefix: str) -> Path:
    return max(RUNS.glob(f"{prefix}-*"))


def grouped(path: Path, sweep_key: str, metric: str = "accuracy") -> dict[str, list[tuple[float, float]]]:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(float(row[sweep_key]), row["model"])].append(row)
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (x, model), rows_ in sorted(groups.items()):
        values = np.array([float(r[metric]) for r in rows_])
        series[model].append((x, values.mean(), values.std()))
    return series


def plot_sweep(path: Path, sweep_key: str, xlabel: str, filename: str, metric: str = "accuracy") -> None:
    series = grouped(path, sweep_key, metric)
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, points in series.items():
        xs, means, stds = zip(*sorted(points))
        ax.errorbar(xs, means, yerr=stds, marker="o", capsize=3, label=model, color=COLORS.get(model))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.close(fig)


def bar_chart(rows_source: Path, filename: str, metric: str = "accuracy", title: str = "") -> None:
    rows = collect_rows([rows_source])
    summaries = aggregate(rows, ["model"], [metric, "parameters"])
    names = [e["model"] for e in summaries]
    means = [e[f"{metric}_mean"] for e in summaries]
    stds = [e[f"{metric}_std"] for e in summaries]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(names)), means, yerr=stds, capsize=3,
           color=[COLORS.get(n, "#7f7f7f") for n in names])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.close(fig)


def reliability_diagram(source: Path, filename: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    rows_source = collect_rows([source])
    for ax, model in zip(axes, ["real", "real_matched", "complex", "complex_phase"], strict=True):
        rows = [r for r in rows_source if r["model"] == model]
        conf = np.array([float(r["mean_confidence"]) for r in rows])
        acc = np.array([float(r["accuracy"]) for r in rows])
        ece = np.array([float(r["ece"]) for r in rows])
        ax.bar(["confidence", "accuracy"], [conf.mean(), acc.mean()],
               yerr=[conf.std(), acc.std()], capsize=3, color=["#d62728", "#1f77b4"])
        ax.set_ylim(0, 1)
        ax.set_title(f"{model}\nECE={ece.mean():.3f}")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.close(fig)


def ood_figure(source: Path, filename: str) -> None:
    with (source / "ood.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    models = sorted({r["model"] for r in rows})
    id_means, ood_means = [], []
    for model in models:
        model_rows = [r for r in rows if r["model"] == model]
        id_means.append(np.mean([float(r["id_mean_confidence"]) for r in model_rows]))
        ood_means.append(np.mean([float(r["ood_mean_confidence"]) for r in model_rows]))
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - 0.2, id_means, width=0.4, label="in-distribution (two-moons)")
    ax.bar(x + 0.2, ood_means, width=0.4, label="OOD (spiral)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("mean max confidence")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.close(fig)


def main() -> None:
    plot_sweep(latest("phaseC-robustness") / "noise_sweep.csv", "test_noise",
               "test Gaussian noise sigma", "fig_noise_sweep_accuracy.png")
    plot_sweep(latest("phaseC-robustness") / "noise_sweep.csv", "test_noise",
               "test Gaussian noise sigma", "fig_noise_sweep_nll.png", metric="nll")
    plot_sweep(latest("phaseC-robustness") / "distribution_shift.csv", "shift_x",
               "test distribution shift (x)", "fig_distribution_shift.png")
    bar_chart(latest("phaseA-phase-information"), "fig_phase_ablation_accuracy.png",
              title="Experiment A: two-moons accuracy by representation (20 seeds)")
    bar_chart(latest("phaseE-two_moons"), "fig_generalisation_two_moons.png")
    bar_chart(latest("phaseE-circles"), "fig_generalisation_circles.png")
    bar_chart(latest("phaseE-spiral"), "fig_generalisation_spiral.png")
    reliability_diagram(latest("phaseD-uncertainty"), "fig_uncertainty_summary.png")
    ood_figure(latest("phaseD-uncertainty"), "fig_ood_confidence.png")
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
