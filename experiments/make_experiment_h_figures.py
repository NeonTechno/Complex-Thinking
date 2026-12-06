"""Experiment H figures - noise geometry, pairing, signals, transforms, latent phase dynamics.

Reads the run directories produced by the H drivers and writes PNG figures
plus a JSON record of the latent-geometry probe into
figures/experiment_h/. Nothing here recomputes models except the latent
probe, which trains one small complex model per dataset at a fixed seed.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from complex_thinking.circular import angular_difference, circular_std
from complex_thinking.data import get_dataset
from complex_thinking.experiment import RunConfig, build_model, set_seed, train_model
from complex_thinking.noise_geometry import (
    NOISE_LEVEL_ORDER,
    NOISE_LEVELS,
    NOISE_TYPES,
    apply_noise,
    to_complex,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = REPO_ROOT / "figures" / "experiment_h"

MODEL_COLORS = {
    "real": "#888888",
    "real_matched": "#444444",
    "complex": "#1f77b4",
    "complex_phase": "#d62728",
    "complex_phase_only": "#ff9896",
    "complex_no_phase": "#aec7e8",
    "real_polar": "#2ca02c",
    "real_polar_matched": "#98df8a",
    "real_group_avg": "#c5b0d5",
}
MODEL_LABELS = {
    "real": "Real MLP",
    "real_matched": "Real MLP (matched)",
    "complex": "Complex MLP",
    "complex_phase": "Complex phase+mag",
    "complex_phase_only": "Complex phase-only",
    "complex_no_phase": "Complex magnitude-only",
    "real_polar": "Real polar features",
    "real_polar_matched": "Real polar (matched)",
    "real_group_avg": "Real group-averaged",
}


def read_metrics(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect_accuracy(rows: list[dict], keys: tuple[str, ...]) -> dict:
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(float(row["accuracy"]))
    return {k: (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else 0.0) for k, v in grouped.items()}


def figure_noise_curves(h1_dir: Path) -> None:
    rows = read_metrics(h1_dir / "metrics.csv")
    datasets = sorted({r["dataset"] for r in rows})
    models = [
        "real",
        "real_matched",
        "complex",
        "complex_phase",
        "complex_phase_only",
        "complex_no_phase",
        "real_polar",
        "real_polar_matched",
    ]
    stats = collect_accuracy(rows, ("dataset", "model", "noise_type", "noise_level"))
    fig, axes = plt.subplots(len(datasets), len(NOISE_TYPES), figsize=(16, 4 * len(datasets)), sharex=True)
    axes = np.atleast_2d(axes)
    for i, dataset in enumerate(datasets):
        for j, noise_type in enumerate(NOISE_TYPES):
            ax = axes[i, j]
            for model in models:
                xs, ys, es = [], [], []
                for level in NOISE_LEVEL_ORDER[1:]:
                    key = (dataset, model, noise_type, level)
                    if key in stats:
                        xs.append(NOISE_LEVELS[level])
                        ys.append(stats[key][0])
                        es.append(stats[key][1])
                ax.errorbar(xs, ys, yerr=es, marker="o", capsize=2, label=model,
                            color=MODEL_COLORS.get(model))
            ax.set_xscale("log")
            ax.set_title(f"{dataset} - {noise_type}")
            ax.set_ylim(0.4, 1.02)
            if i == len(datasets) - 1:
                ax.set_xlabel("perturbation-to-signal energy ratio (log)")
            if j == 0:
                ax.set_ylabel("accuracy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, [MODEL_LABELS.get(l, l) for l in labels], loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Experiment H1: accuracy under energy-matched noise families")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURE_DIR / "h1_noise_curves.png", dpi=150)
    plt.close(fig)


def figure_delta_heatmap(h1_dir: Path) -> None:
    rows = read_metrics(h1_dir / "metrics.csv")
    deltas: dict[tuple, dict[int, float]] = defaultdict(dict)
    for row in rows:
        if row["model"] in ("complex_phase", "real_matched"):
            deltas[(row["dataset"], row["noise_type"], row["noise_level"])].setdefault(row["model"], {})[int(row["seed"])] = float(row["accuracy"])
    labels = []
    matrix = []
    for dataset in ("two_moons", "circles", "spiral"):
        for noise_type in NOISE_TYPES:
            for level in NOISE_LEVEL_ORDER[1:]:
                entry = deltas.get((dataset, noise_type, level), {})
                if "complex_phase" in entry and "real_matched" in entry:
                    shared = sorted(set(entry["complex_phase"]) & set(entry["real_matched"]))
                    diff = np.mean([entry["complex_phase"][s] - entry["real_matched"][s] for s in shared])
                    labels.append(f"{dataset[:4]}\n{noise_type[:5]}\n{level[:4]}")
                    matrix.append(diff)
    fig, ax = plt.subplots(figsize=(16, 3))
    image = ax.imshow(np.array(matrix)[np.newaxis, :], aspect="auto", cmap="RdBu_r", vmin=-0.08, vmax=0.08)
    ax.set_yticks([])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_title("Accuracy delta: complex phase+mag minus matched real (red = phase-aware better)")
    fig.colorbar(image, ax=ax, orientation="vertical")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "h1_delta_heatmap.png", dpi=150)
    plt.close(fig)


def figure_predicted_vs_observed(analysis_dir: Path) -> None:
    config_path = analysis_dir / "configuration_table.json"
    if not config_path.exists():
        return
    payload = json.loads(config_path.read_text())
    table = [row for row in payload["table"] if row["noise_type"] != "clean"]
    predictor = "predictor_phase_over_cartesian"
    xs = [float(row[predictor]) for row in table if predictor in row]
    ys = [float(row["delta_accuracy"]) for row in table if predictor in row]
    names = [f"{row['dataset']}\n{row['noise_type']}\n{row['noise_level']}" for row in table if predictor in row]
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(xs, ys, c=range(len(xs)), cmap="viridis", s=40)
    for i, name in enumerate(names):
        ax.annotate(name.replace("\n", " "), (xs[i], ys[i]), fontsize=5, alpha=0.7)
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_xlabel("noise-geometry statistic: D_phase / D_cartesian")
    ax.set_ylabel("observed accuracy delta (complex phase - matched real)")
    ax.set_title("Experiment H2: can noise geometry predict the phase-aware advantage?")
    fig.colorbar(sc, ax=ax, label="configuration index")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "h2_predicted_vs_observed.png", dpi=150)
    plt.close(fig)


def figure_pairing(h3_dir: Path) -> None:
    rows = read_metrics(h3_dir / "metrics.csv")
    stats = collect_accuracy(rows, ("dataset", "model", "strategy", "condition"))
    datasets = sorted({k[0] for k in stats})
    strategies = sorted({k[2] for k in stats if k[1] in ("complex", "complex_phase")})
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.35
    for ax, dataset in zip(axes, datasets):
        for offset, (model, color) in enumerate(
            (("complex", "#1f77b4"), ("complex_phase", "#d62728"))
        ):
            xs = np.arange(len(strategies)) + (offset - 0.5) * width
            ys = [stats.get((dataset, model, s, "identity"), (np.nan,))[0] for s in strategies]
            es = [stats.get((dataset, model, s, "identity"), (0, 0))[1] for s in strategies]
            ax.bar(xs, ys, width, yerr=es, capsize=2, color=color, alpha=0.8, label=MODEL_LABELS[model])
        unpaired = stats.get((dataset, "real_matched", "unpaired", "identity"))
        if unpaired:
            ax.axhline(unpaired[0], color="#444444", ls="--", lw=1, label=MODEL_LABELS["real_matched"])
        ax.set_xticks(np.arange(len(strategies)))
        ax.set_xticklabels(strategies, rotation=45, ha="right", fontsize=8)
        ax.set_title(dataset)
        if dataset == datasets[0]:
            ax.set_ylabel("accuracy (identity condition)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment H3: the phase-aware advantage depends on how features are paired")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "h3_pairing.png", dpi=150)
    plt.close(fig)


def figure_gunpoint(h4_dir: Path) -> None:
    rows = read_metrics(h4_dir / "metrics.csv")
    stats = collect_accuracy(rows, ("model",))
    order = sorted(stats, key=lambda k: stats[k][0])
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(order))
    ax.bar(xs, [stats[k][0] for k in order], yerr=[stats[k][1] for k in order], capsize=3, color="#1f77b4", alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("test accuracy")
    ax.set_title("Experiment H4: GunPoint representations at matched training budget")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "h4_gunpoint.png", dpi=150)
    plt.close(fig)


def figure_transforms(h5_dir: Path) -> None:
    metrics_path = h5_dir / "metrics.csv"
    if metrics_path.exists():
        rows = read_metrics(metrics_path)
        stats = collect_accuracy(rows, ("dataset", "model", "transform"))
        datasets = sorted({k[0] for k in stats})
        models = [m for m in MODEL_COLORS if m != "real_group_avg"]
        fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, dataset in zip(axes, datasets):
            for model in models:
                angles = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
                xs, ys = [], []
                for angle in angles:
                    key = (dataset, model, f"rot_{angle}")
                    if key in stats:
                        xs.append(angle)
                        ys.append(stats[key][0])
                if xs:
                    ax.plot(xs, ys, marker="o", ms=3, color=MODEL_COLORS[model], label=MODEL_LABELS[model])
            ax.set_title(dataset)
            ax.set_xlabel("held-out rotation (degrees)")
            ax.set_ylim(0.3, 1.02)
        axes[0].set_ylabel("accuracy")
        axes[0].legend(fontsize=7)
        fig.suptitle("Experiment H5a: rotation generalisation of the extended model set")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "h5_rotation_generalisation.png", dpi=150)
        plt.close(fig)

    aug_path = h5_dir / "metrics_augmentation.csv"
    if aug_path.exists():
        rows = read_metrics(aug_path)
        stats = collect_accuracy(rows, ("dataset", "model", "augmented", "transform"))
        datasets = sorted({k[0] for k in stats})
        fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, dataset in zip(axes, datasets):
            for model in ("real", "complex_phase", "real_polar"):
                xs, ys = [], []
                for angle in [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]:
                    key_std = (dataset, model, "False", f"rot_{angle}")
                    key_aug = (dataset, model, "True", f"rot_{angle}")
                    if key_std in stats:
                        xs.append(angle)
                        ys.append(stats[key_std][0])
                if xs:
                    ax.plot(xs, ys, marker="o", ms=3, ls="--", color=MODEL_COLORS[model], label=f"{model} (standard)")
                xs, ys = [], []
                for angle in [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]:
                    key_aug = (dataset, model, "True", f"rot_{angle}")
                    if key_aug in stats:
                        xs.append(angle)
                        ys.append(stats[key_aug][0])
                if xs:
                    ax.plot(xs, ys, marker="s", ms=3, ls="-", color=MODEL_COLORS[model], label=f"{model} (rotation-augmented)")
            ax.set_title(dataset)
            ax.set_xlabel("held-out rotation (degrees)")
            ax.set_ylim(0.3, 1.02)
        axes[0].set_ylabel("accuracy")
        axes[0].legend(fontsize=6)
        fig.suptitle("Experiment H5b: rotation augmentation - accuracy/robustness trade-off")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "h5_augmentation_tradeoff.png", dpi=150)
        plt.close(fig)


def latent_geometry_probe(dataset: str = "two_moons", seed: int = 0, output_json: bool = True) -> dict:
    """Train one complex_phase model and probe hidden phase/magnitude dynamics."""
    set_seed(seed)
    config = RunConfig(dataset=dataset, epochs=100, width=32, depth=2)
    x_train, y_train, x_test, _ = get_dataset(dataset, seed, **config.dataset_kwargs())
    model = build_model("complex_phase", config, in_features=2)
    train_model(model, x_train, y_train, epochs=100, learning_rate=1e-3)
    model.eval()

    def hidden_states(x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        phases, magnitudes = [], []
        current = model.encode_input(x)
        with torch.no_grad():
            for block in model.layers:
                current = block(current)
                phases.append(torch.angle(current))
                magnitudes.append(torch.abs(current))
        return phases, magnitudes

    clean_phases, clean_magnitudes = hidden_states(x_test)
    probe: dict = {"dataset": dataset, "seed": seed, "noise_conditions": {}}
    z_clean = to_complex(x_test)
    for noise_type in NOISE_TYPES:
        for level in NOISE_LEVEL_ORDER[1:]:
            generator = torch.Generator().manual_seed(seed + 130_000)
            z_noisy = apply_noise(z_clean, noise_type, NOISE_LEVELS[level], generator=generator)
            x_eval = torch.stack((z_noisy.real, z_noisy.imag), dim=-1)
            phases, magnitudes = hidden_states(x_eval)
            probe["noise_conditions"].setdefault(noise_type, {})[level] = {
                "input_phase_stability": float(
                    torch.exp(1j * (torch.angle(z_noisy) - torch.angle(z_clean))).mean().abs()
                ),
                "hidden_phase_deviation_std": [
                    float(circular_std(angular_difference(p, p_clean).reshape(-1)))
                    for p, p_clean in zip(phases, clean_phases, strict=True)
                ],
                "hidden_magnitude_relative_change": [
                    float((m - m_clean).abs().mean() / m_clean.mean())
                    for m, m_clean in zip(magnitudes, clean_magnitudes, strict=True)
                ],
            }
    if output_json:
        out = REPO_ROOT / "results" / "experiment_h" / f"latent_geometry_probe_{dataset}.json"
        out.write_text(json.dumps(probe, indent=2))
    return probe


def figure_latent_geometry(probe: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    levels = NOISE_LEVEL_ORDER[1:]
    ax = axes[0]
    for index, noise_type in enumerate(NOISE_TYPES):
        ys = [
            probe["noise_conditions"][noise_type][level]["hidden_phase_deviation_std"][0]
            for level in levels
        ]
        ax.plot(range(len(levels)), ys, marker="o", color=f"C{index}", label=f"{noise_type}: layer 1")
        ys = [
            probe["noise_conditions"][noise_type][level]["hidden_phase_deviation_std"][-1]
            for level in levels
        ]
        ax.plot(range(len(levels)), ys, marker="s", ls="--", color=f"C{index}", label=f"{noise_type}: last layer")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, fontsize=8)
    ax.set_ylabel("circular std of hidden phase deviation (rad)")
    ax.legend(fontsize=6)
    ax = axes[1]
    for index, noise_type in enumerate(NOISE_TYPES):
        ys = [
            probe["noise_conditions"][noise_type][level]["hidden_magnitude_relative_change"][0]
            for level in levels
        ]
        ax.plot(range(len(levels)), ys, marker="o", color=f"C{index}", label=f"{noise_type}: layer 1")
        ys = [
            probe["noise_conditions"][noise_type][level]["hidden_magnitude_relative_change"][-1]
            for level in levels
        ]
        ax.plot(range(len(levels)), ys, marker="s", ls="--", color=f"C{index}", label=f"{noise_type}: last layer")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, fontsize=8)
    ax.set_ylabel("relative hidden magnitude change")
    ax.legend(fontsize=6)
    fig.suptitle(f"Experiment H6: hidden phase/magnitude dynamics under matched-energy noise ({probe['dataset']})")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "h6_latent_phase_dynamics.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h1-run-dir", default="results/runs/H1-main-20seed")
    parser.add_argument("--h2-analysis-dir", default="results/experiment_h/analysis/H2-predictor-H1main")
    parser.add_argument("--h3-run-dir", default="results/runs/H3-pairing-20seed")
    parser.add_argument("--h4-run-dir", default="results/runs/H4-gunpoint-20seed")
    parser.add_argument("--h5-run-dir", default="results/runs/H5-transforms-20seed")
    parser.add_argument("--skip-latent-probe", action="store_true")
    args = parser.parse_args()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if Path(args.h1_run_dir).exists():
        figure_noise_curves(Path(args.h1_run_dir))
        figure_delta_heatmap(Path(args.h1_run_dir))
    if Path(args.h2_analysis_dir).exists():
        figure_predicted_vs_observed(Path(args.h2_analysis_dir))
    if Path(args.h3_run_dir).exists():
        figure_pairing(Path(args.h3_run_dir))
    if Path(args.h4_run_dir).exists():
        figure_gunpoint(Path(args.h4_run_dir))
    h5_dir = Path(args.h5_run_dir)
    if (h5_dir / "metrics.csv").exists() or (h5_dir / "metrics_augmentation.csv").exists():
        figure_transforms(h5_dir)
    if not args.skip_latent_probe:
        for dataset in ("two_moons", "spiral"):
            probe = latent_geometry_probe(dataset=dataset)
            figure_latent_geometry(probe)
            (FIGURE_DIR / f"h6_latent_phase_dynamics_{dataset}.png").write_bytes(
                (FIGURE_DIR / "h6_latent_phase_dynamics.png").read_bytes()
            )
    print(f"[H6] figures written to {FIGURE_DIR}")


if __name__ == "__main__":
    sys.exit(main())
