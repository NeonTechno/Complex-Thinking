"""Figures for Experiment F (phase geometry and coordinate invariance).

Generates, from a phaseF-* run directory plus freshly trained probe models:

  - fig_phaseF_rotation_curves.png     accuracy vs rotation angle per model/dataset
  - fig_phaseF_scale_curves.png        accuracy vs scale factor
  - fig_phaseF_combined_bars.png       accuracy under combined transformations
  - fig_phaseF_degradation_heat.png    accuracy drop by transform family per model
  - fig_phaseF_decision_boundaries_<dataset>.png
                                       decision boundaries at several rotation angles
  - fig_phaseF_phase_representation_<dataset>.png
                                       hidden-state phase/magnitude under rotation
  - fig_phaseF_calibration_<dataset>.png
                                       reliability diagrams, identity vs rotated

Figures are saved to figures/. Models for the boundary/representation probes are
retrained with the fixed protocol seed so the figures are reproducible.
"""

import argparse
import csv
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from complex_thinking.data import get_dataset
from complex_thinking.experiment import (
    RunConfig,
    build_model,
    set_seed,
    train_model,
)
from complex_thinking.transforms import rotate

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES = REPO_ROOT / "figures"

MODELS_TO_PLOT = [
    "real",
    "real_matched",
    "complex",
    "complex_phase",
    "complex_phase_only",
    "complex_no_phase",
    "complex_input_zero_phase",
    "real_group_avg",
]
MODEL_LABELS = {
    "real": "Real MLP",
    "real_matched": "Real MLP (matched)",
    "complex": "Complex MLP",
    "complex_phase": "Complex phase (log|z|,cos,sin)",
    "complex_phase_only": "Complex phase (cos,sin)",
    "complex_no_phase": "Magnitude only",
    "complex_input_zero_phase": "Phase ablated",
    "real_group_avg": "Group-averaged (invariant)",
}
COLORS = {
    "real": "#444444",
    "real_matched": "#777777",
    "complex": "#1f77b4",
    "complex_phase": "#d62728",
    "complex_phase_only": "#ff9896",
    "complex_no_phase": "#2ca02c",
    "complex_input_zero_phase": "#9467bd",
    "real_group_avg": "#ff7f0e",
}


def load_run(run_dir: Path) -> dict:
    rows = list(csv.DictReader((run_dir / "metrics.csv").open(encoding="utf-8")))
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["dataset"], row["setting"], row["model"], row["transform"])
        grouped[key][int(row["seed"])] = float(row["accuracy"])
    return grouped


def curve_values(curves: dict, dataset: str, setting: str, model: str, transform: str):
    seeds = curves.get((dataset, setting, model, transform))
    if not seeds:
        return None
    values = np.array([seeds[s] for s in sorted(seeds)])
    return values


def plot_rotation_curves(curves: dict, datasets: list[str]) -> None:
    figure, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, dataset in zip(axes, datasets):
        for model in MODELS_TO_PLOT:
            transforms = sorted(
                key[3]
                for key in curves
                if key[0] == dataset
                and key[1] == "unseen_rotation"
                and key[2] == model
                and key[3].startswith("rot_")
            )
            if not transforms:
                continue
            angles = np.array([float(t.replace("rot_", "").replace("deg", "")) for t in transforms])
            means = np.array(
                [
                    curve_values(curves, dataset, "unseen_rotation", model, t).mean()
                    for t in transforms
                ]
            )
            stds = np.array(
                [
                    curve_values(curves, dataset, "unseen_rotation", model, t).std(ddof=1)
                    for t in transforms
                ]
            )
            order = np.argsort(angles)
            color = COLORS.get(model)
            ax.plot(angles[order], means[order], label=MODEL_LABELS.get(model, model), color=color)
            ax.fill_between(
                angles[order], (means - stds)[order], (means + stds)[order], alpha=0.12, color=color
            )
        ax.set_title(dataset)
        ax.set_xlabel("input rotation angle (degrees)")
        ax.set_ylim(0.3, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=7, loc="lower left")
    figure.suptitle("Accuracy under unseen input rotations (trained at 0 degrees)")
    figure.tight_layout()
    figure.savefig(FIGURES / "fig_phaseF_rotation_curves.png", dpi=160)
    plt.close(figure)


def plot_scale_curves(curves: dict, datasets: list[str]) -> None:
    figure, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, dataset in zip(axes, datasets):
        for model in MODELS_TO_PLOT:
            transforms = sorted(
                key[3]
                for key in curves
                if key[0] == dataset
                and key[1] == "unseen_scale"
                and key[2] == model
                and key[3].startswith("scale_")
            )
            if not transforms:
                continue
            scales = np.array([float(t.replace("scale_", "")) for t in transforms])
            means = np.array(
                [curve_values(curves, dataset, "unseen_scale", model, t).mean() for t in transforms]
            )
            stds = np.array(
                [
                    curve_values(curves, dataset, "unseen_scale", model, t).std(ddof=1)
                    for t in transforms
                ]
            )
            order = np.argsort(scales)
            color = COLORS.get(model)
            ax.plot(scales[order], means[order], label=MODEL_LABELS.get(model, model), color=color)
            ax.fill_between(
                scales[order], (means - stds)[order], (means + stds)[order], alpha=0.12, color=color
            )
        ax.axvline(1.0, color="k", lw=0.8, ls="--", alpha=0.5)
        ax.set_title(dataset)
        ax.set_xlabel("uniform scale factor")
        ax.set_ylim(0.3, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=7, loc="lower left")
    figure.suptitle("Accuracy under unseen uniform scaling (trained at scale 1.0)")
    figure.tight_layout()
    figure.savefig(FIGURES / "fig_phaseF_scale_curves.png", dpi=160)
    plt.close(figure)


def plot_combined_bars(curves: dict, datasets: list[str]) -> None:
    figure, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    spec_names = [
        "identity",
        "rot45_scale1.25_shift0.3-0.2",
        "rot90_scale0.75_shift-0.3_0.2",
        "rot135_scale1.5_shift0.5_0.5",
    ]
    spec_labels = [
        "identity",
        "rot45\nscale1.25\nshift",
        "rot90\nscale0.75\nshift",
        "rot135\nscale1.5\nshift",
    ]
    width = 0.1
    for ax, dataset in zip(axes, datasets):
        for index, model in enumerate(MODELS_TO_PLOT):
            means, stds = [], []
            for spec in spec_names:
                values = curve_values(curves, dataset, "combined_shift", model, spec)
                means.append(values.mean() if values is not None else np.nan)
                stds.append(values.std(ddof=1) if values is not None and len(values) > 1 else 0.0)
            positions = np.arange(len(spec_names)) + (index - len(MODELS_TO_PLOT) / 2) * width
            ax.bar(
                positions,
                means,
                width=width,
                label=MODEL_LABELS.get(model, model),
                color=COLORS.get(model),
            )
            ax.errorbar(
                positions, means, yerr=stds, fmt="none", ecolor="#333333", elinewidth=0.6, alpha=0.5
            )
        ax.set_xticks(np.arange(len(spec_names)))
        ax.set_xticklabels(spec_labels, fontsize=7)
        ax.set_title(dataset)
        ax.set_ylim(0.2, 1.02)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=6, ncol=2, loc="lower left")
    figure.suptitle("Accuracy under combined rotation + scaling + translation")
    figure.tight_layout()
    figure.savefig(FIGURES / "fig_phaseF_combined_bars.png", dpi=160)
    plt.close(figure)


def plot_degradation_heat(curves: dict, datasets: list[str]) -> None:
    drop_keys = [
        ("rot_90deg", "rot 90", "unseen_rotation"),
        ("rot_180deg", "rot 180", "unseen_rotation"),
        ("rot_270deg", "rot 270", "unseen_rotation"),
        ("reflect_x", "reflect x", "single_transforms"),
        ("permute_xy", "permute", "single_transforms"),
        ("anisotropic_sx1.5", "aniso x1.5", "single_transforms"),
        ("scale_0.5", "scale 0.5", "unseen_scale"),
        ("scale_2", "scale 2", "unseen_scale"),
    ]
    figure, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.4))
    axes = np.atleast_1d(axes)
    for ax, dataset in zip(axes, datasets):
        matrix = []
        for model in MODELS_TO_PLOT:
            identity = curve_values(curves, dataset, "same_distribution", model, "identity")
            row = []
            for transform, _, setting in drop_keys:
                value = curve_values(curves, dataset, setting, model, transform)
                if identity is not None and value is not None:
                    row.append(identity.mean() - value.mean())
                else:
                    row.append(np.nan)
            matrix.append(row)
        matrix = np.array(matrix)
        image = ax.imshow(matrix, cmap="Reds", vmin=0, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(drop_keys)))
        ax.set_xticklabels(
            [label for _, label, _ in drop_keys], rotation=45, ha="right", fontsize=8
        )
        ax.set_yticks(range(len(MODELS_TO_PLOT)))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in MODELS_TO_PLOT], fontsize=8)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if not np.isnan(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(dataset)
        figure.colorbar(image, ax=ax, fraction=0.046)
    figure.suptitle("Accuracy drop from identity (higher = less robust)")
    figure.tight_layout()
    figure.savefig(FIGURES / "fig_phaseF_degradation_heat.png", dpi=160)
    plt.close(figure)


def probe_models(dataset: str, seed: int = 0):
    config = RunConfig(dataset=dataset, epochs=100)
    set_seed(seed)
    x_train, y_train, x_test, y_test = get_dataset(dataset, seed, **config.dataset_kwargs())
    trained = {}
    for model_name in ("real", "complex_phase"):
        set_seed(seed)
        model = build_model(model_name, config, in_features=2)
        train_model(
            model, x_train, y_train, epochs=config.epochs, learning_rate=config.learning_rate
        )
        model.eval()
        trained[model_name] = model
    return trained, x_test, y_test


def plot_decision_boundaries(dataset: str) -> None:
    trained, _, _ = probe_models(dataset)
    angles = [0.0, 45.0, 90.0, 180.0, 270.0]
    grid = torch.tensor(
        [(a, b) for a in np.linspace(-3, 3, 120) for b in np.linspace(-3, 3, 120)],
        dtype=torch.float32,
    )
    figure, axes = plt.subplots(
        len(trained), len(angles), figsize=(3.0 * len(angles), 3.2 * len(trained))
    )
    with torch.no_grad():
        for row, (model_name, model) in enumerate(trained.items()):
            for column, degrees in enumerate(angles):
                grid_rotated = rotate(grid, degrees)
                probabilities = torch.softmax(model(grid_rotated), dim=-1)[:, 1]
                image = probabilities.reshape(120, 120).T.numpy()
                ax = axes[row, column]
                ax.imshow(
                    image, origin="lower", extent=[-3, 3, -3, 3], cmap="RdBu_r", vmin=0, vmax=1
                )
                ax.set_title(f"{model_name} | input rotated {degrees:g} deg", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
    figure.suptitle(f"Decision boundaries evaluated on rotated inputs ({dataset})")
    figure.tight_layout()
    figure.savefig(FIGURES / f"fig_phaseF_decision_boundaries_{dataset}.png", dpi=160)
    plt.close(figure)


def plot_phase_representation(dataset: str) -> None:
    trained, x_test, _ = probe_models(dataset)
    model = trained["complex_phase"]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    angles = [0.0, 90.0, 180.0]
    with torch.no_grad():
        for column, degrees in enumerate(angles):
            hidden = model.layers(model.encode_input(rotate(x_test, degrees)))
            phase = torch.angle(hidden)
            magnitude = torch.abs(hidden)
            ax_phase = axes[0, column]
            ax_phase.hist(phase.flatten().numpy(), bins=72, color="#1f77b4", alpha=0.75)
            ax_phase.set_title(f"hidden phase | rot {degrees:g} deg", fontsize=9)
            ax_phase.set_xlim(-math.pi, math.pi)
            ax_mag = axes[1, column]
            ax_mag.hist(magnitude.flatten().numpy(), bins=60, color="#d62728", alpha=0.75)
            ax_mag.set_title(f"hidden magnitude | rot {degrees:g} deg", fontsize=9)
    figure.suptitle(
        f"Hidden-state phase and magnitude distributions under input rotation ({dataset})"
    )
    figure.tight_layout()
    figure.savefig(FIGURES / f"fig_phaseF_phase_representation_{dataset}.png", dpi=160)
    plt.close(figure)


def plot_calibration(dataset: str) -> None:
    import torch.nn.functional as F

    trained, x_test, y_test = probe_models(dataset)
    figure, axes = plt.subplots(2, len(trained), figsize=(4.2 * len(trained), 7.4), squeeze=False)
    with torch.no_grad():
        for column, (model_name, model) in enumerate(trained.items()):
            for row, degrees in enumerate([0.0, 90.0]):
                logits = model(rotate(x_test, degrees))
                probabilities = F.softmax(logits, dim=-1)
                confidence, predictions = probabilities.max(dim=-1)
                correct = predictions.eq(y_test).float()
                edges = np.linspace(0, 1, 11)
                accs, confs = [], []
                for lo, hi in itertools.pairwise(edges):
                    mask = (confidence > lo) & (confidence <= hi)
                    if mask.any():
                        accs.append(correct[mask].mean().item())
                        confs.append(confidence[mask].mean().item())
                ax = axes[row][column]
                ax.plot([0, 1], [0, 1], "k--", lw=0.8)
                ax.plot(confs, accs, "o-", color=COLORS.get(model_name), ms=4)
                ax.set_title(f"{model_name} | rot {degrees:g} deg", fontsize=9)
                ax.set_xlabel("confidence")
                ax.set_ylabel("accuracy")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.grid(alpha=0.3)
    figure.suptitle(f"Reliability diagrams under rotation ({dataset})")
    figure.tight_layout()
    figure.savefig(FIGURES / f"fig_phaseF_calibration_{dataset}.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None, help="phaseF run directory name")
    parser.add_argument("--datasets", default="two_moons,circles,spiral,quadrants")
    parser.add_argument("--skip-probes", action="store_true")
    args = parser.parse_args()

    FIGURES.mkdir(exist_ok=True)
    if args.run:
        run_dir = REPO_ROOT / "results" / "runs" / args.run
    else:
        candidates = sorted(
            p
            for p in (REPO_ROOT / "results" / "runs").glob("phaseF-*")
            if p.is_dir() and "smoke" not in p.name
        )
        if not candidates:
            raise SystemExit("No phaseF-* run directory found.")
        run_dir = candidates[-1]
    print(f"Using run: {run_dir.name}")

    curves = load_run(run_dir)
    datasets = args.datasets.split(",")
    plot_rotation_curves(curves, datasets)
    plot_scale_curves(curves, datasets)
    plot_combined_bars(curves, datasets)
    plot_degradation_heat(curves, datasets)
    if not args.skip_probes:
        for dataset in datasets:
            plot_decision_boundaries(dataset)
            plot_phase_representation(dataset)
            plot_calibration(dataset)
    print("Figures written to figures/")


if __name__ == "__main__":
    sys.exit(main())
