"""Matplotlib plotting helpers."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(histories: dict[str, list[float]], path: str, ylabel: str = "loss") -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, history in histories.items():
        ax.plot(history, label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_noise_sweep(noise_levels: np.ndarray, fidelities: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(noise_levels, np.mean(fidelities, axis=-1), np.std(fidelities, axis=-1),
                marker="o", capsize=3)
    ax.set_xlabel("noise level")
    ax.set_ylabel("fidelity / value")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_measurement_distribution(counts: dict[str, float], path: str, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = list(counts.keys())
    values = [counts[k] for k in keys]
    ax.bar(keys, values)
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
