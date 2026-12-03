"""Synthetic datasets for controlled pilot experiments."""

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split


def make_moons_split(
    seed: int,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    test_size: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a stratified split; test features receive a separately controlled noise level."""
    if train_noise < 0 or test_noise < 0:
        raise ValueError("Noise levels must be non-negative.")
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20.")

    x, y = make_moons(n_samples=n_samples, noise=train_noise, random_state=seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Rebuild the held-out distribution at the requested test noise, using the same
    # deterministic underlying split indices and an independent noise generator.
    clean_x, clean_y = make_moons(n_samples=n_samples, noise=0.0, random_state=seed)
    _, clean_test_x, _, clean_test_y = train_test_split(
        clean_x, clean_y, test_size=test_size, random_state=seed, stratify=clean_y
    )
    rng = np.random.default_rng(seed + 10_000)
    x_test = clean_test_x + rng.normal(0.0, test_noise, size=clean_test_x.shape)
    y_test = clean_test_y

    return (
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
