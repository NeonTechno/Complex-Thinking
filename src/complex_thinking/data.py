"""Synthetic datasets for controlled experiments."""

import numpy as np
import torch
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split


def _to_tensors(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )


def make_moons_split(
    seed: int,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    test_size: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-moons; the held-out set is regenerated at a controlled test noise level."""
    if train_noise < 0 or test_noise < 0:
        raise ValueError("Noise levels must be non-negative.")
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20.")

    x, y = make_moons(n_samples=n_samples, noise=train_noise, random_state=seed)
    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    clean_x, clean_y = make_moons(n_samples=n_samples, noise=0.0, random_state=seed)
    _, x_test, _, y_test = train_test_split(
        clean_x, clean_y, test_size=test_size, random_state=seed, stratify=clean_y
    )
    rng = np.random.default_rng(seed + 10_000)
    x_test = x_test + rng.normal(0.0, test_noise, size=x_test.shape)

    return _to_tensors(x_train, y_train, x_test, y_test)


def make_circles_split(
    seed: int,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    test_size: float = 0.25,
    factor: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concentric circles; the held-out set is regenerated at a controlled test noise."""
    x, y = make_circles(n_samples=n_samples, noise=train_noise, random_state=seed, factor=factor)
    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    clean_x, clean_y = make_circles(
        n_samples=n_samples, noise=0.0, random_state=seed, factor=factor
    )
    _, x_test, _, y_test = train_test_split(
        clean_x, clean_y, test_size=test_size, random_state=seed, stratify=clean_y
    )
    rng = np.random.default_rng(seed + 10_000)
    x_test = x_test + rng.normal(0.0, test_noise, size=x_test.shape)

    return _to_tensors(x_train, y_train, x_test, y_test)


def make_spiral_split(
    seed: int,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    test_size: float = 0.25,
    turns: float = 1.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-arm spiral; a harder nonlinear boundary than two-moons."""
    if n_samples % 2 != 0:
        n_samples += 1
    rng = np.random.default_rng(seed)
    n_per_class = n_samples // 2
    theta = np.sqrt(rng.uniform(0.0, 1.0, n_per_class)) * turns * 2 * np.pi
    radius = theta / (turns * 2 * np.pi) * 3.0

    def arm(delta: float) -> np.ndarray:
        angle = theta + delta
        points = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1)
        return points + rng.normal(0.0, train_noise, size=points.shape)

    x = np.concatenate((arm(0.0), arm(np.pi)), axis=0)
    y = np.concatenate((np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)))
    permutation = rng.permutation(n_samples)
    x, y = x[permutation], y[permutation]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    test_rng = np.random.default_rng(seed + 10_000)
    x_test = x_test + test_rng.normal(0.0, test_noise, size=x_test.shape)

    return _to_tensors(x_train, y_train, x_test, y_test)


def make_conflict_split(
    seed: int,
    conflict_probability: float = 0.4,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    test_size: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Four-feature dataset where two two-dimensional views disagree.

    View 1 (features 0, 1) is a two-moons rendering of the true label. View 2
    (features 2, 3) is a two-moons rendering of a label that is flipped with
    probability ``conflict_probability``. A model must learn to trust view 1
    and discount view 2 as conflict increases.
    """
    if not 0.0 <= conflict_probability <= 1.0:
        raise ValueError("conflict_probability must be in [0, 1].")
    x1, y = make_moons(n_samples=n_samples, noise=train_noise, random_state=seed)
    rng = np.random.default_rng(seed + 777)
    flip = rng.uniform(size=n_samples) < conflict_probability
    y_view2 = np.where(flip, 1 - y, y)
    x_view2 = _sample_moons_for_labels(y_view2, seed + 500, train_noise)
    x = np.concatenate((x1, x_view2), axis=1)

    indices = np.arange(n_samples)
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=y
    )
    test_rng = np.random.default_rng(seed + 10_000)
    x_test = x[test_idx] + test_rng.normal(0.0, test_noise, size=x[test_idx].shape)
    x_train = x[train_idx]

    return _to_tensors(x_train, y[train_idx], x_test, y[test_idx])


def _sample_moons_for_labels(labels: np.ndarray, seed: int, noise: float) -> np.ndarray:
    """Generate moon points whose labels match ``labels`` exactly."""
    rng = np.random.default_rng(seed)
    points = np.empty((labels.shape[0], 2), dtype=float)
    for label in (0, 1):
        mask = labels == label
        count = int(mask.sum())
        if count == 0:
            continue
        theta = rng.uniform(0.0, np.pi, count)
        if label == 0:
            xs = np.cos(theta)
            ys = np.sin(theta)
        else:
            xs = 1.0 - np.cos(theta)
            ys = 0.5 - np.sin(theta)
        points[mask, 0] = xs + rng.normal(0.0, noise, count)
        points[mask, 1] = ys + rng.normal(0.0, noise, count)
    return points


def make_blobs_shift_split(
    seed: int,
    train_noise: float = 0.15,
    shift: tuple[float, float] = (1.0, 0.0),
    n_samples: int = 2400,
    test_size: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gaussian blobs whose test set is shifted to create a distribution shift."""
    x, y = make_blobs(
        n_samples=n_samples,
        centers=((-1.5, -1.0), (1.5, 1.0)),
        cluster_std=train_noise * 2.0,
        random_state=seed,
    )
    y = y.astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    x_test = x_test + np.asarray(shift)
    return _to_tensors(x_train, y_train, x_test, y_test)


def make_quadrants_split(
    seed: int,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    test_size: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gaussian quadrant (XOR) dataset: label = sign(x) XOR sign(y).

    Chosen for the phase-geometry experiments because its label structure is
    exactly preserved under 180-degree rotation but *flipped* by 90-degree
    rotations and by reflections. A model that conflates coordinate
    transformations with label changes is therefore maximally exposed on this
    dataset, while paired-label evaluation still measures pure representation
    brittleness.
    """
    if train_noise < 0 or test_noise < 0:
        raise ValueError("Noise levels must be non-negative.")
    rng = np.random.default_rng(seed)
    n_per_quadrant = n_samples // 4
    centers = ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
    xs, ys = [], []
    for index, (cx, cy) in enumerate(centers):
        points = rng.normal(0.0, 1.0, size=(n_per_quadrant, 2)) * train_noise * 2.0
        points[:, 0] += cx
        points[:, 1] += cy
        xs.append(points)
        label = index % 2
        ys.append(np.full(n_per_quadrant, label, dtype=int))
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    permutation = rng.permutation(x.shape[0])
    x, y = x[permutation], y[permutation]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    test_rng = np.random.default_rng(seed + 10_000)
    x_test = x_test + test_rng.normal(0.0, test_noise, size=x_test.shape)
    return _to_tensors(x_train, y_train, x_test, y_test)


DATASETS = {
    "two_moons": make_moons_split,
    "quadrants": make_quadrants_split,
    "circles": make_circles_split,
    "spiral": make_spiral_split,
    "conflict": make_conflict_split,
    "blobs_shift": make_blobs_shift_split,
}


def get_dataset(name: str, seed: int, **kwargs):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Choose from {sorted(DATASETS)}.")
    return DATASETS[name](seed, **kwargs)


def corrupt_features(
    x: torch.Tensor, mode: str, severity: float = 1.0, seed: int = 0
) -> torch.Tensor:
    """Apply a controlled corruption to a batch of inputs."""
    if mode == "none" or severity == 0.0:
        return x
    generator = torch.Generator().manual_seed(seed)
    corrupted = x.clone()
    if mode == "gaussian":
        noise = torch.randn(x.shape, generator=generator) * severity * 0.35
        return corrupted + noise
    if mode == "zero_feature0":
        corrupted[:, 0] = 0.0
        return corrupted
    if mode == "zero_feature1":
        corrupted[:, 1] = 0.0
        return corrupted
    if mode == "swap_features":
        corrupted = corrupted[:, [1, 0]]
        return corrupted
    if mode == "scale":
        return corrupted * severity
    raise ValueError(f"Unknown corruption mode: {mode}")
