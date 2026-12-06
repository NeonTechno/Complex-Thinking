"""Feature-pairing strategies for complex-valued models in higher dimensions.

A complex-valued model consumes pairs of real features (a, b) as the complex
number a + i b. When the input dimension is larger than two, the choice of
which features to pair is a free design parameter that Experiment F never
had to confront. This module makes the pairing explicit and comparable:

- ``adjacent``:    (0, 1), (2, 3), ...   the default implicit pairing.
- ``strided``:     (0, K/2), (1, K/2+1), ...
- ``random``:      a seeded random permutation, then adjacent pairing.
- ``domain``:      pairing derived from domain structure supplied by the
                   caller (e.g. two views of the same object).
- ``correlation``: greedy pairing of features by maximal absolute Pearson
                   correlation estimated on training data.
- ``orthogonal``:  a seeded orthogonal (Haar-like) rotation of the feature
                   space, then adjacent pairing.
- ``pca``:         principal-component rotation, then adjacent pairing.

All index-based strategies return a permutation-free index tensor of shape
[2, n_pairs]; the "learned" strategy is implemented as a real linear
projection followed by complex formation (see ``LearnedPairingMLP``).
"""

import torch

PAIRING_STRATEGIES = (
    "adjacent",
    "strided",
    "random",
    "domain",
    "correlation",
    "orthogonal",
    "pca",
)


def _validate(x: torch.Tensor) -> int:
    if x.ndim != 2 or x.shape[1] % 2 != 0:
        raise ValueError("Number of features must be even to form complex pairs.")
    return x.shape[1]


def pairing_indices(
    strategy: str,
    n_features: int,
    seed: int = 0,
    domain_pairs: list[tuple[int, int]] | None = None,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return an int64 tensor of shape [2, n_pairs]: (first, second) per pair."""
    if strategy == "adjacent":
        first = torch.arange(0, n_features, 2)
        return torch.stack((first, first + 1))
    if strategy == "strided":
        half = n_features // 2
        return torch.stack((torch.arange(half), torch.arange(half, n_features)))
    if strategy == "random":
        generator = torch.Generator().manual_seed(seed + 60_000)
        permutation = torch.randperm(n_features, generator=generator)
        return torch.stack((permutation[0::2], permutation[1::2]))
    if strategy == "domain":
        if domain_pairs is None:
            raise ValueError("domain strategy requires domain_pairs.")
        first = torch.tensor([pair[0] for pair in domain_pairs], dtype=torch.int64)
        second = torch.tensor([pair[1] for pair in domain_pairs], dtype=torch.int64)
        return torch.stack((first, second))
    if strategy == "correlation":
        if reference is None:
            raise ValueError("correlation strategy requires a reference batch.")
        return correlation_pairing(reference, seed=seed)
    if strategy == "orthogonal":
        first = torch.arange(0, n_features, 2)
        return torch.stack((first, first + 1))
    if strategy == "pca":
        if reference is None:
            raise ValueError("pca strategy requires a reference batch.")
        centered = reference - reference.mean(dim=0, keepdim=True)
        _, _, _vt = torch.linalg.svd(centered, full_matrices=False)
        first = torch.arange(0, n_features, 2)
        return torch.stack((first, first + 1))
    raise ValueError(f"Unknown pairing strategy: {strategy}")


def correlation_pairing(reference: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Greedy pairing by maximal absolute Pearson correlation.

    Used for the domain-informed strategy when no explicit domain structure
    exists: correlated features plausibly belong to the same underlying
    complex coordinate.
    """
    n_features = _validate(reference)
    centered = reference - reference.mean(dim=0, keepdim=True)
    std = centered.std(dim=0).clamp(min=1e-12)
    corr = (centered / std).T @ (centered / std) / reference.shape[0]
    corr = corr.abs().fill_diagonal_(0.0)
    remaining = list(range(n_features))
    pairs: list[tuple[int, int]] = []
    cov = corr.clone()
    generator = torch.Generator().manual_seed(seed + 80_000)
    while len(remaining) > 1:
        sub = cov[torch.tensor(remaining)][:, torch.tensor(remaining)]
        flat = sub.argmax()
        i, j = divmod(int(flat), sub.shape[1])
        a, b = remaining[i], remaining[j]
        if sub[i, j] == 0.0:
            perm = torch.randperm(len(remaining), generator=generator)
            a, b = remaining[perm[0].item()], remaining[perm[1].item()]
        pairs.append((a, b))
        remaining.remove(a)
        remaining.remove(b)
    first = torch.tensor([pair[0] for pair in pairs], dtype=torch.int64)
    second = torch.tensor([pair[1] for pair in pairs], dtype=torch.int64)
    return torch.stack((first, second))


def apply_pairing(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Reorder features so adjacent pairs follow the given pairing plan."""
    order = torch.stack((indices[0], indices[1]), dim=1).reshape(-1)
    return x[:, order]


def orthogonal_transform(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Apply a seeded orthogonal rotation to the feature space."""
    generator = torch.Generator().manual_seed(seed + 70_000)
    raw = torch.randn(x.shape[1], x.shape[1], generator=generator)
    q, _ = torch.linalg.qr(raw)
    return x @ q


def pca_transform(x: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Project onto principal components; returns (transformed, components)."""
    del seed
    centered = x - x.mean(dim=0, keepdim=True)
    _, _, vt = torch.linalg.svd(centered, full_matrices=False)
    return centered @ vt.T, vt
