"""Aggregation, statistical comparison and plotting for experiment runs."""

import csv
import itertools
import math
from pathlib import Path

import numpy as np
import torch


def load_metrics_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect_rows(sources: list[Path]) -> list[dict]:
    rows = []
    for source in sources:
        if source.is_dir():
            candidate = source / "metrics.csv"
            if candidate.exists():
                rows.extend(load_metrics_csv(candidate))
        elif source.name == "metrics.csv":
            rows.extend(load_metrics_csv(source))
    return rows


def numeric(values: list[str]) -> np.ndarray:
    return np.array([float(v) for v in values], dtype=float)


def aggregate(rows: list[dict], group_keys: list[str], metrics: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(row.get(k, "") for k in group_keys)
        groups.setdefault(key, []).append(row)

    summaries = []
    for key, group in sorted(groups.items()):
        entry = dict(zip(group_keys, key, strict=True))
        entry["n_seeds"] = len(group)
        for metric in metrics:
            values = numeric([row[metric] for row in group])
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            entry[f"{metric}_ci95"] = (
                float(1.96 * values.std(ddof=1) / math.sqrt(len(values)))
                if len(values) > 1
                else 0.0
            )
        summaries.append(entry)
    return summaries


def paired_comparison(
    values_a: np.ndarray, values_b: np.ndarray, permutations: int = 10_000, seed: int = 0
) -> dict:
    """Paired sign-flip permutation test on the mean difference."""
    differences = values_a - values_b
    observed = float(abs(differences.mean()))
    generator = np.random.default_rng(seed)
    signs = generator.choice((-1.0, 1.0), size=(permutations, differences.shape[0]))
    null = np.abs((signs * differences).mean(axis=1))
    p_value = float((np.sum(null >= observed) + 1) / (permutations + 1))
    std = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
    ci_half = float(1.96 * std / math.sqrt(len(differences))) if len(differences) > 1 else 0.0
    cohen_d = float(differences.mean() / std) if std > 0 else 0.0
    return {
        "mean_diff": float(differences.mean()),
        "std_diff": std,
        "ci95_half_width": ci_half,
        "p_value": p_value,
        "cohen_d": cohen_d,
        "n": int(differences.shape[0]),
    }


def holm_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values controlling family-wise error."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for index, (name, p_value) in enumerate(items):
        value = min(1.0, (m - index) * p_value)
        running_max = max(running_max, value)
        adjusted[name] = running_max
    return adjusted


def compare_models(
    rows: list[dict], model_a: str, model_b: str, metrics: list[str], seed: int = 0
) -> dict:
    results = {}
    by_model = {
        model: {int(row["seed"]): row for row in rows if row["model"] == model}
        for model in (model_a, model_b)
    }
    shared = sorted(set(by_model[model_a]) & set(by_model[model_b]))
    for metric in metrics:
        values_a = numeric([by_model[model_a][seed][metric] for seed in shared])
        values_b = numeric([by_model[model_b][seed][metric] for seed in shared])
        results[metric] = paired_comparison(values_a, values_b, seed=seed)
    results["n_shared_seeds"] = len(shared)
    return results


def calibration_bins(logits: torch.Tensor, targets: torch.Tensor, bins: int = 10) -> list[dict]:
    probabilities = torch.softmax(logits, dim=-1)
    confidence, predictions = probabilities.max(dim=-1)
    correct = predictions.eq(targets).float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    output = []
    for lower, upper in itertools.pairwise(edges):
        mask = (confidence > lower) & (confidence <= upper)
        if lower == 0.0:
            mask = mask | (confidence == 0.0)
        if mask.any():
            output.append(
                {
                    "bin_lower": float(lower),
                    "bin_upper": float(upper),
                    "fraction": float(mask.float().mean()),
                    "accuracy": float(correct[mask].mean()),
                    "confidence": float(confidence[mask].mean()),
                }
            )
    return output


def reliability_data(
    logits: torch.Tensor,
    targets: torch.Tensor,
    hidden_magnitude: torch.Tensor | None = None,
    bins: int = 10,
) -> dict:
    data = {"calibration": calibration_bins(logits, targets, bins=bins)}
    if hidden_magnitude is not None:
        probabilities = torch.softmax(logits, dim=-1)
        confidence, predictions = probabilities.max(dim=-1)
        errors = (1.0 - predictions.eq(targets).float()).numpy()
        magnitude = hidden_magnitude.numpy()
        order = np.argsort(magnitude)
        sorted_errors = errors[order]
        n = len(errors)
        error_rate_low = float(sorted_errors[: n // 2].mean())
        error_rate_high = float(sorted_errors[n // 2 :].mean())
        data["magnitude_error_low_half"] = error_rate_low
        data["magnitude_error_high_half"] = error_rate_high
        data["confidence"] = confidence.numpy().tolist()
        data["errors"] = errors.tolist()
        data["magnitude"] = magnitude.tolist()
    return data
