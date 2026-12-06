"""Reproducibility and analysis-protocol tests for Experiment H."""

import csv

import torch

from experiments.experiment_h.feature_pairing import run_job as run_pairing_job
from experiments.experiment_h.noise_geometry_analysis import build_configuration_table
from experiments.experiment_h.radial_angular_noise import run_job as run_noise_job


def test_h1_job_is_deterministic_for_fixed_seed():
    payload = {
        "dataset": "two_moons",
        "seed": 900,
        "models": ["real", "complex_phase"],
        "epochs": 5,
        "width": 8,
        "depth": 1,
        "learning_rate": 1e-3,
        "train_noise": 0.15,
        "n_samples": 400,
    }
    first = run_noise_job(payload)
    second = run_noise_job(dict(payload))
    keys = [(r["model"], r["noise_type"], r["noise_level"]) for r in first["metric_rows"]]
    assert keys == [(r["model"], r["noise_type"], r["noise_level"]) for r in second["metric_rows"]]
    assert all(
        r1["accuracy"] == r2["accuracy"]
        for r1, r2 in zip(first["metric_rows"], second["metric_rows"], strict=True)
    )


def test_h1_covers_all_conditions():
    payload = {
        "dataset": "two_moons",
        "seed": 901,
        "models": ["real"],
        "epochs": 2,
        "width": 8,
        "depth": 1,
        "learning_rate": 1e-3,
        "train_noise": 0.15,
        "n_samples": 400,
    }
    rows = run_noise_job(payload)["metric_rows"]
    noise_types = {r["noise_type"] for r in rows}
    levels = {r["noise_level"] for r in rows}
    assert noise_types == {"clean", "radial", "angular", "combined", "cartesian"}
    assert levels == {"clean", "very_low", "moderate", "high", "extreme"}
    assert len(rows) == 17


def test_h3_job_rows_are_complete():
    rows = run_pairing_job(
        {
            "dataset": "distractors",
            "seed": 902,
            "epochs": 2,
            "width": 8,
            "depth": 1,
            "learning_rate": 1e-3,
            "n_samples": 400,
        }
    )
    strategies = {row["strategy"] for row in rows}
    assert {"adjacent", "domain", "correlation", "orthogonal", "pca", "learned", "unpaired"} <= strategies
    conditions = {row["condition"] for row in rows}
    assert conditions == {"identity", "feature_permuted", "cartesian_0.1"}
    for row in rows:
        for field in ("dataset", "model", "strategy", "seed", "parameters", "accuracy"):
            assert field in row


def test_configuration_table_joins_by_seed():
    metrics = [
        {"dataset": "d", "model": "complex_phase", "noise_type": "radial", "noise_level": "high", "seed": str(s), "accuracy": 0.5 + s * 0.01, "nll": 0.7}
        for s in range(4)
    ] + [
        {"dataset": "d", "model": "real_matched", "noise_type": "radial", "noise_level": "high", "seed": str(s), "accuracy": 0.4, "nll": 0.8}
        for s in range(4)
    ]
    geometry = [
        {"dataset": "d", "noise_type": "radial", "noise_level": "high", "seed": str(s), "predictor_magnitude_over_phase": 1.0 + s * 0.1}
        for s in range(4)
    ]
    table = build_configuration_table(metrics, geometry)
    assert len(table) == 1
    row = table[0]
    assert row["n_seeds"] == 4
    expected = sum(0.5 + s * 0.01 for s in range(4)) / 4 - 0.4
    assert abs(row["delta_accuracy"] - expected) < 1e-9
    assert abs(row["predictor_magnitude_over_phase"] - 1.15) < 1e-9


def test_configuration_table_handles_clean_condition():
    metrics = [
        {"dataset": "d", "model": "complex_phase", "noise_type": "clean", "noise_level": "clean", "seed": "0", "accuracy": 0.9, "nll": 0.3},
        {"dataset": "d", "model": "real_matched", "noise_type": "clean", "noise_level": "clean", "seed": "0", "accuracy": 0.8, "nll": 0.4},
    ]
    table = build_configuration_table(metrics, [])
    assert len(table) == 1
    assert abs(table[0]["delta_accuracy"] - 0.1) < 1e-9
    assert "predictor_magnitude_over_phase" not in table[0]
