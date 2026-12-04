"""Tests for the benchmark runner and integration compat registry."""

import numpy as np
import pytest

from complex_thinking.benchmarks.runner import (
    evaluate_adapter,
    run_benchmark,
    run_scaling_benchmark,
)
from complex_thinking.classical_ml.torch_models import TorchDenseClassifier
from complex_thinking.classical_ml.unified import make_adapter


def test_evaluate_adapter_metrics_keys():
    adapter = make_adapter("torch_dense", epochs=2)
    x = np.random.default_rng(0).uniform(-1, 1, size=(40, 2)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    adapter.fit(x, y, seed=0)
    metrics = evaluate_adapter(adapter, x, y)
    expected = {"accuracy", "nll", "ece", "brier", "aurc", "sel_acc_80"}
    assert expected.issubset(metrics)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0


def test_run_benchmark_returns_rows_for_all_seeds_and_models():
    rows = run_benchmark(
        adapter_specs=["torch_dense", "complex:complex"],
        dataset="two_moons",
        seeds=[0, 1],
        epochs=3,
        dataset_kwargs={"n_samples": 120},
    )
    assert len(rows) == 4
    models = {row["model"] for row in rows}
    assert models == {"torch_dense", "complex:complex"}
    for row in rows:
        assert row["seed"] in (0, 1)
        assert np.isfinite(row["accuracy"])
        assert "training_seconds" in row


def test_run_benchmark_reproducible_for_fixed_seed():
    kwargs = {
        "adapter_specs": ["torch_dense"],
        "dataset": "two_moons",
        "seeds": [0],
        "epochs": 5,
        "dataset_kwargs": {"n_samples": 100},
    }
    first = run_benchmark(**kwargs)[0]["accuracy"]
    second = run_benchmark(**kwargs)[0]["accuracy"]
    assert first == second


def test_run_scaling_benchmark_reports_cost():
    rows = run_scaling_benchmark(
        lambda in_features: TorchDenseClassifier(in_features=in_features),
        sizes=[10, 40],
        seed=0,
    )
    assert [row["n_samples"] for row in rows] == [10, 40]
    for row in rows:
        assert row["seconds_per_5_steps"] > 0
        assert row["peak_memory_bytes"] > 0


def test_ecosystem_registry_and_probe():
    from complex_thinking.integrations.compat import ECOSYSTEM, ecosystem_report, probe

    assert "qutip" in ECOSYSTEM
    assert ECOSYSTEM["qutip"]["import_name"] == "qutip"
    statuses = {entry["status"] for entry in ECOSYSTEM.values()}
    assert statuses.issubset({"integrated", "experimental", "documented-only"})
    torch_probe = probe("torch")
    assert torch_probe["available"]
    report = ecosystem_report()
    names = [row["library"] for row in report["libraries"]]
    assert "torch" in names
    assert all("version" in row for row in report["libraries"] if row["available"])


def test_ecosystem_report_probes_missing_library_gracefully():
    from complex_thinking.integrations.compat import probe

    result = probe("cupy")
    assert result["available"] is False


def test_visualization_plots_smoke(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    from complex_thinking.visualization.plots import (
        plot_measurement_distribution,
        plot_noise_sweep,
        plot_training_history,
    )

    out = tmp_path / "plot.png"
    plot_training_history({"real": [1.0, 0.5, 0.2]}, str(out))
    plot_noise_sweep(
        np.array([0.0, 0.1]),
        np.array([[0.9, 0.8], [0.9, 0.7]]),
        str(tmp_path / "sweep.png"),
    )
    plot_measurement_distribution({"00": 0.5, "11": 0.5}, str(tmp_path / "counts.png"))
    assert out.exists()
    plt.close("all")
