"""Unified benchmark runner using the ModelAdapter interface."""

import time
import tracemalloc

import numpy as np
import torch

from complex_thinking.classical_ml.unified import make_adapter
from complex_thinking.data import get_dataset
from complex_thinking.metrics import classification_metrics


def _to_metrics(probabilities: np.ndarray, targets: np.ndarray) -> dict:
    logits = torch.tensor(np.log(probabilities + 1e-12), dtype=torch.float32)
    targets_t = torch.tensor(targets, dtype=torch.long)
    return classification_metrics(logits, targets_t)


def evaluate_adapter(adapter, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    probabilities = adapter.predict_proba(x_test)
    return _to_metrics(probabilities, y_test)


def run_benchmark(
    adapter_specs: list[str],
    dataset: str = "two_moons",
    seeds: list[int] | None = None,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    dataset_kwargs: dict | None = None,
    adapter_kwargs: dict | None = None,
) -> list[dict]:
    """Fit every adapter on identical per-seed data and return metric rows."""
    seeds = seeds or list(range(5))
    dataset_kwargs = dataset_kwargs or {}
    adapter_kwargs = adapter_kwargs or {}
    rows = []
    for seed in seeds:
        x_train, y_train, x_test, y_test = get_dataset(dataset, seed, **dataset_kwargs)
        x_train_np = x_train.numpy()
        y_train_np = y_train.numpy()
        x_test_np = x_test.numpy()
        y_test_np = y_test.numpy()
        for spec in adapter_specs:
            adapter = make_adapter(spec, epochs=epochs, learning_rate=learning_rate, **adapter_kwargs)
            start = time.perf_counter()
            adapter.fit(x_train_np, y_train_np, seed=seed)
            train_seconds = time.perf_counter() - start
            metrics = evaluate_adapter(adapter, x_test_np, y_test_np)
            rows.append(
                {
                    "model": adapter.name,
                    "seed": seed,
                    "dataset": dataset,
                    "epochs": epochs,
                    "parameters": adapter.parameter_count(),
                    "training_seconds": train_seconds,
                    **metrics,
                }
            )
            print(
                f"[benchmark] {adapter.name:32s} seed={seed} acc={metrics['accuracy']:.4f} "
                f"nll={metrics['nll']:.4f} params={adapter.parameter_count()}",
                flush=True,
            )
    return rows


def run_scaling_benchmark(
    model_factory,
    sizes: list[int],
    in_features: int = 2,
    seed: int = 0,
) -> list[dict]:
    """Measure wall-clock time and peak memory for a forward/backward pass vs size."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for n in sizes:
        x = torch.randn(n, in_features, generator=generator)
        y = torch.randint(0, 2, (n,), generator=generator)
        model = model_factory(in_features=in_features)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()
        tracemalloc.start()
        start = time.perf_counter()
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"n_samples": n, "seconds_per_5_steps": elapsed, "peak_memory_bytes": peak})
    return rows
