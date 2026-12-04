"""Compare hybrid PQC, PyTorch MLP and ComplexMLP on two moons with shared seeds.

Run: python examples/hybrid_vs_classical.py
"""

import numpy as np

from complex_thinking.benchmarks.runner import run_benchmark


def main() -> None:
    rows = run_benchmark(
        adapter_specs=["torch_dense", "complex:complex", "complex:complex_phase", "hybrid_pqc"],
        dataset="two_moons",
        seeds=[0, 1, 2],
        epochs=50,
        dataset_kwargs={"n_samples": 800},
        adapter_kwargs={"n_qubits": 4, "n_layers": 2},
    )
    summary: dict[str, list[float]] = {}
    for row in rows:
        summary.setdefault(row["model"], []).append(row["accuracy"])
    print(f"{'model':<24} {'accuracy (mean ± std over 3 seeds)':>36}")
    for model, accuracies in sorted(summary.items()):
        print(f"{model:<24} {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")


if __name__ == "__main__":
    main()
