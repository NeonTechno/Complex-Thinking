"""Lab benchmark: cross-framework comparison on two moons plus cost scaling.

Compares PyTorch dense (default and parameter-matched), the complex-valued
MLP family from the research programme, an scikit-learn MLP and the hybrid
quantum-classical PQC over multiple seeds, then measures training cost
scaling. All quantum results are classical simulation.

Run: python experiments/run_lab_benchmarks.py [--quick]
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from complex_thinking.benchmarks.runner import run_benchmark, run_scaling_benchmark
from complex_thinking.classical_ml.torch_models import TorchDenseClassifier
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json

MAIN_SPECS = [
    "torch_dense",
    "torch_dense_matched",
    "sklearn_mlp",
    "complex:complex",
    "complex:complex_phase",
    "complex:complex_no_phase",
    "complex:complex_input_magnitude",
    "hybrid_pqc",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="reduced seeds/samples for smoke runs")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output", default="results/runs")
    parser.add_argument("--run-id", default="lab-benchmark")
    args = parser.parse_args()

    seeds = args.seeds or ([0, 1] if args.quick else list(range(10)))
    n_samples = 400 if args.quick else 1000
    epochs = 20 if args.quick else 150

    benchmark = prepare_output_dir(Path(args.output), args.run_id)
    config = {
        "kind": "lab-cross-framework-benchmark",
        "dataset": "two_moons",
        "n_samples": n_samples,
        "epochs": epochs,
        "seeds": seeds,
        "adapter_specs": MAIN_SPECS,
        "hybrid": {"n_qubits": 4, "n_layers": 2},
    }
    save_json(benchmark / "config.json", config)

    classical_specs = [spec for spec in MAIN_SPECS if spec != "hybrid_pqc"]
    rows = run_benchmark(
        adapter_specs=classical_specs,
        dataset="two_moons",
        seeds=seeds,
        epochs=epochs,
        dataset_kwargs={"n_samples": n_samples},
    )
    rows.extend(
        run_benchmark(
            adapter_specs=["hybrid_pqc"],
            dataset="two_moons",
            seeds=seeds,
            epochs=epochs,
            learning_rate=0.05,
            dataset_kwargs={"n_samples": n_samples},
            adapter_kwargs={"n_qubits": 4, "n_layers": 2},
        )
    )
    fields = list(rows[0].keys())
    with (benchmark / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, dict] = {}
    for row in rows:
        entry = summary.setdefault(row["model"], {"accuracy": [], "nll": [], "ece": [], "seconds": []})
        entry["accuracy"].append(row["accuracy"])
        entry["nll"].append(row["nll"])
        entry["ece"].append(row["ece"])
        entry["seconds"].append(row["training_seconds"])
    report = {}
    for model, values in summary.items():
        report[model] = {
            "n_seeds": len(values["accuracy"]),
            "parameters": next(
                row["parameters"] for row in rows if row["model"] == model
            ),
            "accuracy_mean": float(np.mean(values["accuracy"])),
            "accuracy_std": float(np.std(values["accuracy"], ddof=1)) if len(values["accuracy"]) > 1 else 0.0,
            "nll_mean": float(np.mean(values["nll"])),
            "ece_mean": float(np.mean(values["ece"])),
            "train_seconds_mean": float(np.mean(values["seconds"])),
        }
    save_json(benchmark / "summary.json", report)

    scaling_rows = []
    scaling = prepare_output_dir(Path(args.output), args.run_id + "-scaling")
    for label, hidden in (
        ("real_small", (32,)),
        ("real_medium", (128,)),
        ("real_large", (512, 512)),
    ):
        factory = lambda in_features, _hidden=hidden: TorchDenseClassifier(
            in_features=in_features, hidden_sizes=_hidden
        )
        start = time.perf_counter()
        scaling_rows.extend(
            {"model": label, **row}
            for row in run_scaling_benchmark(factory, sizes=[100, 1000, 10000], seed=0)
        )
        print(f"scaling {label}: {time.perf_counter() - start:.2f}s")
    scaling_fields = ["model", "n_samples", "seconds_per_5_steps", "peak_memory_bytes"]
    with (scaling / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=scaling_fields)
        writer.writeheader()
        writer.writerows(scaling_rows)
    save_json(scaling / "config.json", {"kind": "lab-scaling-benchmark", "sizes": [100, 1000, 10000]})
    save_json(scaling / "summary.json", scaling_rows)
    save_json(benchmark / "environment.json", environment_metadata())

    print(f"\nbenchmark run dir: {benchmark.resolve()}")
    print(f"scaling run dir:   {scaling.resolve()}")
    print(f"{'model':<34} {'params':>8} {'acc':>14} {'nll':>8} {'ece':>8}")
    for model, entry in sorted(report.items()):
        print(
            f"{model:<34} {entry['parameters']:>8} "
            f"{entry['accuracy_mean']:.4f} ± {entry['accuracy_std']:.4f} "
            f"{entry['nll_mean']:>8.4f} {entry['ece_mean']:>8.4f}"
        )


if __name__ == "__main__":
    main()
