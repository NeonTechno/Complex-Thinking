"""Lab extension commands: ecosystem, examples, benchmark, quantum, tensorflow, pytorch, complex."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from complex_thinking.benchmarks.runner import run_benchmark
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json


def _require(module: str, extra: str) -> None:
    try:
        __import__(module)
    except ImportError as error:
        raise SystemExit(
            f"'{module}' is not installed. Install the optional extra with: "
            f"pip install 'complex-thinking[{extra}]' ({error})"
        ) from error


def ecosystem_command(args: argparse.Namespace) -> None:
    from complex_thinking.integrations.compat import ecosystem_report, format_report

    report = ecosystem_report()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(format_report(report))


def examples_command(args: argparse.Namespace) -> None:
    examples_dir = Path(__file__).resolve().parent.parent.parent / "examples"
    if not examples_dir.exists():
        print("No examples directory found.")
        return
    for path in sorted(examples_dir.glob("*.py")):
        docline = ""
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line.startswith('"""') and len(line) > 3:
                    docline = line.strip('"')
                    break
                if line and not line.startswith(("#", "!", "import", "from", '"""')):
                    break
        print(f"{path.name:28s} {docline}")


def benchmark_command(args: argparse.Namespace) -> None:
    output = prepare_output_dir(Path(args.output), args.run_id)
    rows = run_benchmark(
        adapter_specs=args.models,
        dataset=args.dataset,
        seeds=args.seeds,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        dataset_kwargs={"n_samples": args.samples} if args.samples else {},
        adapter_kwargs=(
            {"n_qubits": args.qubits, "n_layers": args.layers}
            if args.qubits or args.layers
            else {}
        ),
    )
    fields = list(rows[0].keys())
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, dict] = {}
    for row in rows:
        entry = summary.setdefault(row["model"], {"accuracies": [], "nlls": []})
        entry["accuracies"].append(row["accuracy"])
        entry["nlls"].append(row["nll"])
    for entry in summary.values():
        entry["accuracy_mean"] = float(np.mean(entry.pop("accuracies")))
        entry["nll_mean"] = float(np.mean(entry.pop("nlls")))

    config = {
        "models": args.models,
        "dataset": args.dataset,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "n_samples": args.samples,
        "n_qubits": args.qubits,
        "n_layers": args.layers,
        "kind": "unified-cross-framework-benchmark",
    }
    save_json(output / "config.json", config)
    save_json(output / "summary.json", summary)
    save_json(output / "environment.json", environment_metadata())
    print(f"Wrote {len(rows)} benchmark rows to {output.resolve()}")
    for model, entry in sorted(summary.items()):
        print(
            f"{model:32s} acc={entry['accuracy_mean']:.4f} "
            f"nll={entry['nll_mean']:.4f}"
        )


QUANTUM_DEMOS = ("states", "qft", "grover", "deutsch_jozsa", "teleportation", "noise", "stim")


def quantum_command(args: argparse.Namespace) -> None:
    _require("cirq", "quantum")
    import cirq

    from complex_thinking.quantum.circuits import (
        deutsch_jozsa,
        grover_circuit,
        qft_circuit,
        teleportation_circuit,
    )
    from complex_thinking.quantum.noise import (
        noisy_bell_fidelity,
        repetition_code_memory,
    )
    from complex_thinking.quantum.simulation import (
        measurement_probabilities,
        simulate_statevector,
    )
    from complex_thinking.quantum.states import preparation_circuit

    demo = args.demo
    if demo == "states":
        for name, n in (("bell", 2), ("ghz", 4), ("plus", 3), ("w", 2)):
            circuit = preparation_circuit(name, n=n)
            state = simulate_statevector(circuit)
            probs = np.abs(state) ** 2
            nonzero = np.where(probs > 1e-9)[0]
            print(f"{name}(n={n}): support={len(nonzero)} probs={probs[nonzero].round(4)}")
    elif demo == "qft":
        n = 3
        for x in range(2**n):
            circuit = cirq.Circuit()
            qubits = cirq.LineQubit.range(n)
            for i, q in enumerate(qubits):
                if (x >> i) & 1:
                    circuit.append(cirq.X(q))
            circuit += qft_circuit(n)
            circuit += qft_circuit(n, inverse=True)
            probs = measurement_probabilities(circuit)
            # Cirq state vectors index qubit_order[0] as the most significant bit
            recovered_index = int(f"{x:0{n}b}"[::-1], 2)
            print(f"QFT^-1 QFT |{x:0{n}b}) : P(recovered)={probs[recovered_index]:.4f}")
    elif demo == "grover":
        for marked in range(8):
            circuit = grover_circuit(3, marked=marked)
            probs = measurement_probabilities(circuit)
            print(f"marked={marked}: P(marked)={probs[marked]:.4f}")
    elif demo == "deutsch_jozsa":
        for oracle_type in ("constant", "balanced"):
            circuit = deutsch_jozsa(oracle_type=oracle_type)
            probs = measurement_probabilities(circuit)
            marginal = probs.reshape(2, 2, 2).sum(axis=0)
            print(f"DJ {oracle_type}: P(data all-zero)={marginal[0, 0]:.4f}")
    elif demo == "teleportation":
        circuit = teleportation_circuit()
        state = simulate_statevector(circuit)
        print(f"teleportation final state norm={np.linalg.norm(state):.6f}")
    elif demo == "noise":
        for p in (0.0, 0.01, 0.05, 0.1):
            fidelity = noisy_bell_fidelity(p, repetitions=args.repetitions)
            print(f"depolarizing p={p}: Bell fidelity={fidelity:.4f}")
    elif demo == "stim":
        _require("stim", "quantum")
        for p in (0.005, 0.01, 0.02):
            result = repetition_code_memory(
                n_data=3, rounds=6, data_error_p=p, measurement_error_p=2 * p, seed=0
            )
            print(
                f"repetition code n=3, rounds=6, data_p={p}: "
                f"detection_event_rate={result['detection_event_rate']:.4f}"
            )
    else:
        raise SystemExit(f"Unknown quantum demo: {demo}. Choose from {QUANTUM_DEMOS}")


def tensorflow_command(args: argparse.Namespace) -> None:
    _require("tensorflow", "tensorflow")
    from complex_thinking.classical_ml.tensorflow_models import (
        build_cnn_classifier,
        build_dense_classifier,
        evaluate_keras_model,
        fit_keras_model,
        keras_parameter_count,
    )
    from complex_thinking.data import get_dataset

    x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=600)
    x_train_np = x_train.numpy().astype("float32")
    y_train_np = y_train.numpy()
    x_test_np = x_test.numpy().astype("float32")
    y_test_np = y_test.numpy()

    if args.demo == "dense":
        model = build_dense_classifier(in_features=x_train_np.shape[1])
    else:
        model = build_cnn_classifier(length=x_train_np.shape[1])
    x_fit = x_train_np if args.demo == "dense" else x_train_np.reshape(-1, x_train_np.shape[1], 1)
    x_eval = x_test_np if args.demo == "dense" else x_test_np.reshape(-1, x_test_np.shape[1], 1)
    history = fit_keras_model(model, x_fit, y_train_np, epochs=args.epochs, seed=0)
    metrics = evaluate_keras_model(model, x_eval, y_test_np)
    print(f"Keras {args.demo}: params={keras_parameter_count(model)}")
    print(f"train history: {list(history.keys())}")
    print(f"test metrics: {metrics}")


def pytorch_command(args: argparse.Namespace) -> None:
    from complex_thinking.benchmarks.runner import evaluate_adapter
    from complex_thinking.classical_ml.torch_models import (
        CNNClassifier,
        SequenceClassifier,
        TorchDenseClassifier,
    )
    from complex_thinking.classical_ml.unified import TorchModelAdapter
    from complex_thinking.data import get_dataset

    x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=600)
    x_train_np = x_train.numpy()
    y_train_np = y_train.numpy()
    x_test_np = x_test.numpy()
    y_test_np = y_test.numpy()

    if args.demo == "dense":
        model_factory = TorchDenseClassifier
        fit_x, eval_x = x_train_np, x_test_np
    elif args.demo == "cnn":
        model_factory = CNNClassifier
        fit_x = x_train_np.reshape(-1, 1, x_train_np.shape[1])
        eval_x = x_test_np.reshape(-1, 1, x_test_np.shape[1])
    else:
        model_factory = SequenceClassifier
        fit_x = x_train_np.reshape(-1, x_train_np.shape[1], 1)
        eval_x = x_test_np.reshape(-1, x_test_np.shape[1], 1)

    adapter = TorchModelAdapter(f"torch_{args.demo}", model_factory, epochs=args.epochs)
    adapter.fit(fit_x, y_train_np, seed=0)
    metrics = evaluate_adapter(adapter, eval_x, y_test_np)
    print(f"torch {args.demo}: params={adapter.parameter_count()} metrics={metrics}")


def complex_command(args: argparse.Namespace) -> None:
    import torch

    from complex_thinking.complex.layers import ComplexConv1d, ComplexConv2d
    from complex_thinking.complex.losses import complex_mse_loss, phase_aware_loss
    from complex_thinking.complex.signal import (
        analytic_signal,
        bandpass_filter_complex,
        stft_magnitude_phase,
    )

    if args.demo == "signal":
        t = np.linspace(0.0, 1.0, 512, endpoint=False)
        signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 40 * t)
        analytic = analytic_signal(signal)
        phase = np.unwrap(np.angle(analytic))
        freq_inst = np.diff(phase) / (2 * np.pi / 512)
        filtered = bandpass_filter_complex(signal, low=5, high=20, sample_rate=512)
        spectrum = np.abs(np.fft.fft(filtered))
        freqs = np.fft.fftfreq(len(filtered), d=1.0 / 512)
        peak = abs(freqs[int(np.argmax(spectrum))])
        print(f"instantaneous frequency (mean, core): {freq_inst[20:-20].mean():.3f} Hz")
        print(f"band-pass 5-20 Hz peak: {peak:.1f} Hz")
        magnitudes, phases = stft_magnitude_phase(signal, sample_rate=512)
        print(f"STFT magnitude {magnitudes.shape}, phase {phases.shape}")
    elif args.demo == "conv":
        x1 = torch.randn(4, 2, 32) + 1j * torch.randn(4, 2, 32)
        x2 = torch.randn(2, 2, 8, 8) + 1j * torch.randn(2, 2, 8, 8)
        conv1 = ComplexConv1d(2, 4)
        conv2 = ComplexConv2d(2, 3)
        out1 = conv1(x1)
        out2 = conv2(x2)
        print(f"ComplexConv1d: {tuple(x1.shape)} -> {tuple(out1.shape)}")
        print(f"ComplexConv2d: {tuple(x2.shape)} -> {tuple(out2.shape)}")
        loss = complex_mse_loss(out1, torch.zeros_like(out1))
        loss.backward()
        grads = [p.grad.abs().mean().item() for p in conv1.parameters()]
        print(f"loss={loss.item():.4f} grad means={[round(g, 5) for g in grads]}")
    elif args.demo == "losses":
        z_pred = torch.complex(torch.randn(64, 4), torch.randn(64, 4))
        z_true = torch.complex(torch.randn(64, 4), torch.randn(64, 4))
        print(f"complex_mse_loss: {complex_mse_loss(z_pred, z_true).item():.4f}")
        print(f"phase_aware_loss: {phase_aware_loss(z_pred, z_true).item():.4f}")
    else:
        raise SystemExit(f"Unknown complex demo: {args.demo}")


def build_lab_parser(subparsers) -> None:
    ecosystem = subparsers.add_parser(
        "ecosystem", help="probe installed libraries and show integration status"
    )
    ecosystem.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ecosystem.set_defaults(func=ecosystem_command)

    examples = subparsers.add_parser("examples", help="list runnable example scripts")
    examples.set_defaults(func=examples_command)

    benchmark = subparsers.add_parser(
        "benchmark", help="run the unified cross-framework benchmark"
    )
    benchmark.add_argument(
        "--models",
        nargs="+",
        default=["torch_dense", "torch_dense_matched", "complex:complex", "complex:complex_phase"],
    )
    benchmark.add_argument("--dataset", default="two_moons")
    benchmark.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    benchmark.add_argument("--epochs", type=int, default=100)
    benchmark.add_argument("--learning-rate", type=float, default=1e-3)
    benchmark.add_argument("--samples", type=int, default=None)
    benchmark.add_argument("--qubits", type=int, default=None)
    benchmark.add_argument("--layers", type=int, default=None)
    benchmark.add_argument("--output", default="results/runs")
    benchmark.add_argument("--run-id", type=str, default=None)
    benchmark.set_defaults(func=benchmark_command)

    quantum = subparsers.add_parser("quantum", help="run quantum demos (requires cirq)")
    quantum.add_argument(
        "--demo", choices=QUANTUM_DEMOS, default="states", help="which demo to run"
    )
    quantum.add_argument("--repetitions", type=int, default=4000)
    quantum.set_defaults(func=quantum_command)

    tensorflow = subparsers.add_parser(
        "tensorflow", help="run TensorFlow/Keras demos (requires tensorflow extra)"
    )
    tensorflow.add_argument("--demo", choices=("dense", "cnn"), default="dense")
    tensorflow.add_argument("--epochs", type=int, default=30)
    tensorflow.set_defaults(func=tensorflow_command)

    pytorch = subparsers.add_parser("pytorch", help="run PyTorch demos")
    pytorch.add_argument("--demo", choices=("dense", "cnn", "sequence"), default="dense")
    pytorch.add_argument("--epochs", type=int, default=100)
    pytorch.set_defaults(func=pytorch_command)

    complex_parser = subparsers.add_parser(
        "complex", help="run complex-valued computing demos"
    )
    complex_parser.add_argument(
        "--demo", choices=("signal", "conv", "losses"), default="signal"
    )
    complex_parser.set_defaults(func=complex_command)


def main(argv: list[str] | None = None) -> None:
    from complex_thinking.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
