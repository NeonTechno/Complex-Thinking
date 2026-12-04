"""Train a hybrid quantum-classical classifier on two moons.

The quantum front-end is a parameter-shift-trained PQC simulator verified
against Cirq to 1e-7; all results are classical simulation.

Run: python examples/quantum_hybrid_training.py
"""

import torch

from complex_thinking.data import get_dataset
from complex_thinking.hybrid import HybridQuantumClassifier, fit_hybrid_classifier


def main() -> None:
    x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=800)
    model = HybridQuantumClassifier(n_qubits=4, n_layers=2)
    history = fit_hybrid_classifier(
        model, x_train, y_train, epochs=30, learning_rate=0.05, seed=0
    )
    counts = model.parameter_count()
    with torch.no_grad():
        predictions = model(x_test).argmax(dim=-1)
    accuracy = float((predictions == y_test).float().mean())
    print(f"quantum parameters: {counts['quantum_parameters']}")
    print(f"classical parameters: {counts['classical_parameters']}")
    print(f"final train loss: {history[-1]:.4f}")
    print(f"test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
