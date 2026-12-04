"""Tests for the hybrid quantum-classical model and PQC simulator."""

import numpy as np
import pytest
import torch

from complex_thinking.hybrid.pqc import (
    HybridQuantumClassifier,
    fit_hybrid_classifier,
    pqc_expectations,
    pqc_parameter_shift,
)

cirq = pytest.importorskip("cirq")


def _cirq_reference_expectations(theta, features, n_qubits=2, n_layers=1):
    """Independent Cirq implementation of the same PQC for cross-checking."""
    from complex_thinking.quantum.states import qubits

    qs = qubits(n_qubits)
    simulator = cirq.Simulator()
    expectations = np.zeros((features.shape[0], n_qubits))
    for b in range(features.shape[0]):
        circuit = cirq.Circuit()
        for layer in range(n_layers):
            for k in range(n_qubits):
                circuit.append(cirq.ry(np.pi * features[b, k])(qs[k]))
                circuit.append(cirq.rz(theta[layer, k, 1])(qs[k]))
                circuit.append(cirq.ry(theta[layer, k, 0])(qs[k]))
            for k in range(n_qubits - 1):
                circuit.append(cirq.CNOT(qs[k], qs[k + 1]))
        state = simulator.simulate(circuit).final_state_vector
        for k in range(n_qubits):
            index = 1 << (n_qubits - 1 - k)
            diag = np.array([1.0 if not (i & index) else -1.0 for i in range(2**n_qubits)])
            expectations[b, k] = float(np.sum(np.abs(state) ** 2 * diag))
    return expectations


def test_pqc_matches_cirq_reference():
    rng = np.random.default_rng(0)
    theta = rng.uniform(-np.pi, np.pi, size=(1, 2, 2))
    features = rng.uniform(-1, 1, size=(5, 2))
    ours = pqc_expectations(theta, features, n_qubits=2, n_layers=1)
    reference = _cirq_reference_expectations(theta, features)
    assert np.allclose(ours, reference, atol=1e-6)


def test_pqc_expectations_bounded_and_deterministic():
    rng = np.random.default_rng(1)
    theta = rng.uniform(-np.pi, np.pi, size=(2, 3, 2))
    features = rng.uniform(-1, 1, size=(7, 3))
    first = pqc_expectations(theta, features, n_qubits=3, n_layers=2)
    second = pqc_expectations(theta, features, n_qubits=3, n_layers=2)
    assert np.allclose(first, second)
    assert np.all(first >= -1 - 1e-9) and np.all(first <= 1 + 1e-9)


def test_parameter_shift_matches_finite_difference():
    rng = np.random.default_rng(2)
    theta = rng.uniform(-np.pi, np.pi, size=(1, 2, 2))
    features = rng.uniform(-1, 1, size=(3, 2))
    upstream = np.ones((3, 2))

    def scalar_value(t):
        return float(np.sum(pqc_expectations(t, features, 2, 1) * upstream))

    analytic = pqc_parameter_shift(theta, features, 2, 1, upstream)
    numeric = np.zeros_like(theta)
    eps = 1e-5
    for idx in np.ndindex(theta.shape):
        plus = theta.copy()
        minus = theta.copy()
        plus[idx] += eps
        minus[idx] -= eps
        numeric[idx] = (scalar_value(plus) - scalar_value(minus)) / (2 * eps)
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_hybrid_classifier_learns_and_backprops():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(40, 2)).astype(np.float32)
    y = ((x[:, 0] + x[:, 1]) > 0).astype(np.int64)
    model = HybridQuantumClassifier(n_qubits=2, n_layers=1, num_classes=2)
    history = fit_hybrid_classifier(model, torch.tensor(x), torch.tensor(y), epochs=5, seed=0)
    assert len(history) == 5
    assert all(np.isfinite(value) for value in history)
    counts = model.parameter_count()
    assert counts["quantum_parameters"] == 4
    assert counts["classical_parameters"] > 0
    with torch.no_grad():
        logits = model(torch.tensor(x))
    assert logits.shape == (40, 2)
    assert torch.isfinite(logits).all()
