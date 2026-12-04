"""Tests for the quantum toolkit. Skipped automatically if cirq is missing."""

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")

from complex_thinking.quantum.circuits import (
    deutsch_jozsa,
    grover_circuit,
    hardware_efficient_ansatz,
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
from complex_thinking.quantum.states import (
    basis_state,
    bell_state,
    ghz_state,
    plus_state,
    preparation_circuit,
    w_state,
)


def bit_reversed(index: int, n: int) -> int:
    return int(f"{index:0{n}b}"[::-1], 2)


def test_basis_state():
    state = basis_state(3, 5)
    assert state.shape == (8,)
    assert np.isclose(np.abs(state[bit_reversed(5, 3)]) ** 2, 1.0)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_plus_state_is_uniform():
    state = plus_state(3)
    assert np.allclose(np.abs(state) ** 2, 1 / 8)


def test_bell_state_support():
    state = bell_state("phi_plus")
    probs = np.abs(state) ** 2
    support = set(np.where(probs > 1e-12)[0])
    assert support == {0, 3}
    assert np.allclose(probs[list(support)], 0.5)


def test_ghz_state():
    state = ghz_state(4)
    probs = np.abs(state) ** 2
    support = set(np.where(probs > 1e-12)[0])
    assert support == {0, bit_reversed(15, 4)}
    assert np.allclose(probs[list(support)], 0.5)


def test_w_state():
    state = w_state(3)
    probs = np.abs(state) ** 2
    assert np.isclose(probs.sum(), 1.0)
    assert np.count_nonzero(probs > 1e-12) == 3
    assert np.allclose(probs[probs > 1e-12], 1 / 3)


def test_preparation_circuit_reproduces_target_states():
    for name, n in (("bell", 2), ("ghz", 3), ("plus", 2), ("w", 2)):
        circuit = preparation_circuit(name, n=n)
        simulated = simulate_statevector(circuit)
        if name == "bell":
            target = bell_state()
        elif name == "ghz":
            target = ghz_state(n)
        elif name == "plus":
            target = plus_state(n)
        else:
            target = w_state(n)
        fidelity = abs(np.vdot(target, simulated)) ** 2
        assert fidelity > 1 - 1e-6, name


def test_qft_roundtrip_recovers_basis_states():
    n = 3
    simulator = cirq.Simulator()
    for x in range(2**n):
        circuit = cirq.Circuit()
        qubits = cirq.LineQubit.range(n)
        for i, q in enumerate(qubits):
            if (x >> i) & 1:
                circuit.append(cirq.X(q))
        circuit += qft_circuit(n)
        circuit += qft_circuit(n, inverse=True)
        state = simulator.simulate(circuit).final_state_vector
        assert abs(state[bit_reversed(x, n)]) ** 2 > 1 - 1e-6, x


def test_qft_matches_cirq_reference():
    for n in (2, 3):
        qubits = cirq.LineQubit.range(n)
        ours = cirq.unitary(qft_circuit(n))
        reference = cirq.unitary(cirq.Circuit(cirq.qft(*qubits)))
        assert np.allclose(ours, reference, atol=1e-9)


def test_grover_boosts_marked_amplitude():
    n = 3
    for marked in range(2**n):
        probs = measurement_probabilities(grover_circuit(n, marked=marked))
        assert probs[marked] > 0.9, marked


def test_deutsch_jozsa_distinguishes_oracle_types():
    for oracle_type, expected in (("constant", 1.0), ("balanced", 0.0)):
        circuit = deutsch_jozsa(oracle_type=oracle_type)
        probs = measurement_probabilities(circuit)
        marginal = probs.reshape(2, 2, 2).sum(axis=0)
        assert abs(marginal[0, 0] - expected) < 1e-6, oracle_type


def test_hardware_efficient_ansatz_is_parameterised():
    circuit, symbols = hardware_efficient_ansatz(2, n_layers=1)
    assert len(symbols) == 4
    resolved = cirq.resolve_parameters(
        circuit, {s: 0.1 * i for i, s in enumerate(symbols)}
    )
    state = simulate_statevector(resolved)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_teleportation_preserves_norm():
    state = simulate_statevector(teleportation_circuit())
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_noisy_bell_fidelity_decreases_with_noise():
    clean = noisy_bell_fidelity(0.0, repetitions=2000)
    noisy = noisy_bell_fidelity(0.1, repetitions=2000)
    assert clean > 0.95
    assert noisy < clean


def test_stim_repetition_code_detection_rate():
    pytest.importorskip("stim")
    result = repetition_code_memory(
        n_data=3, rounds=3, data_error_p=0.0, measurement_error_p=0.0, seed=0
    )
    assert result["detection_event_rate"] == 0.0
    noisy = repetition_code_memory(
        n_data=3, rounds=3, data_error_p=0.01, measurement_error_p=0.05, seed=0
    )
    assert 0.0 < noisy["detection_event_rate"] < 1.0
