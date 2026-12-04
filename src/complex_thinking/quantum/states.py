"""Quantum state preparation routines (Cirq)."""

import itertools

import cirq
import numpy as np


def qubits(n: int) -> list[cirq.Qid]:
    if n < 1:
        raise ValueError("Need at least one qubit.")
    return cirq.LineQubit.range(n)


def basis_state(n: int, index: int) -> np.ndarray:
    state = np.zeros(2**n, dtype=complex)
    state[index] = 1.0
    return state


def plus_state(n: int = 1) -> np.ndarray:
    state = np.ones(2**n, dtype=complex) / np.sqrt(2**n)
    return state


def bell_state(which: str = "phi_plus") -> np.ndarray:
    amplitudes = {
        "phi_plus": (1.0, 0.0, 0.0, 1.0),
        "phi_minus": (1.0, 0.0, 0.0, -1.0),
        "psi_plus": (0.0, 1.0, 1.0, 0.0),
        "psi_minus": (0.0, 1.0, -1.0, 0.0),
    }
    if which not in amplitudes:
        raise ValueError(f"Unknown Bell state: {which}")
    state = np.array(amplitudes[which], dtype=complex)
    return state / np.linalg.norm(state)


def ghz_state(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError("GHZ needs at least two qubits.")
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0 / np.sqrt(2)
    state[-1] = 1.0 / np.sqrt(2)
    return state


def w_state(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError("W state needs at least two qubits.")
    state = np.zeros(2**n, dtype=complex)
    for k in range(n):
        state[1 << (n - 1 - k)] = 1.0
    return state / np.sqrt(n)


def preparation_circuit(name: str, n: int = 2) -> cirq.Circuit:
    """Build a circuit preparing a named state on ``n`` qubits."""
    qs = qubits(n)
    if name == "plus":
        return cirq.Circuit(cirq.H.on_each(*qs))
    if name == "bell" and n == 2:
        return cirq.Circuit(cirq.H(qs[0]), cirq.CNOT(qs[0], qs[1]))
    if name == "ghz" and n >= 2:
        circuit = cirq.Circuit(cirq.H(qs[0]))
        for a, b in itertools.pairwise(qs):
            circuit.append(cirq.CNOT(a, b))
        return circuit
    if name == "w" and n == 2:
        return cirq.Circuit(
            cirq.Ry(rads=0.5 * np.pi)(qs[0]), cirq.CNOT(qs[0], qs[1]), cirq.X(qs[1])
        )
    raise ValueError(
        f"Unknown preparation: {name} for n={n} qubits. "
        "Circuits are provided for plus (any n), bell (n=2), ghz (n>=2), w (n=2)."
    )
