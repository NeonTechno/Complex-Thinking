"""Gate sets, ansaetze and small algorithms (Cirq)."""

import itertools

import cirq
import numpy as np
import sympy

from complex_thinking.quantum.states import qubits


def hardware_efficient_ansatz(
    n_qubits: int,
    n_layers: int = 2,
    entangle: str = "linear",
    name_prefix: str = "theta",
) -> tuple[cirq.Circuit, list["sympy.Symbol"]]:
    """Hardware-efficient ansatz: Ry/Rz rotation layers with CNOT entanglers."""
    qs = qubits(n_qubits)
    symbols = []
    circuit = cirq.Circuit()
    for layer in range(n_layers):
        for i, q in enumerate(qs):
            theta_y = sympy.Symbol(f"{name_prefix}_y_{layer}_{i}")
            theta_z = sympy.Symbol(f"{name_prefix}_z_{layer}_{i}")
            symbols.extend([theta_y, theta_z])
            circuit.append(cirq.Ry(rads=theta_y)(q))
            circuit.append(cirq.Rz(rads=theta_z)(q))
        if entangle == "linear":
            for a, b in itertools.pairwise(qs):
                circuit.append(cirq.CNOT(a, b))
        elif entangle == "ring":
            for a, b in itertools.pairwise(qs):
                circuit.append(cirq.CNOT(a, b))
            circuit.append(cirq.CNOT(qs[-1], qs[0]))
        else:
            raise ValueError(f"Unknown entanglement pattern: {entangle}")
    return circuit, symbols


def data_encoding_circuit(
    x: np.ndarray,
    n_qubits: int | None = None,
    encoding: str = "angle",
    reps: int = 1,
) -> tuple[cirq.Circuit, list[cirq.Qid]]:
    """Encode a real feature vector into rotation angles (angle / dense-angle)."""
    x = np.asarray(x, dtype=float)
    n = n_qubits or x.shape[0]
    qs = qubits(n)
    circuit = cirq.Circuit()
    values = np.pad(x, (0, max(0, n - x.shape[0])))[:n]
    for _ in range(reps):
        for i, q in enumerate(qs):
            circuit.append(cirq.Ry(rads=2 * np.pi * values[i])(q))
            if encoding == "dense_angle":
                circuit.append(cirq.Rz(rads=2 * np.pi * values[i] ** 2)(q))
    if encoding not in ("angle", "dense_angle"):
        raise ValueError(f"Unknown encoding: {encoding}")
    return circuit, qs


def qft_circuit(n: int, inverse: bool = False) -> cirq.Circuit:
    qs = qubits(n)
    circuit = cirq.Circuit()
    for i in range(n):
        circuit.append(cirq.H(qs[i]))
        for j in range(i + 1, n):
            circuit.append(cirq.CZ(qs[j], qs[i]) ** 0.5 ** (j - i))
    for i in range(n // 2):
        circuit.append(cirq.SWAP(qs[i], qs[n - 1 - i]))
    if inverse:
        return cirq.inverse(circuit)
    return circuit


def grover_circuit(
    n_qubits: int = 2, marked: int = 3, iterations: int | None = None
) -> cirq.Circuit:
    """Grover search over 2**n basis states with one marked index."""
    if n_qubits > 3:
        raise ValueError("Reference Grover implementation is limited to 3 qubits.")
    qs = qubits(n_qubits)
    if iterations is None:
        iterations = int(np.floor(np.pi / 4 * np.sqrt(2**n_qubits)))

    def oracle() -> cirq.OP_TREE:
        for index in range(2**n_qubits):
            if index == marked:
                zeros = [
                    qs[i]
                    for i in range(n_qubits)
                    if (index >> (n_qubits - 1 - i)) & 1 == 0
                ]
                if zeros:
                    yield [cirq.X(q) for q in zeros]
                yield cirq.ZPowGate(exponent=1.0).controlled(num_controls=n_qubits - 1)(*qs)
                if zeros:
                    yield [cirq.X(q) for q in zeros]

    def diffusion() -> cirq.OP_TREE:
        yield cirq.H.on_each(*qs)
        yield cirq.X.on_each(*qs)
        yield cirq.ZPowGate(exponent=1.0).controlled(num_controls=n_qubits - 1)(*qs)
        yield cirq.X.on_each(*qs)
        yield cirq.H.on_each(*qs)

    circuit = cirq.Circuit(cirq.H.on_each(*qs))
    for _ in range(iterations):
        circuit.append(oracle())
        circuit.append(diffusion())
    return circuit


def deutsch_jozsa(oracle_type: str = "constant") -> cirq.Circuit:
    ancilla, *qs = qubits(3)
    circuit = cirq.Circuit(cirq.X(ancilla), cirq.H.on_each(ancilla, *qs))
    if oracle_type == "constant":
        circuit.append(cirq.I(ancilla))
    elif oracle_type == "balanced":
        circuit.append(cirq.CNOT(qs[0], ancilla))
        circuit.append(cirq.CNOT(qs[1], ancilla))
    else:
        raise ValueError(f"Unknown oracle type: {oracle_type}")
    circuit.append(cirq.H.on_each(*qs))
    circuit.append(cirq.measure(*qs, key="m"))
    return circuit


def teleportation_circuit() -> cirq.Circuit:
    """Ideal teleportation of |1> from qubit 0 to qubit 2 with classical correction."""
    message, alice, bob = qubits(3)
    circuit = cirq.Circuit()
    circuit.append(cirq.X(message))
    circuit.append(cirq.CNOT(alice, bob))
    circuit.append(cirq.H(alice))
    circuit.append(cirq.CNOT(alice, bob))
    circuit.append(cirq.CZ(message, bob))
    circuit.append(cirq.measure(bob, key="teleported"))
    return circuit
