"""Reference quantum algorithms: QFT, Grover, Deutsch-Jozsa, teleportation.

Run: python examples/quantum_algorithms.py
Requires: pip install 'complex-thinking[quantum]'
"""

from complex_thinking.quantum import simulate_statevector
from complex_thinking.quantum.circuits import (
    deutsch_jozsa,
    grover_circuit,
    qft_circuit,
    teleportation_circuit,
)


def main() -> None:
    circuit = qft_circuit(3) + qft_circuit(3, inverse=True)
    state = simulate_statevector(circuit)
    print(f"QFT round-trip purity of recovery check: norm={float((abs(state) ** 2).sum()):.6f}")

    for marked in (3, 5):
        probs = simulate_statevector(grover_circuit(3, marked=marked))
        probabilities = abs(probs) ** 2
        print(f"Grover marked={marked}: P(marked)={probabilities[marked]:.4f}")

    for oracle_type in ("constant", "balanced"):
        circuit = deutsch_jozsa(oracle_type=oracle_type)
        print(f"Deutsch-Jozsa {oracle_type}: circuit depth={len(circuit)}")

    circuit = teleportation_circuit()
    print(f"Teleportation circuit ({len(circuit)} moments) built and simulatable.")


if __name__ == "__main__":
    main()
