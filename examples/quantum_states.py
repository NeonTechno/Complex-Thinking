"""Prepare standard entangled states with Cirq and verify their amplitudes.

Run: python examples/quantum_states.py
Requires: pip install 'complex-thinking[quantum]'
"""

import numpy as np

from complex_thinking.quantum import simulate_statevector
from complex_thinking.quantum.states import (
    bell_state,
    ghz_state,
    preparation_circuit,
    w_state,
)


def fidelity(target: np.ndarray, simulated: np.ndarray) -> float:
    return float(abs(np.vdot(target, simulated)) ** 2)


def main() -> None:
    cases = [
        ("Bell |Phi+>", "bell", 2, bell_state()),
        ("GHZ-4", "ghz", 4, ghz_state(4)),
        ("W-2", "w", 2, w_state(2)),
    ]
    for label, name, n, target in cases:
        circuit = preparation_circuit(name, n=n)
        simulated = simulate_statevector(circuit)
        print(f"{label}: F = {fidelity(target, simulated):.8f}")


if __name__ == "__main__":
    main()
