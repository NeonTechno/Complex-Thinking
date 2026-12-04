"""PennyLane: a small QNode with analytic parameter-shift gradients.

Run: python examples/quantum_pennylane.py
Requires: pip install 'complex-thinking[pennylane]'
"""

import pennylane as qml
import pennylane.numpy as np


def main() -> None:
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(theta):
        qml.RY(theta[0], wires=0)
        qml.RY(theta[1], wires=1)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))

    theta = np.array([0.3, -0.7], requires_grad=True)
    value = circuit(theta)
    gradient = qml.grad(circuit)(theta)
    print(f"<Z0> = {value:.6f}")
    print(f"d/dtheta <Z0> = {gradient}")


if __name__ == "__main__":
    main()
