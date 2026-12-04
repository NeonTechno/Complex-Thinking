"""TensorFlow Quantum hybrid quantum-classical training example.

Trains a PQC + Keras readout on two moons using TFQ's parameter-shift
differentiator. This is an experimental integration: it requires the
separate ``tensorflow-quantum`` extra (TF 2.18.1 + TFQ 0.7.6 on Python
3.12) and is not exercised by the core test suite.

Run (in the TF environment): python examples/tfq_hybrid.py
Requires: pip install 'complex-thinking[tensorflow-quantum]'
"""

import cirq
import numpy as np
import sympy
import tensorflow as tf
import tensorflow_quantum as tfq

from complex_thinking.data import get_dataset


def parameterised_ansatz(qubits, symbols) -> cirq.Circuit:
    circuit = cirq.Circuit()
    for i, q in enumerate(qubits):
        circuit.append(cirq.ry(symbols[i])(q))
    for i in range(3):
        circuit.append(cirq.CNOT(qubits[i], qubits[i + 1]))
    for i, q in enumerate(qubits):
        circuit.append(cirq.rz(symbols[4 + i])(q))
    return circuit


def main() -> None:
    qubits = cirq.GridQubit.rect(1, 4)
    symbols = [sympy.Symbol(f"theta_{i}") for i in range(8)]
    ansatz = parameterised_ansatz(qubits, symbols)

    def encoding_circuit(features: np.ndarray) -> cirq.Circuit:
        circuit = cirq.Circuit()
        for i, q in enumerate(qubits):
            circuit.append(cirq.ry(np.pi * features[i % len(features)])(q))
        for i in range(3):
            circuit.append(cirq.CNOT(qubits[i], qubits[i + 1]))
        return circuit

    x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=400)
    train_circuits = tfq.convert_to_tensor(
        [encoding_circuit(f) for f in x_train.numpy().astype("float32")]
    )
    test_circuits = tfq.convert_to_tensor(
        [encoding_circuit(f) for f in x_test.numpy().astype("float32")]
    )
    y_train_np = y_train.numpy().astype("int64")
    y_test_np = y_test.numpy().astype("int64")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(), dtype=tf.dtypes.string),
            tfq.layers.PQC(
                ansatz,
                [cirq.Z(q) for q in qubits],
                differentiator=tfq.differentiators.ParameterShift(),
            ),
            tf.keras.layers.Dense(2, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.05),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_circuits, y_train_np, epochs=30, batch_size=32, verbose=0)
    probabilities = model.predict(test_circuits, verbose=0)
    predictions = probabilities.argmax(axis=-1)
    print(f"TFQ hybrid test accuracy: {(predictions == y_test_np).mean():.4f}")


if __name__ == "__main__":
    main()
