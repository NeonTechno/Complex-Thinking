"""Quantum noise simulation and a repetition-code error-correction demo (Cirq/Stim)."""

import cirq
import numpy as np

from complex_thinking.quantum.states import qubits


def depolarizing_circuit(
    circuit: cirq.Circuit, p: float = 0.01
) -> cirq.Circuit:
    return circuit.with_noise(cirq.depolarize(p))


def thermal_relaxation_channel(t1: float = 50.0, t_phi: float = 70.0, gate_time: float = 1.0):
    return cirq.amplitude_damp(1.0 - np.exp(-gate_time / t1))


NOISE_CHANNELS = {
    "depolarize": lambda p: cirq.depolarize(p),
    "amplitude_damp": lambda p: cirq.amplitude_damp(p),
    "phase_damp": lambda p: cirq.phase_damp(p),
    "bit_flip": lambda p: cirq.bit_flip(p),
    "phase_flip": lambda p: cirq.phase_flip(p),
}


def noisy_bell_fidelity(noise_p: float, channel: str = "depolarize", repetitions: int = 4000) -> float:
    """Estimate Bell-state fidelity under a noise channel via circuit fidelity sampling."""
    qs = qubits(2)
    ideal = cirq.Circuit(cirq.H(qs[0]), cirq.CNOT(qs[0], qs[1]))
    noisy = ideal.with_noise(NOISE_CHANNELS[channel](noise_p))
    rho = cirq.DensityMatrixSimulator().simulate(noisy).final_density_matrix
    ideal_rho = np.outer(
        cirq.Simulator().simulate(ideal).final_state_vector,
        cirq.Simulator().simulate(ideal).final_state_vector.conj(),
    )
    return float(np.trace(rho @ ideal_rho).real)


def repetition_code_memory(
    n_data: int = 3,
    rounds: int = 1,
    data_error_p: float = 0.01,
    measurement_error_p: float = 0.05,
    seed: int | None = None,
) -> dict:
    """Run a Stim repetition-code memory experiment and report detection/logic rates."""
    import stim

    circuit = stim.Circuit()
    data = list(range(n_data))
    ancilla = list(range(n_data, n_data + n_data - 1))
    for q in data:
        circuit.append("R", [q])
    for _ in range(rounds):
        for i in range(n_data - 1):
            circuit.append("CNOT", [data[i], ancilla[i]])
        for i in range(n_data - 1):
            circuit.append("X_ERROR", [data[i]], data_error_p)
        for a in ancilla:
            circuit.append("MR", [a], measurement_error_p)
    for q in data:
        circuit.append("M", [q])
    detector_count = (n_data - 1) * rounds
    for i in range(detector_count):
        circuit.append("DETECTOR", [stim.target_rec(-n_data - detector_count + i)])
    sampler = circuit.compile_detector_sampler(seed=seed)
    detections, _ = sampler.sample(shots=1000, separate_observables=True)
    return {
        "n_data": n_data,
        "rounds": rounds,
        "data_error_p": data_error_p,
        "measurement_error_p": measurement_error_p,
        "detection_event_rate": float(detections.mean()),
    }


def noise_sweep(
    circuit: cirq.Circuit,
    noise_levels: np.ndarray,
    channel: str = "depolarize",
) -> list[dict]:
    """Simulate a circuit under increasing noise and track its final-state purity."""
    rows = []
    for p in noise_levels:
        noisy = circuit.with_noise(NOISE_CHANNELS[channel](float(p)))
        rho = cirq.DensityMatrixSimulator().simulate(noisy).final_density_matrix
        purity = float(np.trace(rho @ rho).real)
        rows.append({"noise_level": float(p), "channel": channel, "purity": purity})
    return rows
