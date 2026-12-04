"""State-vector simulation, measurement and probability distributions (Cirq)."""

import cirq
import numpy as np


def simulate_statevector(circuit: cirq.Circuit, param_resolver: cirq.ParamResolver | None = None) -> np.ndarray:
    result = cirq.Simulator().simulate(circuit, param_resolver=param_resolver)
    return result.final_state_vector


def measurement_probabilities(circuit: cirq.Circuit, param_resolver: cirq.ParamResolver | None = None) -> np.ndarray:
    state = simulate_statevector(circuit, param_resolver)
    return np.abs(state) ** 2


def sample_measurements(
    circuit: cirq.Circuit,
    repetitions: int = 1000,
    param_resolver: cirq.ParamResolver | None = None,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    simulator = cirq.Simulator(seed=seed)
    result = simulator.run(circuit, param_resolver=param_resolver, repetitions=repetitions)
    return {key: np.asarray(value) for key, value in result.measurements.items()}


def expectation_values(
    circuit: cirq.Circuit,
    observables: list[cirq.PauliString],
    param_resolver: cirq.ParamResolver | None = None,
) -> np.ndarray:
    result = cirq.Simulator().simulate_expectation_values(
        circuit, observables, param_resolver=param_resolver
    )
    return np.array([value.real for value in result])


def qsim_available() -> bool:
    try:
        import qsimcirq  # noqa: F401
    except ImportError:
        return False
    return True


def simulator_backend() -> str:
    if qsim_available():
        return "qsim"
    return "cirq-statevector"
