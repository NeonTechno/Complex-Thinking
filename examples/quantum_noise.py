"""Noise simulation: depolarized Bell states and a Stim repetition code.

Run: python examples/quantum_noise.py
Requires: pip install 'complex-thinking[quantum]'
"""

from complex_thinking.quantum.noise import (
    noisy_bell_fidelity,
    repetition_code_memory,
)


def main() -> None:
    print("Depolarising noise on Bell-state preparation:")
    for p in (0.0, 0.01, 0.05, 0.1):
        fidelity = noisy_bell_fidelity(p, repetitions=4000)
        print(f"  p={p:<5} fidelity={fidelity:.4f}")

    print("Stim repetition-code memory experiment (n=3, rounds=6):")
    for data_error_p in (0.005, 0.01, 0.02):
        result = repetition_code_memory(
            n_data=3, rounds=6, data_error_p=data_error_p, measurement_error_p=2 * data_error_p, seed=0
        )
        print(f"  data_p={data_error_p}: detection_event_rate={result['detection_event_rate']:.4f}")


if __name__ == "__main__":
    main()
