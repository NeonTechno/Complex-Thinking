# Google Quantum AI ecosystem in Complex-Thinking

Google's open-source quantum stack is integrated as **classical simulation
tooling**. Nothing in this repository connects to quantum hardware, and no
result here implies quantum advantage.

| Library | Status | Tested version | Used in |
|---|---|---|---|
| Cirq | integrated | 1.7.0 | `quantum/` states, circuits, simulation |
| Stim | integrated | 1.16.0 | `quantum/noise.py` repetition-code memory |
| OpenFermion | experimental | 1.8.1 | `examples/quantum_openfermion.py` (H₂ Hamiltonian) |
| TensorFlow Quantum | experimental | 0.7.6 | `examples/tfq_hybrid.py` |
| qsim | documented-only | no wheels for this platform (cp312/x86_64 as of testing) | — |
| Qualtran | documented-only | — | — |
| ReCirq | documented-only | — | — |

## Cirq (`quantum/`)

Cirq programs circuits as sequences of operations on qubit grids with
explicit moment structure. What we implement and test:

- **State preparation** (`states.py`): |0…0⟩, |+⟩, Bell, GHZ (any n), W (n = 2).
  Circuits are verified by state-vector fidelity against analytic targets
  (tests + `examples/quantum_states.py`).
- **Algorithms** (`circuits.py`): QFT (verified unit-for-unit against
  `cirq.qft`), Grover search (P(marked) ≈ 0.945 for n = 3 after
  π/4·√N ≈ 2 iterations), Deutsch–Jozsa (constant/balanced separation),
  teleportation.
- **Simulation** (`simulation.py`): state-vector simulation, measurement
  probabilities, sampling, expectation values. `qsim_available()` reports
  whether the qsim backend could be imported.
- **Noise** (`noise.py`): depolarising/thermal channels, noisy Bell-state
  fidelity (monotonically decreasing in noise strength, measured), and a
  Stim repetition-code memory experiment.

**Cirq API notes** (learned the hard way, Cirq 1.7): rotation gates take
keyword-only `rads=` (e.g. `cirq.Ry(rads=theta)`); `cirq.Symbol` is long
gone in favour of `sympy.Symbol`; state vectors index `qubit_order[0]` as
the *most significant* bit, which matters when comparing against NumPy DFT
conventions.

## Stim (`quantum/noise.py`)

Stim is a high-performance stabilizer-circuit sampler. The repetition-code
memory experiment builds a distance-3 code with noisy CNOTs and noisy
ancilla measurement over multiple rounds, then reports the detection-event
rate. All sampling is classical Monte Carlo over a stabilizer circuit.

## OpenFermion (`examples/quantum_openfermion.py`)

OpenFermion translates electronic-structure problems into qubit operators.
The example loads the bundled precomputed H₂ molecule (sto-3g, 0.7414 Å),
applies the Jordan–Wigner transform and diagonalises the 4-qubit
Hamiltonian, recovering the ground-state energy −1.1373 Hartree. Running
*new* chemistry calculations requires an external chemistry driver (Psi4 or
PySCF) which is not installed here.

## TensorFlow Quantum

See [TENSORFLOW_GUIDE.md](TENSORFLOW_GUIDE.md). Experimental: legacy-Keras
requirement, tested on two moons with honest results.

## qsim, Qualtran, ReCirq

- **qsim** — Cirq's high-performance GPU/CPU simulator. No wheels published
  for our platform/Python combination at test time, so it is
  documented-only. `simulation.qsim_available()` degrades gracefully.
- **Qualtran** — resource estimation for fault-tolerant algorithms;
  document-only until a concrete use case exists.
- **ReCirq** — research experiment scaffolding on Cirq; its experiments
  assume hardware or heavy simulation. Documented-only.

## Links

- Cirq: https://quantumai.google/cirq — Apache-2.0
- Stim: https://github.com/quantumlib/Stim — Apache-2.0
- OpenFermion: https://quantumai.google/openfermion — Apache-2.0
- TFQ: https://www.tensorflow.org/quantum — Apache-2.0
- qsim: https://quantumai.google/qsim — Apache-2.0
