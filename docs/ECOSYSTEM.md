# The Complex-Thinking ecosystem

Complex-Thinking is a modular research laboratory connecting complex-valued
classical computing, multi-framework machine learning and (classically
simulated) quantum computing. This page is the map of the whole integration;
the specialised guides cover individual areas.

## Module map

| Module | Purpose | Status |
|---|---|---|
| `complex_thinking/models.py`, `data.py`, `metrics.py`, `experiment.py` | Core complex-valued MLP research stack | integrated |
| `complex_thinking/complex/` | Complex convolutions, losses, signal processing | integrated |
| `complex_thinking/classical_ml/` | PyTorch + TensorFlow/Keras model zoo, unified adapters | integrated (torch), integrated (tf) |
| `complex_thinking/quantum/` | Cirq-based states, algorithms, simulation, noise; Stim code | integrated (classical simulation) |
| `complex_thinking/hybrid/` | Parameter-shift PQC + PyTorch hybrid learning | integrated |
| `complex_thinking/benchmarks/` | Unified cross-framework benchmark runner | integrated |
| `complex_thinking/integrations/` | Ecosystem probe (`complex-thinking ecosystem`) | integrated |
| `complex_thinking/visualization/` | Training/noise/measurement plots | integrated |

## Library status

Statuses are verified, not aspirational:

- **integrated** — real code in this repo runs against the library and is covered by tests or executed examples.
- **experimental** — working code exists but coverage is small; expect rough edges.
- **documented-only** — we describe the library, its license and its compatibility, but no tested integration exists in this repo.

| Library | Status | Tested version | Extra | License |
|---|---|---|---|---|
| NumPy | integrated | 2.5.5 (core), 2.0.2 (TF env) | core | BSD-3-Clause |
| PyTorch | integrated | 2.15.0 (CPU) | core | BSD-3-Clause |
| scikit-learn | integrated | 1.9.1 | core | BSD-3-Clause |
| Cirq | integrated | 1.7.0 | `quantum` | Apache-2.0 |
| Stim | integrated | 1.16.0 | `quantum` | Apache-2.0 |
| OpenFermion | experimental | 1.8.1 | `quantum` | Apache-2.0 |
| TensorFlow / Keras | integrated | 2.18.1 | `tensorflow` | Apache-2.0 |
| TensorFlow Quantum | experimental | 0.7.6 (+`tf-keras`) | `tensorflow-quantum` | Apache-2.0 |
| PennyLane | experimental | 0.45.1 | `pennylane` | Apache-2.0 |
| JAX | documented-only | 0.5.3 (import verified) | `jax` | Apache-2.0 |
| qsim | documented-only | no wheels for this platform | — | Apache-2.0 |
| QuTiP | documented-only | — | `qutip` | BSD-3-Clause |
| CuPy | documented-only | — | `cupy` | MIT |
| Qualtran | documented-only | — | — | Apache-2.0 |
| ReCirq | documented-only | — | — | Apache-2.0 |

The canonical probe is the CLI:

```
complex-thinking ecosystem           # human-readable table
complex-thinking ecosystem --json    # machine-readable
```

It imports every registered library, reads its version and reports status —
always trust this output over any documentation claim.

## Installation

Core (CPU-friendly):

```bash
pip install -e ".[dev]"
```

Optional stacks (separate environments recommended, see
[FRAMEWORK_COMPATIBILITY.md](FRAMEWORK_COMPATIBILITY.md)):

```bash
pip install -e ".[quantum]"               # Cirq + Stim + OpenFermion
pip install -e ".[tensorflow]"            # TF 2.18 / Keras
pip install -e ".[tensorflow-quantum]"    # TFQ 0.7.6 (needs TF_USE_LEGACY_KERAS=1)
pip install -e ".[pennylane]"
```

## Integrity notes

- All "quantum" execution in this repository is **classical simulation**
  (Cirq state-vector simulator, our own numpy PQC simulator, Stim sampling).
  No quantum hardware is connected and no quantum advantage is claimed.
- Complex-valued classical computing and quantum computing are **not** the
  same thing; see [COMPLEX_COMPUTING.md](COMPLEX_COMPUTING.md) and
  [QUANTUM_MACHINE_LEARNING.md](QUANTUM_MACHINE_LEARNING.md) for the
  distinction.
