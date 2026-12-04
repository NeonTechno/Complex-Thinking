# Framework compatibility matrix

All combinations below were **actually tested** in this repository's
development environment (Linux x86_64, CPU). "Tested" means: installed, imported,
and exercised by at least one test or executed example. Nothing on this page
is transcribed from external compatibility charts.

## Tested combinations

| Stack | Python | Packages (exact tested versions) | Environment |
|---|---|---|---|
| Core | 3.12.14 | numpy 2.5.5, torch 2.15.0+cu132 (CPU use), scikit-learn 1.9.1, cirq-core 1.7.0 | `.venv` |
| Quantum | 3.12 | cirq 1.7.0, cirq-core 1.7.0, stim 1.16.0, openfermion 1.8.1 | `.venv-quantum` |
| TensorFlow | 3.12 | tensorflow 2.18.1, tensorflow-quantum 0.7.6, tf-keras, jax 0.5.3, jaxlib 0.5.3, pennylane 0.45.1, numpy 2.0.2 | `.venv-tf` |

## Known incompatibilities and constraints (verified)

1. **TensorFlow ↔ NumPy.** TF 2.18 pins `numpy < 2.1` (tested with 2.0.2);
   the core stack runs on numpy 2.5. Installing both stacks into one
   environment forces numpy downgrades that break torch 2.15 builds. Keep
   them in separate environments (separate `pip install -e ".[...]"` calls).
2. **TensorFlow Quantum ↔ Keras 3.** TFQ 0.7.6 fails against Keras 3 with
   `ValueError: 'name' must be passed as a keyword argument` (its
   `add_weight` call uses the Keras 2 positional form). Fix: install
   `tf-keras` and set `TF_USE_LEGACY_KERAS=1` before importing.
3. **TFQ wheels.** TFQ 0.7.6 ships cp312 wheels against TF 2.18.x only.
   There is no TFQ for TF 2.19+.
4. **qsim.** `qsim-cirq` publishes no cp312/x86_64 Linux wheel at test
   time; installing from source was not attempted. `simulation.qsim_available()`
   returns False and the code falls back to Cirq's simulator.
5. **Cirq 1.7 API.** `cirq.Ry`/`cirq.Rz` take keyword-only `rads=`;
   positional angle construction raises `TypeError`. `cirq.Symbol` no longer
   exists — use `sympy.Symbol`.
6. **Cirq state-vector endianness.** `Simulator.simulate(...).final_state_vector`
   indexes `qubit_order[0]` as the most significant bit. Comparisons against
   `np.fft.fft` require bit-reversing the index. Our QFT matches
   `cirq.qft` exactly (tests assert this).
7. **OpenFermion chemistry.** Constructing a `MolecularData` from geometry
   without running a chemistry driver raises `MissingCalculationError`;
   use the bundled precomputed `.hdf5` datasets (as
   `examples/quantum_openfermion.py` does) or install Psi4/PySCF.
8. **Hybrid learning rate.** The PQC needs Adam lr ≈ 0.05; the shared
   classical default (1e-3) leaves it near chance. Benchmarks therefore
   train the hybrid in a separate run with its own learning rate
   (`experiments/run_lab_benchmarks.py`).

## Extras map (pyproject.toml)

| Extra | Installs | Notes |
|---|---|---|
| `dev` | pytest, ruff, matplotlib | core development |
| `quantum` | cirq 1.7.0, cirq-core 1.7.0, stim 1.16.0, openfermion 1.8.1, sympy | CPU-only, small |
| `tensorflow` | tensorflow >=2.18,<2.19 | Keras 3 by default |
| `tensorflow-quantum` | tensorflow + tensorflow-quantum 0.7.6 + tf-keras | requires `TF_USE_LEGACY_KERAS=1` |
| `jax` | jax/jaxlib 0.5.x | import-verified; no integration code yet |
| `pennylane` | pennylane | tested 0.45.1 |
| `scipy` | scipy | optional STFT acceleration |

## GPU notes

Everything here runs CPU-first. PyTorch in the dev environment is a CUDA
build but only CPU execution is exercised. TensorFlow installs CPU wheels
by default via `pip`. Quantum simulators used here (Cirq state-vector,
Stim) are CPU tools; GPU acceleration would come from qsim, which is
blocked by the wheel gap above.
