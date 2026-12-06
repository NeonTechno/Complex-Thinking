# Experiment catalog

Every experiment below lists what was **actually executed**, where, and
with what configuration. Raw metrics live in `results/runs/`; the
long-running research programme (phase ablations, noise robustness,
calibration, conflicting-evidence datasets) is documented in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) and the historical
research reports (`RESEARCH_REPORT.md`, `RESULTS.md`, `EXPERIMENT_LOG.md`).

---

## E1 — Lab cross-framework benchmark (`lab-benchmark`)

- **Run id:** `results/runs/lab-benchmark`
- **Question:** How do real, complex, ablated-complex, sklearn and hybrid-quantum
  classifiers compare on identical data, seeds and budgets under one harness?
- **Config:** two moons, n = 1000 (800 train / 200 test), seeds 0–9, 150 epochs
  full-batch Adam. Classical models lr = 1e-3; hybrid PQC lr = 0.05 (its own
  tuned value, see FRAMEWORK_COMPATIBILITY.md item 8). 4 qubits × 2 layers.
- **Executed:** yes, locally (CPU), `experiments/run_lab_benchmarks.py`.

| Model | Params | Accuracy (mean ± std, 10 seeds) | NLL | ECE |
|---|---|---|---|---|
| complex_no_phase | 2370 | **0.8792 ± 0.0182** | 0.3313 | 0.0637 |
| sklearn_mlp | 2347 | 0.8752 ± 0.0224 | 0.5592 | 0.0975 |
| complex_phase | 2498 | 0.8688 ± 0.0184 | 0.3334 | 0.0395 |
| torch_dense | 4482 | 0.8512 ± 0.0254 | 0.3636 | 0.0561 |
| torch_dense_matched | 2394 | 0.8392 ± 0.0267 | 0.3851 | 0.0627 |
| complex:complex | 2434 | 0.8392 ± 0.0317 | 0.3988 | 0.0635 |
| hybrid_pqc (16+10 params) | 26 | 0.7416 ± 0.0280 | 1.0745 | 0.2005 |
| complex_input_magnitude | 2434 | 0.6432 ± 0.0559 | 0.6138 | 0.0794 |

**Honest reading.** With seed-std ~0.02, complex_phase / complex_no_phase /
sklearn / torch_dense are statistically close (±1.4 pp). The large,
reliable gaps are elsewhere: (i) the input-magnitude ablation is
catastrophically worse (−23 pp) — the complex MLP's input *phase*
representation matters; (ii) the hybrid PQC (26 parameters) trails all
classical models by ~10–14 pp and calibrates poorly (ECE 0.20, NLL 1.07).

Contrast with the earlier research-pipeline runs (Mission-1 report): there,
phase readout beat no-phase. In this harness the ordering flips (no_phase
+1.0 pp over phase, overlapping CIs). Both orderings are consistent with
"phase-aware variants are competitive; neither dominates reliably at this
scale". Claiming a consistent phase advantage would be overfitting to one
pipeline.

## E2 — Cost scaling (`lab-benchmark-scaling`)

- **Executed:** yes, locally. `run_scaling_benchmark`, 5 train steps each, seed 0.

| Model (torch dense) | n = 100 | n = 1,000 | n = 10,000 (s / 5 steps) |
|---|---|---|---|
| real_small (32) | 0.0053 | 0.0056 | 0.0126 |
| real_medium (128) | 0.0047 | 0.0070 | 0.0218 |
| real_large (512×512) | 0.0117 | 0.0287 | 0.2601 |

Peak Python-heap memory stayed < 8 KB in all cases (tracemalloc excludes
tensor arenas; treat as overhead indicator only). Time scales linearly in
n within this range.

## E3 — Quantum toolkit validation suite

- **Executed:** yes, locally, `.venv-quantum` (cirq 1.7.0 / stim 1.16.0).
- State-preparation fidelities vs analytic targets ≈ 1 − 3.4e-8 (Bell, GHZ-4, W-2).
- QFT unitary == `cirq.qft` exactly (n = 2, 3); round-trip recovery P = 1.0 for all 8 basis states.
- Grover: P(marked) = 0.9453 for all 8 marked indices (n = 3, 2 iterations).
- Deutsch–Jozsa: P(data all-zero) = 1.0 constant / 0.0 balanced.
- Depolarised Bell fidelity: 1.000 / 0.967 / 0.846 / 0.717 at p = 0 / 0.01 / 0.05 / 0.1.
- Stim repetition code (n = 3, 6 rounds): detection-event rate 0.019 / 0.042 / 0.080 at data error 0.005 / 0.01 / 0.02.
- H₂ ground-state energy via OpenFermion Jordan–Wigner diagonalisation: **−1.137270 Hartree** (0.7414 Å, sto-3g).

## E4 — Hybrid quantum-classical training

- **Executed:** yes. Own numpy PQC simulator (matches Cirq to 1.8e-7);
  parameter-shift gradients (match finite differences to 1e-5).
- Two moons, 4 qubits, 2 layers: test accuracy ≈ 0.73 after 30 epochs
  (n = 800). Under the lab harness (150 epochs, 10 seeds): 0.7416 ± 0.0280.
- **TFQ variant** (experimental): 4-qubit PQC + Dense head, parameter-shift
  differentiator, 30 epochs: **0.65 test accuracy** (chance 0.5). Weak but
  real learning; see TENSORFLOW_GUIDE.md for the legacy-Keras requirement.
- **PennyLane variant:** QNode forward + analytic gradients verified
  (⟨Z₀⟩ = 0.9553 for θ = (0.3, −0.7)).

## E5 — Complex signal processing

- **Executed:** yes (`examples/complex_signal.py`, unit tests).
- 10 Hz tone → instantaneous frequency 9.865 Hz (edge effects excluded).
- 5–20 Hz band-pass on a 10 + 80 Hz mixture → peak at 10.0 Hz.
- STFT magnitude/phase shapes verified.

## E6 — Deep research programme (Mission-1 pipeline)

- **Executed:** yes, extensively, before the lab expansion; see
  `RESEARCH_REPORT.md`, `RESULTS.md`, `EXPERIMENT_LOG.md` and
  `results/` + `figures/` for the phase-ablation, noise-robustness,
  conflicting-evidence and calibration studies. The lab expansion preserved
  this pipeline unchanged (`complex_thinking/experiment.py`,
  `cli.py run/compare/report` still target it).

## G — Complex Cognitive Dynamics (`experiment/complex-cognitive-dynamics` branch)

- **Question:** do complex-valued recurrent dynamics improve belief
  representation, contradiction handling, counterfactual imagination and
  belief revision over parameter-matched real baselines?
- **Config:** five synthetic evidence datasets (conflict, temporal,
  counterfactual, misleading, multistep), n = 1500 each (70/15/15 split),
  16 main models, 20 seeds, max 300 epochs with validation early stopping,
  per-(model, dataset) learning-rate selection on a frozen validation grid
  (seeds 0–2, frozen before any test evaluation).
- **Executed:** yes, locally (CPU), `experiments/run_experiment_g.py`
  (commands: `select_lr`, `main`, `symbolic`, `ablations`, `advanced`).
- **Artifacts:** `results/experiment_g/` (raw per-seed metrics,
  `analysis/` summary + Holm-corrected paired permutation tests,
  `RESEARCH_REPORT.md`), `figures/experiment_g/`,
  `docs/EXPERIMENT_G.md`, `docs/COMPLEX_COGNITIVE_DYNAMICS.md`.
- **Status:** executed and analysed on the experiment branch; conclusions
  and caveats in `results/experiment_g/RESEARCH_REPORT.md`.

## H — Phase Geometry, Noise Anisotropy & Learned Representations
(`experiment/phase-noise-geometry` branch)

- **Question:** can we predict when phase-aware representations beat
  parameter-matched real models by measuring the geometry of the noise
  (radial vs angular vs Cartesian) and the features, instead of running
  every configuration? Does the Experiment F advantage survive higher-
  dimensional feature pairing and transfer to a real signal dataset?
- **Config:** energy-matched noise families (rho = 0.01/0.1/0.5/1.0,
  exact bisection calibration), three synthetic datasets plus UCR GunPoint,
  20 seeds, frozen F hyperparameters, paired statistics with Holm
  correction; explicit polar-feature real models and learned pairing as
  fairness controls; 10 numerical verification checks for all mathematical
  claims.
- **Executed:** yes, locally (CPU): H1 (3 datasets x 20 seeds x 8 models
  x 17 conditions), H2 predictor analysis, H3 pairing (2 datasets x 20
  seeds x ~20 configurations), H4 GunPoint (10 representations x 20 seeds),
  H5 transformation generalisation + rotation augmentation, input-phase
  ablations, latent-geometry probes.
- **Artifacts:** `results/experiment_h/` (raw per-seed metrics in
  `results/runs/H*`, analysis JSON/CSV, `RESEARCH_REPORT.md`),
  `figures/experiment_h/`, `docs/EXPERIMENT_H.md`, drivers in
  `experiments/experiment_h/`, tests in `tests/experiment_h/`.
- **Status:** executed and analysed on the experiment branch; conclusions
  and caveats in `results/experiment_h/RESEARCH_REPORT.md`.

## Proposed, not yet executed

- JAX complex-valued MLP benchmark (extra exists, integration code does not).
- qsim-backed circuit simulation (no wheels for this platform).
- Quantum-error-correction scaling curves beyond the repetition code
  (e.g. surface-code Stim experiments).
- Hardware-execution of any hybrid model (no quantum device access).
