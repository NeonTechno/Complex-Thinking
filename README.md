# Complex-Thinking

**An experimental research project on complex-valued representations in neural networks.**

## Research question

Can complex-valued neural representations—especially phase-sensitive transformations—offer measurable advantages over conventional real-valued representations when learning from noisy, ambiguous, or conflicting information?

This repository starts with a controlled, reproducible comparison. It does **not** assume complex-valued models are superior. Positive, negative, and inconclusive results are all useful.

## Research principles

- Compare against a clear real-valued baseline.
- Keep datasets, train/test splits, seeds, and optimization budgets controlled.
- Report parameter counts and computational cost, not accuracy alone.
- Repeat experiments across multiple seeds and report variability.
- Preserve configurations and raw machine-readable results.
- Avoid claims about quantum behaviour, consciousness, or "new thinking" without direct evidence.

## First experiment: noisy two-moons classification

The initial benchmark trains:
1. A real-valued multilayer perceptron.
2. A complex-valued multilayer perceptron with complex weights and a modReLU-style activation.

Both models receive the same two-dimensional inputs and data splits. The complex model maps the two real input coordinates to one complex input. The real baseline uses a wider real hidden representation. Parameter counts are reported because the architectures are not mathematically identical.

Evaluation includes:
- Accuracy
- Negative log-likelihood (NLL)
- Expected calibration error (ECE)
- Parameter count
- Training time
- Performance under a higher-noise test distribution

This is a **pilot benchmark**, not sufficient evidence for a general claim about complex-valued AI.

## Quick start

Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
```

Run a small experiment:

```bash
complex-thinking run --seeds 0 1 2 --epochs 50 --output results/pilot
```

Or:

```bash
python -m complex_thinking.cli run --seeds 0 1 2 --epochs 50 --output results/pilot
```

Run tests:

```bash
pytest
```

The runner writes:
- `metrics.csv`: one row per model and seed
- `summary.json`: mean and standard deviation across seeds
- `config.json`: experiment settings

## The research lab (ecosystem integration)

Complex-Thinking is now a modular research laboratory spanning complex-valued
classical computing, multi-framework ML and classically simulated quantum
computing:

- **`complex_thinking/complex/`** — complex convolutions, complex losses, analytic-signal/STFT signal processing.
- **`complex_thinking/classical_ml/`** — PyTorch and TensorFlow/Keras model zoos behind one unified adapter interface.
- **`complex_thinking/quantum/`** — Cirq state preparation, QFT/Grover/Deutsch–Jozsa/teleportation, noise channels, Stim error-correcting-code experiments.
- **`complex_thinking/hybrid/`** — parameter-shift-trained hybrid quantum-classical PQC (verified against Cirq to 1e-7).
- **`complex_thinking/benchmarks/`** — cross-framework benchmark runner with shared datasets, seeds and metrics.
- **`complex_thinking/integrations/`** — ecosystem probe: `complex-thinking ecosystem`.

Optional extras install the heavy stacks separately (TensorFlow 2.18,
TensorFlow Quantum 0.7.6 with `TF_USE_LEGACY_KERAS=1`, Cirq 1.7 + Stim 1.16 +
OpenFermion 1.8, PennyLane). Statuses, tested versions and known
incompatibilities are documented in
[docs/ECOSYSTEM.md](docs/ECOSYSTEM.md) and
[docs/FRAMEWORK_COMPATIBILITY.md](docs/FRAMEWORK_COMPATIBILITY.md).

Runnable demonstrations live in `examples/` (states, algorithms, noise,
hybrid training, TFQ, PennyLane, OpenFermion H₂, complex signal processing)
and the lab benchmark in `experiments/run_lab_benchmarks.py`.

All quantum execution is classical simulation; no quantum advantage is
claimed. See [docs/QUANTUM_MACHINE_LEARNING.md](docs/QUANTUM_MACHINE_LEARNING.md).

## Project layout

```
src/complex_thinking/
  models.py       # real and complex neural networks
  data.py         # controlled synthetic data
  metrics.py      # accuracy, NLL, ECE
  experiment.py   # training and evaluation
  cli.py          # command-line interface (run/compare/report/list + lab commands)
  complex/        # complex convolutions, losses, signal processing
  classical_ml/   # PyTorch + TensorFlow model zoo, unified adapters
  quantum/        # Cirq states, circuits, simulation, noise; Stim codes
  hybrid/         # parameter-shift PQC + PyTorch hybrid training
  benchmarks/     # cross-framework benchmark runner
  integrations/   # ecosystem probe
  visualization/  # plots
tests/            # unit + integration tests (skips optional stacks gracefully)
examples/         # runnable demos for every integrated stack
experiments/      # experiment drivers and analysis
```

## Research roadmap

1. **Pilot replication:** verify the baseline and complex model run end-to-end.
2. **Fairness checks:** parameter-matched and compute-matched comparisons; multiple initializations.
3. **Phase ablations:** compare complex model, phase-sensitive model, and phase-ablated control.
4. **Uncertainty:** calibration, selective prediction, and out-of-distribution tests.
5. **Conflicting evidence:** construct controlled tasks where input features disagree.
6. **External validation:** publish experiment artifacts and model/data cards on Hugging Face.

## Reproducibility

Every run records its seed, noise levels, optimizer settings, model sizes, and software versions where available. Do not compare runs unless their configurations and evaluation data are known.

## Compute

The first benchmark is CPU-friendly and should run in a notebook or local Python environment. Modal or Hugging Face Jobs can be added when experiments need parallel runs or GPUs. Start with smoke tests before spending on accelerators.

## Lab CLI commands

Beyond `run` / `compare` / `report` / `list` (research pipeline), the CLI
now exposes the lab:

```
complex-thinking ecosystem [--json]              # probe installed libraries
complex-thinking examples                        # list runnable demos
complex-thinking benchmark --models torch_dense complex:complex_phase --seeds 0 1 2
complex-thinking quantum --demo states|qft|grover|deutsch_jozsa|teleportation|noise|stim
complex-thinking tensorflow --demo dense|cnn     # requires [tensorflow] extra
complex-thinking pytorch --demo dense|cnn|sequence
complex-thinking complex --demo signal|conv|losses
```

## Experiment G — Complex Cognitive Dynamics (research branch)

Experiment G investigates whether complex-valued recurrent dynamics improve
the representation and revision of competing hypotheses: belief
representation, contradiction handling, counterfactual imagination and
belief revision, on five controlled synthetic evidence datasets with
parameter-matched real baselines, a hybrid neuro-symbolic model, 10
ablations and seed-joined paired statistics.

This is a research investigation, not an established result. The protocol,
architecture, datasets, statistical methodology and honesty rules are
documented in [docs/EXPERIMENT_G.md](docs/EXPERIMENT_G.md) and
[docs/COMPLEX_COGNITIVE_DYNAMICS.md](docs/COMPLEX_COGNITIVE_DYNAMICS.md).
Executed-run metrics, statistical tests and the research report live in
`results/experiment_g/` (see `RESEARCH_REPORT.md` there), figures in
`figures/experiment_g/`, and the drivers in `experiments/run_experiment_g.py`
plus `experiments/experiment_g/config.yaml`.

## Experiment H — Phase Geometry, Noise Anisotropy & Learned Representations (research branch)

Experiment H extends Experiment F's phase-geometry findings: it separates
radial from angular noise under energy-matched calibration, searches for a
noise-geometry statistic that predicts when phase-aware representations help,
tests feature pairing in higher dimensions, validates on a real-world
signal dataset (UCR GunPoint via STFT), probes transformation generalisation
and visualises latent phase/magnitude dynamics with circular statistics.

This is a research investigation, not an established result. The protocol and
noise-geometry mathematics are documented in
[docs/EXPERIMENT_H.md](docs/EXPERIMENT_H.md); executed-run metrics, the
noise-math verification record and the research report live in
`results/experiment_h/` (see `RESEARCH_REPORT.md` there), figures in
`figures/experiment_h/`, drivers in `experiments/experiment_h/`, and the
reusable modules in `src/complex_thinking/` (`circular.py`,
`noise_geometry.py`, `pairing.py`, `signals.py`).

## Status

**Status:** Executed research programme (2026-12-04 experiment cycle) + unified lab expansion

The full programme — pilot baseline, phase-information ablations, conflicting-evidence, robustness,
uncertainty/OOD, generalisation and mathematical investigations (~3,000 training runs, 10–20 seeds each) —
has been executed on CPU. Headline findings (see [RESULTS.md](RESULTS.md) and
[RESEARCH_REPORT.md](RESEARCH_REPORT.md)):

- The vanilla complex MLP does **not** outperform a parameter-matched real MLP (slightly worse, p ≤ 1e-3).
- A phase-aware readout, (log|z|, cos θ, sin θ) of the hidden state, provides a statistically significant
  advantage on two-moons and conflict tasks (up to +6.8pp accuracy, ~56% of the parameters), but the
  advantage **inverts** on circles and spiral. It behaves as an invariance/normalisation effect, not a
  property of complex arithmetic itself.
- No uncertainty or OOD-detection benefit was found for any complex variant.

Raw metrics live in `results/runs/`, figures in `figures/`, methodology in
[docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md), and the mathematical analysis in
[docs/MATHEMATICAL_FOUNDATIONS.md](docs/MATHEMATICAL_FOUNDATIONS.md).

Lab expansion verification (executed locally, 2026-12-04 cycle): 70 tests pass
in the core environment (2 TF tests skipped gracefully), 18 quantum/hybrid tests
pass in the quantum environment, TensorFlow integration tests pass in the TF
environment, and all `examples/` scripts run end-to-end. Cross-framework
benchmark numbers: [docs/EXPERIMENT_CATALOG.md](docs/EXPERIMENT_CATALOG.md).
