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

## Project layout

```
src/complex_thinking/
  models.py       # real and complex neural networks
  data.py         # controlled synthetic data
  metrics.py      # accuracy, NLL, ECE
  experiment.py   # training and evaluation
  cli.py          # command-line interface
tests/
  test_models.py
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

## Status

**Status:** Executed research programme (2026-12-04 experiment cycle)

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
