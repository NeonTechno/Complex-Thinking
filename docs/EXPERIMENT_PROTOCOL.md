# Experiment protocol (as executed)

This document describes the protocol that produced every committed result, so that each experiment can be
re-run end-to-end.

## Environment

- Python 3.10+ (executed on 3.12.14), PyTorch ≥ 2.1 (2.15.0), scikit-learn ≥ 1.3 (1.9.1), NumPy (2.5.5).
- Device: CPU (no GPU used; the workload is small MLPs on ≤ 2,400 samples).
- `pip install -e ".[dev]"`.

## Standard controls applied to every comparison

- Same dataset instance per seed (identical train/test points and labels across models for a given seed).
- Same optimiser (Adam), learning rate (1e-3), epochs (100; 150 for spiral), full-batch training.
- Model capacity reported as trainable real scalar parameter count (`count_parameters`); a parameter-matched
  real control (`real_matched`, hidden widths found by `match_real_hidden`) is included in every comparison.
- 10–20 seeds per configuration; results reported as mean ± std; paired hypotheses tested with a two-sided
  sign-flip permutation test (10,000 permutations) on per-seed paired differences.
- No per-model tuning; budgets are identical by construction (a known limitation for absolute numbers).
- Every run writes an immutable directory `results/runs/<prefix>-<UTC timestamp>-<uuid>/` containing
  `config.json`, `metrics.csv`, `summary.json`, `environment.json` (git commit, library versions, platform).
  Existing run directories are never overwritten (`prepare_output_dir` raises on collision).

## Datasets

| name | construction | test distribution |
|---|---|---|
| `two_moons` | sklearn two-moons, train noise 0.15 | clean moons + N(0, 0.35²) |
| `circles` | sklearn concentric circles (factor 0.4), train noise 0.15 | clean circles + N(0, 0.35²) |
| `spiral` | two-arm spiral, 1.75 turns, train noise 0.15 | clean spiral + N(0, 0.35²) |
| `conflict` | view 1 = moons of true label; view 2 = moons of a label flipped with probability p | same, test noise 0.35 |
| `blobs_shift` | two Gaussian blobs, std 0.3 | test blob centres shifted by Δx |

Test noise, shift and conflict level are independent variables; training data never contains the test
transformation unless stated.

## Models (presets in `MODEL_PRESETS`)

- `real`: RealMLP, hidden (64, 64), GELU — 4482 params at width 32.
- `real_matched`: RealMLP with hidden (46, 46) — 2394 params, matched to the complex model.
- `complex`: ComplexMLP, cartesian in/out, modReLU — 2434 params.
- `complex_phase`: readout (log|z|, cos θ, sin θ) — 2498 params.
- `complex_phase_only`: readout (cos θ, sin θ) — 2434 params.
- `complex_no_phase`: readout log|z| (phase-ablated control) — 2370 params.
- `complex_phase_polar`: readout (log|z|, raw θ) — discontinuity control.
- `complex_input_magnitude` / `_zero_phase` / `_random_phase`: input phase ablations.
- `complex_polar_input`: polar input encoding (provably identical to `complex`).
- `complex_cardioid`, `complex_split_relu`: activation variants.
- `complex_polar_weights`: W = m·e^{iθ} parameterisation.

## Executed experiments and exact commands

```bash
python experiments/run_experiments.py pilot   --seeds $(seq 0 19)
python experiments/run_experiments.py phase_a --seeds $(seq 0 19)
python experiments/run_experiments.py phase_b --seeds $(seq 0 9)
python experiments/run_experiments.py phase_c --seeds $(seq 0 9)
python experiments/run_experiments.py phase_d --seeds $(seq 0 9)
python experiments/run_experiments.py phase_e --seeds $(seq 0 9)
python experiments/run_experiments.py math    --seeds $(seq 0 9)
python experiments/analyse_results.py
python experiments/make_figures.py
```

CLI equivalents:

```bash
complex-thinking run --models real complex complex_phase --seeds 0 1 2 --epochs 100
complex-thinking compare results/runs/<run-id>
complex-thinking report results/runs/<run-id> --baseline real --treatment complex_phase
complex-thinking list --path results/runs
```

## Metrics

Accuracy, NLL, ECE (10 bins, edge-corrected), Brier score, AURC (risk–coverage), selective accuracy at 80%
coverage, mean confidence, predictive entropy; OOD AUROC of confidence; hidden-magnitude error AUROC
(complex models). Parameter count and wall-clock training time are recorded per run.

## Statistical analysis

Paired per-seed differences between model families; two-sided sign-flip permutation test (exact under the
null of exchangeable differences, valid at these seed counts where t-intervals are borderline); 95% CIs as
1.96·std/√n (normal approximation, reported alongside exact permutation p-values).

## Reporting rules

Raw per-seed CSVs are committed; no metric is reported that is not present in a committed `metrics.csv`.
Negative results are reported with the same prominence as positive ones. Hypotheses are labelled as such;
only paired-test-backed statements are called findings.
