# Experiment H — Phase Geometry, Noise Anisotropy & Learned Representations

**Branch:** `experiment/phase-noise-geometry`
**Predecessor:** Experiment F — Phase Geometry and Coordinate Invariance
**Companion experiments:** G (complex cognitive dynamics, separate branch)

## Research question

Experiment F found a conditional phase-aware advantage: it appears on
two-moons, survives held-out rotations after mixed-orientation training, and
disappears (or reverses) on circles and spiral; it is also fragile to
uniform rescaling of the input. Experiment H asks **why**:

> Can we predict when phase-aware representations outperform matched
> real-valued representations by measuring the geometry of the noise and
> features, rather than by running every model configuration?

Experiment H is designed around four independently falsifiable claims:

- **H-claim 1 (noise geometry).** The advantage depends on *which*
  perturbation subspace the noise lives in (radial vs angular vs Cartesian),
  not merely on how much noise there is.
- **H-claim 2 (predictability).** A statistic computable from data alone
  predicts the sign and size of the advantage on unseen configurations.
- **H-claim 3 (pairing).** In more than two dimensions, the advantage does
  not depend on the accidental (x, y) pairing of features.
- **H-claim 4 (transfer).** The advantage survives on a real signal dataset
  where the complex representation is mathematically justified (STFT).

## Noise model

All noise families are calibrated to the same **perturbation-to-signal
energy ratio** rho = E[|dz|^2] / E[|z|^2], at four levels (0.01, 0.1, 0.5,
1.0). Closed-form calibrations are exact for angular and Cartesian noise;
for radial and combined noise the magnitude is clamped at zero (a physically
realised perturbation cannot push a point through the origin), so a scalar
multiplier on the closed-form sigma is found by bisection so that the
*realised* energy matches the target on the actual batch. The exact angular
formula is sigma_theta^2 = -2 ln(1 - rho/2) (exact for Gaussian eps_t; the
small-angle approximation would overestimate sigma by ~18% at rho = 1).

Every mathematical claim used in the analysis is verified numerically by
`experiments/experiment_h/verify_noise_math.py` (10 checks, tolerances
documented in the script docstring; output in
`results/experiment_h/noise_math_verification.json`).

## Models

| Name | Representation |
|---|---|
| `real` | Real MLP, 2 hidden layers (64, 64), GELU |
| `real_matched` | Real MLP, hidden width searched to match `complex` parameter count |
| `complex` | Complex MLP, Cartesian readout |
| `complex_phase` | Complex MLP, phase-and-magnitude readout (log\|z\|, cos theta, sin theta) |
| `complex_phase_only` | Complex MLP, phase-only readout |
| `complex_no_phase` | Complex MLP, magnitude-only readout |
| `real_polar` | **New:** Real MLP on explicit per-pair (log r, cos theta, sin theta) features |
| `real_polar_matched` | `real_polar` with width searched to match `complex` parameters |
| `real_polar_phase_only` / `real_polar_magnitude_only` | Real models on the phase / magnitude slice only |
| `complex_learned_pairing` | **New:** trainable linear projection, then complex formation |

`real_polar` is the decisive fairness control: it receives exactly the same
per-pair information as the complex model's phase-and-magnitude readout but
performs no complex arithmetic.

## Experiments

### H1 — radial vs angular noise (main experiment)

Train once per (dataset, seed) on the frozen F protocol (train noise 0.15,
100 epochs, Adam 1e-3, full batch, width 32, depth 2); evaluate on clean +
4 noise families x 4 levels = 17 conditions. Datasets: two_moons, circles,
spiral (n = 2400, 20 seeds, identical splits across models).

Driver: `experiments/experiment_h/radial_angular_noise.py`.

### H2 — noise-geometry predictor

For every (dataset, noise_type, level) the H1 driver records geometry
statistics of the perturbed test set (phase stability, magnitude
variability, per-encoding feature distortions). H2 joins these to the
seed-paired accuracy deltas, fits linear predictors on the training
configurations (two_moons + circles, levels very_low..high) and evaluates
them on held-out configurations (spiral + extreme level).

Driver: `experiments/experiment_h/noise_geometry_analysis.py`.

### H3 — feature pairing in higher dimensions

Two datasets with more than two features (the 4-feature two-view `conflict`
dataset; `distractors` = two-moons plus six independent Gaussian features).
Pairing strategies: adjacent, domain, correlation-greedy, orthogonal
rotation, PCA rotation, three independent random pairings, learned
projection, plus unpaired real baselines. Evaluated on identity,
test-time feature permutation, and matched Cartesian noise.

Driver: `experiments/experiment_h/feature_pairing.py`.

### H4 — real-world signals (UCR GunPoint)

STFT (nperseg 32, hop 8) complex representation of the UCR GunPoint
time-series classification task (50 train / 150 test, length 150; source:
UCR Time Series Archive, Dau et al. 2019, arXiv:1909.09951,
https://timeseriesclassification.com/, free for research use; local copy
from the public mirror `github.com/ubaidur404786/edge32_gunpoint`). Ten
representation/model combinations at matched training budget, 20 seeds.
Series are z-normalised with training statistics only.

Driver: `experiments/experiment_h/real_world_signals.py`.

### H5 — transformation generalisation

Part A reruns the Experiment F driver unchanged with the extended model set
(unseen rotation, single transforms, combined shift, mixed-orientation
training). Part B trains rotation-augmented variants (every epoch each
training point is rotated by a fresh uniform angle; same epoch budget) and
evaluates the clean-accuracy vs transformation-robustness trade-off,
including a noise-plus-rotation condition. Per-sample rotation is exactly
label-preserving only for circles (rotationally symmetric); on two-moons it
destroys part of the class information (augmented identity accuracy drops
from ~0.89 to ~0.73 for real models); on the spiral it destroys essentially
all of it (every model falls to chance), because the class is defined by the
radius–angle relation that rotation breaks. Part B makes this visible.

Driver: `experiments/experiment_h/transformation_generalisation.py`.

### Ablations

Input-level phase ablations (`zero`, `random`, `shuffle`, magnitude-only
encoding) and the real polar ablation variants under the H1 protocol.
Driver: `experiments/experiment_h/run_ablations.py`.

### H6 — latent geometry

One trained `complex_phase` model per dataset is probed: circular
statistics of hidden-layer phase deviations under each matched-energy noise
family, and relative magnitude changes. Output:
`results/experiment_h/latent_geometry_probe_<dataset>.json`,
`figures/experiment_h/h6_latent_phase_dynamics*.png`.

## Reproduction

```bash
# H1 main run (3 datasets x 20 seeds x 8 models x 17 conditions)
python experiments/experiment_h/radial_angular_noise.py --n-seeds 20 --run-id H1-main-20seed

# H2 predictor analysis over an H1 run
python experiments/experiment_h/noise_geometry_analysis.py --h1-run-dir results/runs/H1-main-20seed

# H3 pairing, H4 GunPoint, H5 transforms, ablations
python experiments/experiment_h/feature_pairing.py --n-seeds 20 --run-id H3-pairing-20seed
python experiments/experiment_h/real_world_signals.py --n-seeds 20 --run-id H4-gunpoint-20seed
python experiments/experiment_h/transformation_generalisation.py --n-seeds 20 --run-id H5-transforms-20seed
python experiments/experiment_h/run_ablations.py --n-seeds 20 --run-id H1-ablations-20seed

# mathematical checks, statistics, figures
python experiments/experiment_h/verify_noise_math.py
python experiments/analyse_experiment_h.py --run-dir results/runs/H1-main-20seed
python experiments/make_experiment_h_figures.py

# tests
python -m pytest tests/experiment_h/ -q
```

Hyperparameters are frozen (inherited from the Experiment F protocol); no
test data is used for any selection decision.

## Results summary

See `results/experiment_h/RESEARCH_REPORT.md` for the full analysis with
per-seed evidence, statistical tests, effect sizes, ablations and honest
negative results.
