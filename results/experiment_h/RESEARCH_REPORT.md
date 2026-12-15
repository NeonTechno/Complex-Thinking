# Experiment H — Research Report: Phase Geometry, Noise Anisotropy & Learned Representations

**Branch:** `experiment/phase-noise-geometry`
**Predecessor:** Experiment F (phase geometry / coordinate invariance)
**Date:** 2025 (all runs executed locally on CPU; environment recorded per run in `results/runs/<run-id>/config.json`)

Status legend used throughout:

- **Implemented** — code exists and is unit-tested.
- **Executed** — the run actually completed; raw per-seed metrics exist.
- **Statistically supported** — executed with paired seeds, permutation tests and Holm correction at family level 0.05.
- **Not yet verified** — plausible but untested.

---

## 1. Research question

Experiment F found that a complex MLP with a phase-and-magnitude readout
(`complex_phase`) beats a parameter-matched real MLP on two-moons, keeps a
held-out rotation advantage under mixed-orientation training, loses on
circles, and is fragile to uniform rescaling. Experiment H asks whether
these conditional findings can be *predicted from measurable properties of
the data and noise* rather than discovered by brute force:

> Under which noise geometry and feature geometry do phase-aware complex
> representations outperform matched real-valued representations — and can
> that regime be predicted without training the models?

The primary hypothesis set, stated as falsifiable predictions:

- **P1 (radial noise).** Radial noise (perturbing magnitude, preserving
  phase) disfavours representations that rely on magnitude information;
  phase-only representations should degrade more slowly.
- **P2 (angular noise).** Angular noise (perturbing phase, preserving
  magnitude) disfavours phase-reliant representations.
- **P3 (predictability).** A data-only statistic of the noise geometry
  predicts the sign and magnitude of
  `Δaccuracy = complex_phase − real_matched` on held-out configurations.
- **P4 (pairing).** In more than two input dimensions the advantage does
  not depend on which real features are paired into complex numbers.
- **P5 (transfer).** With a mathematically justified complex
  representation (STFT) on a real dataset, phase-aware complex models
  retain an advantage over matched real models on magnitude-only features.

None of these were assumed true; the experiments below were designed so
that each could fail visibly. Several did.

## 2. Related work

- Dau, Bagnall, Kamgar, Yeh, Zhu, Gharghabi, Ratanamahatana, Keogh (2019).
  *The UCR Time Series Archive.* arXiv:1909.09951. https://arxiv.org/abs/1909.09951 — source and licence basis for the GunPoint dataset (free for research use; canonical 50/150 split preserved).
- Hirose, A. (2012). *Complex-Valued Neural Networks*. Springer. DOI: 10.1007/978-3-642-27501-4 — phase-valued activations and complex backpropagation background.
- Trabelsi, C. et al. (2019). *Deep Complex Networks.* ICLR 2019. https://openreview.net/forum?id=rkenOAcA- — complex weights, modReLU and cardioid activations used here.
- Reichert, D. P. & Serre, T. (2014). *Neuronal synchrony in complex-valued deep networks.* ICLR 2014. https://arxiv.org/abs/1312.6115 — phase as a representational coordinate for binding.
- Guberman, N. (2016). *On Complex Valued Convolutional Neural Networks.* arXiv:1602.09046. https://arxiv.org/abs/1602.09046 — phase/magnitude information split.
- Worral, D. (2016). *Complex-valued neural networks for phase-aware image processing.* — phase-aware vs magnitude-only comparisons in signal domains.
- Virtanen, P. et al. (2020). *SciPy 1.0.* Nature Methods 17, 261–272. DOI: 10.1038/s41592-019-0686-2 — STFT/Hilbert transforms.
- Mardia, K. V. & Jupp, P. E. (2000). *Directional Statistics*. Wiley. DOI: 10.1002/9780470316979 — circular statistics used in H6.
- Repository-internal: Experiment F report (`results/analysis/phase_geometry_analysis.md`), Experiment G report (`results/experiment_g/RESEARCH_REPORT.md`), `docs/MATHEMATICAL_FOUNDATIONS.md`, `docs/PHASE_GEOMETRY.md`.

All references were consulted for design; none of the results below were
copied from them.

## 3. Mathematical formulation

Observations are treated as complex numbers z = r·exp(iθ), r = |z|,
θ = arg z. Four perturbation families are calibrated to the same
perturbation-to-signal energy ratio ρ = E[|dz|²]/E[|z|²]:

- **Radial:** z′ = max(r + ε_r, 0)·exp(iθ), ε_r ~ N(0, σ_r²);
  E[|dz|²] = σ_r², so σ_r = √(ρ·E[r²]) before clamping.
- **Angular:** z′ = r·exp(i(θ+ε_θ)), ε_θ ~ N(0, σ_θ²);
  E[|dz|²] = 2E[r²](1 − e^{−σ_θ²/2}) exactly (using E[cos ε] = e^{−σ²/2}),
  so σ_θ² = −2·ln(1 − ρ/2). The naive small-angle approximation
  σ_θ = √ρ underestimates the angular spread by ≈18% at ρ = 1.
- **Combined:** half the energy budget to each component.
- **Cartesian:** z′ = z + ε_x + i·ε_y with σ = √(ρ·E[r²]/2).

**Proposition 1 (verified numerically, check C1).** With magnitude
clamping, radial noise preserves the phase of every point with nonzero
magnitude exactly. Without clamping, points whose radial coordinate
crosses zero have their phase flipped by π; the crossing fraction is
reported as `origin_crossing_rate` in the geometry statistics.

**Proposition 2 (verified, checks C2, C8).** Angular noise preserves
|z| exactly, and therefore the magnitude feature log1p(|z|) has exactly
zero distortion under pure angular noise, while phase features have
positive distortion.

**Proposition 3 (verified, check C7).** For Cartesian noise, the
first-order phase response is Δθ ≈ Im(conj(z)·dz)/|z|² — the *1/r
amplification law*: identical Cartesian perturbations produce larger phase
damage on points closer to the origin. The relative error of this
approximation decreases with the noise level (measured: 8.5% → 1.9% →
0.4% as σ goes 0.05 → 0.01 → 0.002).

**Energy calibration (verified, checks C3, C4).** Closed forms are exact
for angular and Cartesian noise; for radial and combined noise the
magnitude clamp discards part of the perturbation energy (up to 27% of the
target at ρ = 1 on a uniform-magnitude population), so a scalar multiplier
on the calibrated sigmas is found by bisection so that the *realised*
energy on the actual batch equals the target. This makes all four families
comparable at every level. Maximum residual calibration error over all 16
family×level combinations: < 0.01.

**Circular statistics (verified, check C6).** Resultant length
R = |E[e^{iθ}]|, circular variance V = 1 − R, circular standard deviation
√(−2·ln R); for a wrapped normal N(0, σ²), circular std = σ exactly
(measured error < 0.005 rad at σ = 0.05). All angle differences are wrapped
to the principal branch [−π, π) before any averaging.

## 4. Models and fairness controls

| Model | Input | Readout | Parameters (2-D datasets) | Training time per fit |
|---|---|---|---|---|
| `real` | (x, y) | linear | 4482 | 0.23 s |
| `real_matched` | (x, y) | linear | 2394 | 0.20 s |
| `complex` | z = x+iy | (Re, Im) | 2434 | 0.86 s |
| `complex_phase` | z = x+iy | (log\|z\|, cos θ, sin θ) | 2498 | 1.32 s |
| `complex_phase_only` | z = x+iy | (cos θ, sin θ) | 2434 | 1.04 s |
| `complex_no_phase` | z = x+iy | log\|z\| | 2370 | 0.95 s |
| `real_polar` | (log r, cos θ, sin θ) per pair | linear | 4546 | 0.26 s |
| `real_polar_matched` | (log r, cos θ, sin θ) per pair | linear | 2440 | 0.22 s |

Training: Adam, lr 1e-3, 100 epochs, full batch, width 32, depth 2 — the
frozen Experiment F protocol. All models see identical (x, y) batches;
`real_polar` derives its features from the same batches. Complex models
cost 4–6× more wall-clock per fit than matched real models at this scale
(full-batch 1800×2, CPU); this is reported rather than normalised away.

**Fairness controls.** (1) `real_matched`: parameter-matched real MLP.
(2) `real_polar` / `real_polar_matched`: explicit polar feature
engineering — the decisive control separating *representation of the
information* from *complex arithmetic*. (3) Identical splits and seeds.
(4) No model receives information the others cannot compute from the same
input. The one deliberate asymmetry: `complex_phase`'s readout exposes
polar features of the *hidden state*, which a real MLP could learn but is
not given explicitly; `real_polar` receives polar features of the *input*
instead. This gap is exactly what the comparisons measure.

## 5. Datasets

- **two_moons, circles, spiral** (repository datasets, n = 2400, 75/25
  split, train noise 0.15; test sets regenerated clean, then perturbed by
  the H1 noise model). Held-out evaluation only; no test set used for any
  selection.
- **conflict** (4 features, two two-moons views, view 2 label-flipped with
  probability 0.4) and **distractors** (two-moons + 6 independent Gaussian
  features) for H3.
- **GunPoint** (UCR): 50 train / 150 test, length 150, z-normalised with
  training statistics only. STFT: nperseg 32, hop 8 → 255 complex
  time-frequency cells.

## 6. Experimental protocol

Every experiment: ≥ 20 paired seeds, identical splits and seeds across
models, results joined by explicit seed IDs (enforced by
`build_configuration_table` and `compare`-by-dict-of-seed in the analysis;
unit-tested). Statistics: two-sided sign-flip permutation tests on the mean
paired difference (10 000 permutations), 95% CIs, Cohen's d, Holm
correction across each comparison family. The full pipeline was smoke-tested
with reduced seeds before the main runs; the smoke runs are deleted and only
the 20-seed runs are reported.

Runs (all in `results/runs/`):

| Run | Content |
|---|---|
| `phaseF-repro-8seed` | Independent reproduction of F's headline results (audit) |
| `H1-main-20seed` | 3 datasets × 20 seeds × 8 models × 17 conditions + geometry statistics |
| `H3-pairing-20seed` | 2 datasets × 20 seeds × ~20 model×pairing configurations × 3 conditions |
| `H4-gunpoint-20seed` | 10 representation×model combinations × 20 seeds |
| `H1-ablations-20seed` | 9 ablation models × 2 datasets × 20 seeds × 17 conditions |
| `H5-transforms-20seed` (+`-partA`) | F protocol × extended model set + rotation-augmentation study |

## 7. Audit of Experiment F (reproduction before new work)

With fresh seeds 100–107 and the same protocol, all five headline findings
of F reproduced qualitatively:

1. Two-moons identity advantage: `complex_phase` 0.8594 vs `real_matched`
   0.8381 (F: 0.8611 vs 0.8380).
2. Held-out rotation under mixed training: 0.6519 vs 0.5719 (F: 0.6329 vs
   0.5541).
3. `real_group_avg` fails on two-moons identity (0.6098, chance-level) and
   is exactly invariant to permutation/reflection (same accuracy as
   identity), while matching the real baseline on circles.
4. Scale sensitivity: at scale 0.5, `complex_phase` drops to 0.7217 vs
   `real_matched` 0.8283 (F: −0.097).
5. Circles negative transfer: 0.7746 vs 0.7819 (F: −0.008).

The phase-mathematics verification of F was additionally re-run (max
identity violation 2.4e-7). No F result was overwritten.

## 8. H1 — radial vs angular noise (main result)

All numbers are means over 20 paired seeds; deltas are
`complex_phase − real_matched` with Holm-adjusted paired permutation
p-values (family: 51 comparisons per comparison set; full table in
`results/experiment_h/analysis/H1-main-20seed/paired_comparisons.csv`).

**Two-moons.** Clean accuracy: 0.9250 vs 0.8700 (**Δ +0.065**, p_holm
1.5e-2, Cohen's d 4.3). The advantage survives angular noise at every
level (Δ +0.069/+0.065/+0.060/+0.056 at very_low→extreme, all p_holm
1.5e-2, d 4.2–5.4). It survives Cartesian and combined noise at very_low
and moderate, but **reverses** at high and extreme: radial high Δ −0.029
(p 1.5e-2, d −1.9), radial extreme Δ −0.025 (p 1.5e-2, d −1.9), combined
high Δ −0.020, combined extreme Δ −0.023 (both p 1.5e-2).

**Spiral.** Clean advantage Δ +0.058 (p 2.4e-2, d 1.4), robust under
angular noise (Δ +0.058/+0.061/+0.051/+0.030), smaller but positive under
Cartesian, radial and combined noise except radial moderate (Δ −0.004, ns).

**Circles.** Differences are ≤ 0.010 everywhere and the clean task is
saturated (1.0 for all models). Under angular noise *every* model — real
included — retains 1.0000 accuracy at all levels, because the circles task
depends only on radius, which angular noise preserves exactly and which a
real MLP can compute as √(x²+y²). The angular-noise invariance here is a
property of the *task geometry*, not of any representation.

**Interpretation.** P2 is **falsified**: angular noise, which destroys
phase information, does *not* hurt the phase-aware model more than the
real baseline — on the contrary, the phase-aware advantage is at its most
robust under angular noise. The mechanistic explanation comes from the
latent probe (H6): under angular noise the hidden-state magnitudes of the
complex model are nearly invariant (relative change 0.003–0.029 across all
levels), so the (log|z|, cos θ, sin θ) readout keeps a stable half of its
features while the phase half degrades gracefully. Under radial noise the
hidden magnitudes are corrupted (relative change up to 0.86), damaging the
readout's magnitude channel — which is precisely when the advantage
reverses. P1 is **confirmed in the strong-noise regime**: heavy radial
noise specifically disfavours magnitude-reliant representations, including
`complex_phase` (and most strongly `complex_no_phase`, which drops to
0.6917 at radial extreme vs 0.72–0.76 for the others).

## 9. H2 — can noise geometry predict the advantage?

Configuration table: 48 noisy configurations (3 datasets × 4 families × 4
levels), each with seed-paired Δaccuracy and 15 geometry statistics.

**The proposed phase-specific predictor fails.** The candidate statistic
`D_magnitude / D_phase` (magnitude-feature distortion relative to
phase-feature distortion) has r² = 0.015 on the training configurations
(two_moons + circles, levels very_low..high) and a *wrong-signed* rank
correlation on the held-out configurations (Spearman −0.456 on spiral +
extreme level). This is a clear negative result: the first natural formula
does not capture when phase representations help.

**Generic noise-severity statistics correlate, but barely beat the base
rate.** `distortion_magnitude` reaches holdout rank correlation −0.67 and
sign agreement 0.75; `magnitude_cv` −0.63; `snr` +0.57. However, the base
rate of configurations with a positive Δaccuracy is 31/48 = 0.65, so sign
agreement of 0.67–0.75 is only marginally above always guessing "positive".
A linear predictor on `predictor_phase_over_cartesian` achieves holdout
r² = 0.21 with rank correlation 0.53 — modest, in the predicted direction,
but far from actionable.

**Verdict: P3 is falsified at this sample size.** What we can predict is
the *decay* of the advantage with increasing noise severity (any family);
what we cannot yet predict is the sign of the advantage for a new dataset
or noise family. The most informative single number in the current data is
not a phase-specific statistic but the total magnitude distortion — and
even that is dominated by the noise level. A useful predictor would need
to separate *what* the noise destroys from *how much* of it there is, at
configurations that are informative about the sign; the present grid is
too correlated for that (severity and geometry co-vary within family).

Artifacts: `results/experiment_h/analysis/H2-predictor-H1main/`
(`configuration_table.{json,csv}`, `predictor_analysis.json`),
figure `figures/experiment_h/h2_predicted_vs_observed.png`.

## 10. H3 — feature pairing in higher dimensions

Identity accuracy, 20 seeds, both datasets:

| Strategy | conflict `complex` | conflict `complex_phase` | distractors `complex` | distractors `complex_phase` |
|---|---|---|---|---|
| adjacent | 0.830 | 0.846 | 0.830 | 0.845 |
| domain | 0.830 | 0.846 | 0.830 | 0.845 |
| correlation | 0.830 | 0.847 | 0.830 | 0.843 |
| random ×3 | 0.830 | 0.831–0.837 | 0.829–0.830 | 0.830–0.842 |
| orthogonal | 0.831 | 0.840 | 0.830 | 0.830 |
| pca | 0.456 | 0.458 | 0.472 | 0.472 |
| learned | 0.833 | — (474k params in H4) | 0.830 | — |
| `real_matched` (unpaired) | 0.833 | — | 0.832 | — |

Findings:

1. **The small phase-aware advantage survives arbitrary pairings**
   (+0.012 to +0.016 over `real_matched` across adjacent, domain,
   correlation, random and orthogonal pairings on both datasets). P4 is
   **supported**: the advantage is not an artefact of the hand-designed
   (x, y) pairing of Experiment F.
2. **PCA pairing collapses** every model to ~0.46–0.47: projecting onto
   principal components before pairing lets high-variance noise features
   dominate and destroys the informative plane. This is a pairing-strategy
   failure mode, not a complex-arithmetic property (the unpaired real
   baseline, 0.83, is unaffected).
3. **Learned pairing adds parameters without measurable gain** (identity
   0.833 vs 0.830 adjacent; on GunPoint, 474k parameters vs 11.5k, still
   below the real baselines).
4. **No model is robust to test-time feature permutation** (~0.48–0.56 for
   all models including real) — permutation robustness is not a property
   any of these architectures acquires from training.

## 11. H4 — real-world signals (UCR GunPoint)

Test accuracy, 20 seeds:

| Representation | Model | Accuracy | NLL | Parameters |
|---|---|---|---|---|
| raw series | real | 0.930 ± 0.015 | 0.284 | 5954 |
| raw series | real_matched | 0.929 ± 0.021 | 0.240 | 3098 |
| STFT magnitude | real | 0.945 ± 0.006 | 0.153 | 12034 |
| STFT magnitude | real_matched | **0.947 ± 0.010** | 0.152 | 6139 |
| STFT (Re,Im) | complex | 0.832 ± 0.008 | 0.834 | 11554 |
| STFT polar readout | complex_phase | 0.838 ± 0.017 | 0.492 | 11586 |
| STFT phase-only | complex_phase_only | 0.835 ± 0.015 | 0.534 | 11554 |
| STFT magnitude-only input | complex (zero-phase) | 0.916 ± 0.006 | 0.345 | 11554 |
| STFT polar features | real_polar | 0.746 ± 0.015 | 0.681 | 33794 |
| STFT learned pairing | complex (474k params) | 0.838 ± 0.003 | 1.557 | 474634 |

Paired statistics (Holm-corrected; `results/experiment_h/analysis/H4-gunpoint-20seed/h4_paired_comparisons.csv`):

- `stft_polar` − `stft_mag_matched`: **−0.109** (p_holm 4.0e-4, d −6.35)
- `stft_complex` − `raw_real_matched`: **−0.097** (p_holm 4.0e-4, d −4.57)
- `stft_mag_only` − `stft_mag_matched`: −0.031 (p_holm 4.0e-4, d −2.71)

**P5 is decisively falsified on this dataset.** Where the complex
representation is mathematically justified (STFT phase = local signal
phase alignment), the phase-aware complex model is significantly *worse*
than a real model on magnitude-only STFT features by 11 accuracy points
with a huge effect size. The best complex variant is the magnitude-only
one (0.916) — dropping input phase recovers most but not all of the gap.
Two caveats: (1) GunPoint is tiny (50 training series), which favours
strong inductive biases of any kind; (2) the STFT features were not tuned
per representation — both real and complex models receive the same STFT
parameters. The magnitude-STFT advantage over raw series (0.945 vs 0.930)
reproduces the standard signal-processing wisdom that magnitude features
beat raw samples for this kind of data; the *phase* content of the STFT
adds nothing measurable for the complex models here.

## 12. H5 — transformation generalisation

Part A (F protocol, extended 9-model set, 3 datasets × 20 seeds, 22,680
evaluation rows) and Part B (per-sample rotation augmentation, 5 models ×
3 datasets × 20 seeds). Raw per-seed rows in
`results/runs/H5-transforms-20seed-partA/metrics.csv` and
`results/runs/H5-transforms-20seed/metrics_augmentation.csv`; paired
statistics (378 comparisons, Holm-corrected) in
`results/experiment_h/analysis/H5-transforms-20seed-partA/`; figures
`figures/experiment_h/h5_rotation_generalisation.png`,
`h5_augmentation_tradeoff.png`.

**No model is rotation-invariant without appropriate training.** Trained on
clean two-moons, every model — complex or real — collapses at large held-out
rotations (accuracy at 180°: real 0.174, real_polar 0.184, complex_phase
0.203; chance 0.5 is not even reached). This confirms F: phase
representations are rotation-*equivariant* in a geometric sense, not
invariant, and equivariance does not transfer to a linear readout trained on
one orientation.

**The mixed-rotation advantage is real but the polar-feature model closes
it.** Under mixed-orientation training on two-moons, `complex_phase` retains
identity accuracy 0.812 vs `real_matched` 0.658 (paired Δ +0.154, CI ±0.020,
p_holm 0.038, Cohen's d +3.35) and beats it at most trained rotations
(rot_60: Δ +0.120, p_holm 0.038, d +1.98). But `real_polar` reaches 0.806
identity under the same mixed-rotation training, and none of the
`complex_phase` − `real_polar` differences under mixed rotation are
significant after Holm correction (identity Δ +0.006, p_holm 1.0;
rot_180 Δ −0.053, p_holm 1.0). The advantage under transformation stress is
therefore attributable to the polar/phase *input representation*, not to
complex-valued computation.

**Clean-trained held-out rotations (unseen_rotation setting).** On
two-moons, `complex_phase` is significantly better than `real_matched` at
every held-out angle after Holm correction (identity Δ +0.023, rot_90
Δ +0.031, rot_150 Δ +0.031, rot_270 Δ +0.022; all p_holm 0.038, d +1.3 to
+2.2) — a small but consistent margin of the same magnitude as the clean
advantage, not an amplification. On spiral and circles no comparison is
significant (spiral Δ −0.018..+0.013; circles saturated at 1.0 for every
model under every rotation, because concentric circles are rotationally
symmetric by construction).

**Reflection and permutation remain failures for all coordinate models.**
reflect_x on two-moons drops every model to 0.37–0.43 (`real_polar` 0.423 is
the best, `complex_phase` 0.401); permute_xy drops them to 0.25–0.31. Only
`real_group_avg` is exactly invariant (0.600 everywhere on two-moons) but it
is useless at 0.600 ≈ the majority-class baseline, confirming F's finding
that hard-coding the invariance destroys the discriminative signal.

**Part B — augmentation is a task redefinition, not an invariance
mechanism.** Per-sample random rotation augmentation on two-moons costs
every model clean accuracy (identity: `real` 0.892 → 0.725,
`real_matched` 0.884 → 0.735, `complex_phase` 0.949 → 0.833, `real_polar`
0.866 → 0.827) and buys roughly flat rotation robustness (~0.72–0.73 for the
real models, ~0.82–0.84 for `complex_phase` and `real_polar`). Notably,
augmented `complex_phase` keeps a +10.8 pp identity margin over augmented
`real` (0.833 vs 0.725) — the phase readout degrades less when the training
distribution is widened. On spiral, augmentation is **invalid**: rotating
each spiral point independently destroys the radius–angle relation that
defines the class, and every model falls to ≈0.49–0.51 (chance) at identity.
This is a data-augmentation design failure, not a model failure, and it
illustrates the directive's warning that transforms must be label-preserving
to be used as augmentation. On circles everything is saturated at 1.0 and
augmentation changes nothing. Augmentation grants robustness to any model
that receives it; it does not make complex models invariant.

All Part-B differences are reported per-seed in `metrics_augmentation.csv`;
they are consistent with augmentation acting as a task redefinition rather
than an architectural invariance.

## 13. Ablations — where the advantage comes from

20 seeds, two_moons + spiral, H1 protocol
(`results/experiment_h/analysis/H1-ablations-20seed/`):

| Model (two_moons) | clean | angular mod. | radial high | radial extreme | cartesian mod. |
|---|---|---|---|---|---|
| `complex_phase` | 0.949 | 0.904 | 0.788 | 0.755 | 0.902 |
| `complex` | 0.889 | 0.838 | 0.815 | 0.776 | 0.858 |
| `complex_input_zero_phase` | 0.756 | 0.756 | 0.529 | 0.511 | 0.645 |
| `complex_input_random_phase` | 0.612 | 0.606 | 0.505 | 0.504 | 0.579 |
| `complex_input_shuffle_phase` | 0.727 | 0.723 | 0.529 | 0.507 | 0.636 |
| `complex_input_magnitude` | 0.755 | 0.755 | 0.529 | 0.511 | 0.645 |
| `real_polar_phase_only` | 0.868 | 0.835 | **0.871** | **0.854** | 0.855 |
| `real_polar_magnitude_only` | 0.857 | 0.857 | 0.537 | 0.512 | 0.778 |
| `real_matched` | 0.884 | 0.839 | 0.817 | 0.779 | 0.860 |

Key conclusions:

1. **Input phase is essential for complex models** — zeroing, randomising
   or shuffling the input phase costs 13–34 accuracy points at clean.
   The complex model's benefit lives in the phase structure of its input,
   which is just the (x, y) coordinate direction that the real model also
   receives.
2. **Under radial noise the best representation is phase-only features in
   a real model** (`real_polar_phase_only`: 0.871/0.854 at radial
   high/extreme, +5 to +8 points over everything else) — direction-only
   features are immune to radial perturbations by construction. This
   confirms P1's mechanism and shows a real model can exploit it better
   than the complex architecture does.
3. **The complex readout advantage (clean/low-noise/angular regimes) is
   not reproduced by input-level polar features** — `real_polar` variants
   trail `complex_phase` by 8–11 points on two-moons in those regimes.
   Whatever the complex hidden-layer computation contributes, it is not
   merely "polar coordinates of the input".

## 14. H6 — latent geometry

Probe (`results/experiment_h/latent_geometry_probe_{two_moons,spiral}.json`,
figures `h6_latent_phase_dynamics*.png`): for a trained `complex_phase`
model, hidden-layer phase deviations (circular std of Δφ vs clean) and
relative magnitude changes under matched-energy noise:

| Condition (two_moons, layer 1) | phase dev. | magnitude change |
|---|---|---|
| angular, very_low → extreme | 0.10 → 1.19 rad | 0.003 → 0.029 |
| radial, very_low → extreme | 0.06 → 0.72 rad | 0.088 → 0.860 |
| cartesian, very_low → extreme | 0.15 → 0.96 rad | 0.061 → 0.600 |

The complex network propagates input-magnitude invariance through its
hidden states under angular noise (magnitudes move < 3% while phases move
up to 68° of circular std). This is the mechanism behind the
angular-noise robustness of the phase-and-magnitude readout, and its
converse explains the radial reversal: the readout's log-magnitude channel
is only as trustworthy as the noise allows. Phase deviations are not
Gaussian at high levels (circular std 1.19 rad at extreme angular noise is
close to the uniform-bound value), so circular statistics — not linear
ones — are required for any claim about latent phase spread.

## 15. Computational costs

Measured on CPU (environment in each run's `config.json`); full-batch
training, 1800×2 inputs, 100 epochs:

- Matched real MLP: ≈ 0.20 s/fit; complex MLP: 0.86–1.32 s/fit
  (**4–6× slower**) at 2.4k parameters. The complex advantage regime costs
  real compute.
- GunPoint: complex STFT models 0.59–0.64 s/fit vs real 0.19–0.23 s/fit;
  learned-pairing complex 1.96 s/fit at 474k parameters, without benefit.
- Total Experiment H compute: ≈ 5 400 training fits ≈ 2 CPU-core-hours
  (≈ 4 260 in H1/H2/H3/H4/ablations plus 1 140 in H5; all local CPU; no paid
  infrastructure used).

## 16. Answers to the directive questions

1. **Does phase-aware learning outperform matched real models under radial
   noise?** At low radial intensity yes (two-moons Δ +0.060, spiral
   Δ +0.040, both significant); at high/extreme radial intensity the
   advantage reverses significantly on two-moons (Δ ≈ −0.025 to −0.029).
2. **What happens under angular noise?** The advantage is at its most
   robust (two-moons Δ +0.056..+0.069 at every level, d ≈ 4–5). The
   intuitive prediction ("corrupt phase, hurt phase models") is wrong
   because the readout's magnitude half stays exactly stable.
3. **Can we predict when phase-aware learning will help?** Not yet. The
   proposed phase-specific statistic failed (wrong-signed holdout
   correlation); generic severity statistics barely beat the 0.65 base
   rate. This is the experiment's main negative result.
4. **Does the result survive higher-dimensional feature pairing?** Yes —
   the small advantage is stable across adjacent, domain, correlation,
   random and orthogonal pairings (+0.012..+0.016); PCA pairing destroys
   all complex models.
5. **Does it transfer to real-world signals?** No. On GunPoint the
   phase-aware complex model is significantly worse (−0.109 vs matched
   real magnitude features, d −6.35).
6. **Does explicit polar feature engineering reproduce the same gains?**
   No on two-moons (8–11 points below `complex_phase` in the
   advantage regimes); it is the *best* representation only under strong
   radial noise (phase-only variant). The two-moons advantage of
   `complex_phase` is not explained by input-level polar features —
   with one boundary: under mixed-rotation training (H5) the gap closes
   entirely (`real_polar` identity 0.806 vs `complex_phase` 0.812, no
   significant difference), so the clean/angular-noise advantage regime is
   the one the polar model does not reach.
7. **Is complex arithmetic itself contributing anything measurable?** On
   two-moons/spiral in the clean-to-moderate and angular regimes, yes: the
   advantage survives parameter matching, pairing randomisation, and is
   not reproduced by giving a real model the same input features. Whether
   this is complex arithmetic per se or the implicit adaptive
   feature interaction the complex layer provides cannot be separated by
   these experiments alone (the real model could in principle learn the
   same interactions; it demonstrably does not under this budget).
8. **Which transformations cause failure?** Reflections and feature
   permutation (all models); scale 0.5 (phase models, as in F); strong
   radial noise (phase readouts); PCA-based pairing (all complex models).
9. **Can normalisation fix the scale sensitivity?** Not tested here —
   remains future work (F noted it; H did not implement a normalisation
   arm). Marked **Not yet verified**.
10. **What mathematical conditions explain the observations?** The verified
    propositions: radial noise preserves phase exactly (P1) but corrupts
    magnitudes, which the polar readout depends on; angular noise
    preserves magnitudes exactly (P2/C8), which stabilises the readout;
    Cartesian phase damage follows the 1/r amplification law (C7), so
    datasets with points near the origin are more phase-fragile under
    Cartesian noise.

## 17. Failure analysis

- The H2 predictor failure is attributed to (a) co-variation of noise
  severity and geometry within families, (b) dataset-level factors
  (two-moons vs spiral vs circles) that dominate the delta and are not
  captured by noise statistics, and (c) small configuration count (48).
- GunPoint: with 50 training series the complex models appear
  optimisation-limited rather than information-limited (NLL ≫ real models'
  NLL at similar accuracy early in training); a per-representation
  learning-rate search (as in Experiment G) could shrink but is unlikely
  to reverse an 11-point gap with d = −6.35. Left as reported, not tuned
  on test.
- The audit initially surfaced two real implementation bugs (resultant
  length computed as mean of magnitudes; radial noise flipping phases
  through the origin); both were fixed before the main runs, and the
  failing mathematical checks that exposed them are part of
  `verify_noise_math.py`.

## 18. Limitations

- All synthetic datasets are 2–8 dimensional with ≤ 2400 samples; "higher
  dimensions" here means 4–8 features, not hundreds.
- One real dataset (GunPoint); UEA-multivariate and audio datasets are
  untested (**Not yet verified**).
- Complex models are trained with the real-tuned optimisation budget;
  complex-specific optimisation could change H4 (though not plausibly the
  sign).
- The predictor analysis is correlational; no causal claim is made.
- Normalisation interventions for scale sensitivity were not implemented.
- Statistical power: 20 seeds per configuration; effect sizes on the
  borderline configurations (|Δ| ≈ 0.01) are not resolvable.

## 19. Future work

1. Factorial predictor design: hold noise severity fixed while varying
   geometry (and vice versa) to break the severity–geometry correlation.
2. Normalisation arms for scale robustness (r/|z|-whitening of inputs).
3. UEA multivariate archive with channel-pairing studies at scale.
4. Complex-valued attention for evidence selection on long series.
5. Optimisation studies: complex-specific learning-rate/optimiser tuning
   on small-signal datasets.

## 20. Reproduction

See `docs/EXPERIMENT_H.md` for exact commands. Every table entry above is
recomputable from `results/runs/<run-id>/metrics.csv` with
`results/experiment_h/analysis/<run-id>/` holding the statistical joins.
Test suite: `python -m pytest tests/experiment_h/ -q` (42 tests).
Mathematical checks: `python experiments/experiment_h/verify_noise_math.py`
(10/10 pass).

H5 reproduction (two stages, ~1 h on 5 CPU workers):

```bash
python experiments/experiment_h/transformation_generalisation.py \
    --n-seeds 20 --workers 5 --run-id H5-transforms-20seed
python experiments/analyse_experiment_h.py --run-dir \
    results/runs/H5-transforms-20seed-partA --run-id H5-transforms-20seed-partA \
    --key-fields dataset,setting,transform
```

Figures: `python experiments/make_experiment_h_figures.py` (pass
`--h5-run-dir results/runs/H5-transforms-20seed-partA` for the H5a rotation
figure, the default path for H5b).
