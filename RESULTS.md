# Results — concise findings

All experiments ran locally on CPU in this repository's sandbox (Python 3.12, PyTorch 2.15, scikit-learn 1.9).
Raw per-seed metrics live in `results/runs/<run-id>/metrics.csv`; the consolidated statistical analysis is
`results/analysis/consolidated_summary.md`. Every number below is a mean over seeds; ± is one standard deviation.

## Headline conclusions

1. **The vanilla complex MLP has no advantage.** On two-moons (20 seeds) it is *significantly worse* than the
   real baseline (accuracy Δ=−0.58pp, permutation p=3e-4; NLL Δ=+0.005, p=0.018) despite using 2434 vs 4482 parameters.
2. **A phase-aware readout (cos θ, sin θ of the hidden state) is the only representation that reliably helps.**
   It beats the real baseline by +2.2pp accuracy (p=1e-4) and improves NLL, ECE, Brier and AURC simultaneously,
   with 2498 parameters (~56% of the real baseline).
3. **The advantage is dataset-dependent, not universal.** On circles (−1.0pp, p=0.002) and spiral (−4.5pp, p=0.003)
   the phase readout is *worse* than the parameter-matched real baseline.
4. **Phase ablation at the input is catastrophic** (accuracy 0.56–0.59 vs 0.84): the input phase
   atan2(x₁, x₀) carries the coordinate signs. Input representation (polar vs cartesian) is provably a no-op.
5. **Raw-angle readouts are harmful** (0.780±0.062): the ±π discontinuity destabilises training.
   (cos θ, sin θ) is the correct phase representation.
6. **No uncertainty/OOD benefit.** All models are overconfident out-of-distribution (OOD AUROC of confidence
   0.25–0.40, below chance). Hidden magnitude predicts errors (AUROC≈0.37) but is weaker than confidence itself.

## Pilot baseline (two-moons, 20 seeds, 100 epochs, Adam lr=1e-3)

| model | params | accuracy | NLL | ECE | Brier | AURC |
|---|---|---|---|---|---|---|
| real | 4482 | 0.8395 ± 0.0134 | 0.3932 | 0.0578 | — | 0.0591 |
| real_matched | 2394 | 0.8380 ± 0.0127 | 0.3827 | 0.0455 | — | 0.0599 |
| complex | 2434 | 0.8337 ± 0.0132 | 0.3978 | 0.0551 | — | 0.0604 |

## Experiment A — phase information (two-moons, 20 seeds)

| model | params | accuracy | NLL | ECE |
|---|---|---|---|---|
| complex_phase_only (cos θ, sin θ) | 2434 | **0.8672 ± 0.0129** | **0.3375** | 0.0313 |
| complex_phase (log|z|, cos θ, sin θ) | 2498 | 0.8613 ± 0.0142 | 0.3514 | **0.0299** |
| complex_no_phase (log\|z\| only) | 2370 | 0.8542 ± 0.0192 | 0.3911 | 0.0914 |
| real | 4482 | 0.8395 ± 0.0134 | 0.3932 | 0.0578 |
| real_matched | 2394 | 0.8380 ± 0.0127 | 0.3827 | 0.0455 |
| complex (Re, Im readout) | 2434 | 0.8337 ± 0.0132 | 0.3978 | 0.0551 |
| complex_phase_polar (log\|z\|, raw θ) | 2434 | 0.7797 ± 0.0616 | 0.4917 | 0.0755 |
| complex_input_magnitude (r only) | 2434 | 0.5936 ± 0.0349 | 0.6377 | 0.0585 |
| complex_input_zero_phase (r + 0i) | 2434 | 0.5942 ± 0.0350 | 0.6376 | 0.0583 |
| complex_input_random_phase | 2434 | 0.5581 ± 0.0266 | 0.6898 | 0.0413 |

Key paired tests (sign-flip permutation, 10k permutations):
- complex_phase − real: accuracy Δ=+0.0218 (95% CI ±0.0042), p=1e-4; NLL Δ=−0.0418, p=1e-4
- complex_phase_only − complex_no_phase: accuracy Δ=+0.0130 (CI ±0.0082), p=0.0016
- complex_phase − complex_no_phase: accuracy Δ=+0.0071 (CI ±0.0082), p=0.096 (NLL still p=1e-4)

## Experiment B — conflicting evidence (10 seeds per point)

Accuracy of complex_phase vs real_matched by view-2 flip probability:

| conflict p | real_matched | complex | complex_phase |
|---|---|---|---|
| 0.0 | 0.9138 | 0.9140 | **0.9205** |
| 0.2 | 0.8578 | 0.8548 | **0.8697** |
| 0.4 | 0.8313 | 0.8278 | **0.8477** |
| 0.6 | 0.8333 | 0.8298 | **0.8535** |
| 0.8 | 0.8577 | 0.8522 | **0.8745** |

complex_phase wins at every conflict level (+1.3 to +2.2pp). View-consistency (agreement between the
full-input prediction and each single-view prediction) is nearly identical across model families;
complex_phase agrees slightly *less* with the misleading view at p∈{0.4, 0.6} (0.550 vs 0.570 at p=0.4).

## Experiment C — noise and robustness (10 seeds)

Accuracy advantage of complex_phase over real vs test noise:
+6.8pp (σ=0.1), +5.5pp (0.2), +4.7pp (0.3), +0.3pp (0.4), +0.3pp (0.5), +0.7pp (0.6).
The advantage **shrinks as noise grows**: both model families converge to the same noise floor.

Failure mode found: scaling inputs by 0.5 drops complex_phase to 0.728±0.026 (real: 0.824±0.008) because its
readout includes log-magnitude features, which shift under rescaling. The phase (cos θ, sin θ) part is
scale-invariant; the magnitude part is not. Under distribution shift (x-shift 1.5σ) complex_phase has the best
NLL (0.826 vs 0.828–1.051) but no accuracy advantage.

## Experiment D — uncertainty and OOD (10 seeds)

| model | NLL | ECE | Brier | AURC | sel-acc@80% | OOD AUROC |
|---|---|---|---|---|---|---|
| complex_phase | **0.3447** | **0.0289** | **0.2076** | 0.0554 | **0.9158** | 0.400 |
| real_matched | 0.3702 | 0.0428 | 0.2298 | 0.0553 | 0.8988 | 0.281 |
| real | 0.3813 | 0.0565 | 0.2320 | 0.0553 | 0.9006 | 0.269 |
| complex | 0.3896 | 0.0542 | 0.2396 | 0.0578 | 0.8931 | 0.247 |

- complex_phase is the best-calibrated model on the noisy test distribution.
- OOD AUROC < 0.5 for **all** models (train two-moons → test spiral): every network is *more* confident on
  out-of-distribution inputs. Phase awareness does not fix overconfidence.
- Hidden magnitude |z| as an error predictor: AUROC 0.365 (complex), 0.369 (complex_phase) — i.e. low hidden
  magnitude flags errors, but softmax confidence is stronger (AUROC 0.21). Magnitude is an error signal,
  but not a better one than confidence.

## Experiment E — generalisation (10 seeds)

| dataset | real_matched | complex | complex_phase | paired Δ (complex_phase − real_matched) |
|---|---|---|---|---|
| two_moons | 0.8407 | 0.8350 | **0.8648** | +0.0242 (p=0.002) |
| circles | **0.8095** | 0.7854 | 0.8165 | −0.0102 (p=0.002) |
| spiral | **0.7679** | 0.7319 | 0.7577 | −0.0445 (p=0.003) |

The phase-readout advantage does not transfer to circles or spiral.

## Mathematical investigation (10 seeds, 100 epochs)

| model | init grad norm | final grad norm | max \|grad\| | final loss | accuracy |
|---|---|---|---|---|---|
| complex | 1.916 | 0.033 | 0.383 | 0.2564 | 0.8350 |
| complex_polar_weights (W = m·e^{iθ}) | 1.138 | 0.049 | 0.209 | 0.2597 | 0.8370 |
| complex_split_relu | 0.651 | 0.055 | 0.134 | 0.2389 | **0.8465** |
| complex_cardioid | **0.035** | 0.008 | 0.025 | 0.6805 | 0.8030 |

- No non-finite gradients in 40 runs; training is numerically stable at this scale.
- The cardioid activation suffers vanishing gradients (25–55× smaller initial gradient) and trains poorly.
- Polar weight parameterisation is functionally equivalent to cartesian here (Δaccuracy 0.002).

## Bug fixed during the audit

The original `ComplexLinear` applied the real bias to the imaginary branch and mixed both biases into both
components: at zero input it produced (b_r − b_i) + i(b_r + b_i) instead of b_r + i·b_i. The induced function
class is unchanged (the bias map is invertible), but initialisation geometry and gradients differed from a true
complex affine layer. Fixed in commit `66a8647`; pre-fix results are preserved in `results/audit-baseline-initial/`.

## Experiment F — phase geometry and coordinate invariance (20–40 seeds)

Does the phase-aware advantage survive coordinate transformations, or is it a
coordinate-encoding artifact? Transformations act on coordinates only
(labels unchanged), so the Bayes accuracy is invariant and any drop measures
representation brittleness. Full detail: `results/analysis/phase_geometry_analysis.md`,
theory: `docs/PHASE_GEOMETRY.md`; runs `phaseF-pilot-20seed` + `phaseF-expand-40seed`
(two-moons and circles 40 seeds; spiral, quadrants 20 seeds).

### 1. The phase advantage is not a coordinate artifact (where it exists)

Two-moons, complex_phase − real_matched (paired, Holm-corrected):

| setting | mean diff | p (Holm) | Cohen's d |
|---|---|---|---|
| identity | +2.3pp | 0.011 | +2.08 |
| 90° rotation | +3.3pp | 0.011 | +1.69 |
| 180° rotation | +2.8pp | 0.011 | +2.22 |
| x-axis reflection | +1.8pp | 0.011 | +0.89 |
| mixed-orientation training, held-out angles | +4.8pp | 0.011 | +0.97 |

Still dataset-dependent: circles −1.1pp at identity (Holm p=0.010), quadrants
zero (all p ≥ 0.059), spiral not significant (+2.0pp, Holm p=0.264).

### 2. No learned model is rotation-robust without training-time augmentation

All learned models collapse under unseen rotations (two-moons: 0.83–0.87 at 0° →
0.27–0.31 at 90° → 0.17–0.21 at 180°, i.e. systematic anti-prediction).
Quadrants separates label-preserving (180°: 0.97) from label-flipping
(90°: 0.03) rotations exactly as XOR geometry predicts.

Controls confirm the mechanism:
- Input magnitude-only (`complex_input_zero_phase`) is exactly flat (0.5932 at
  every angle) — invariant by construction, −27pp at identity.
- Group-averaged real MLP (`real_group_avg`) is exactly rotation-flat but pays
  where the task is not rotation-invariant: two-moons identity 0.6037 (−23pp),
  spiral 0.4858, quadrants hard chance floor 0.496 (45°-averaging is
  incompatible with XOR labels). Only on circles (genuinely
  rotation-symmetric task) does it match the best learned model (0.7811).
  **Invariance is only free when the task has the symmetry.**

### 3. Predicted phase scale-invariance is refuted at network level

The input phase is exactly scale-invariant, but W(s·z)+b ≠ s(Wz+b): layer
biases destroy the invariance after the first layer. Measured on two-moons at
scale 0.5: complex_phase −9.7pp and complex_phase_only −12.3pp vs real_matched
−0.4pp (both Holm p=0.011). On circles the ordering reverses (complex_phase
+3.2pp, Holm p=0.010) — the scale effect is dataset-dependent in sign.

### 4. Mixed-orientation training (held-out angles, two-moons, 40 seeds)

real_group_avg 0.6036 > zero-phase 0.5935 > **complex_phase 0.5877** > real
0.5582 > no_phase 0.5463 > real_matched 0.5396 > phase_only 0.4920 > complex
0.4732. complex_phase beats the matched baseline by +4.8pp (Holm p=0.011) but
the *pure* phase readout is 4.8pp **worse** — the log|z| + (cos θ, sin θ)
combination, not phase alone, transfers across orientations. On circles the
real baseline stays ahead.

### Bottom line

The phase-aware advantage is a genuine representational property (it survives
rotation/reflection of the coordinate system and grows under
orientation-generalising training), **not** an artifact of coordinate
encoding. But phase provides no automatic geometric invariance: every trained
complex model is exactly as rotation-brittle as its real counterpart, and the
benefit remains conditional on the task geometry (two-moons only) and on
keeping magnitude features alongside the phase readout. Complex phase
representations are a parameter-efficient readout parametrisation (~56% of the
matched baseline's parameters), not a geometrically privileged encoding.
