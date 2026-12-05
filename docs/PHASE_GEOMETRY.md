# Phase Geometry, Coordinate Invariance and Complex-Valued Intelligence

**Experiment F** — does the phase-aware complex representation provide a robust
geometric inductive bias, or is its apparent advantage an artifact of the
coordinate system the data happens to be encoded in?

Companion documents: `docs/MATHEMATICAL_FOUNDATIONS.md` (complex-valued
networks in general), `results/analysis/phase_geometry_analysis.md`
(statistical detail), `results/analysis/phase_math_verification.json`
(numerical verification of every equation below).

---

## 1. Setup

Inputs are pairs (x, y) interpreted as complex numbers z = x + i·y. All
transformations in this experiment act on the coordinate representation only;
the point–label pairing is untouched. Therefore the Bayes-optimal accuracy is
unchanged under every transformation (the transformed problem is isometric to
the original one), and any accuracy drop of a *trained* model measures the
brittleness of its learned representation, never a change in the task.

`ComplexMLP` encodes inputs as z = x₀ + i·x₁, processes them with complex
affine layers and phase-preserving activations, and reads out the final hidden
state via `complex_to_features`. The readout encoding is where the phase
hypothesis lives:

| readout | features | phase content |
|---|---|---|
| `cartesian` (vanilla) | (Re z, Im z) | implicit, mixed with magnitude |
| `polar_cossin` = `complex_phase` | (log\|z\|, cos θ, sin θ) | explicit, unit circle |
| `phase` = `complex_phase_only` | (cos θ, sin θ) | phase only |
| `magnitude` = `complex_no_phase` | log\|z\| | none |

## 2. How z = x + iy transforms

For each transformation T we state the exact action on z, on the magnitude
r = |z| and on the phase θ = arg z. All claims are verified numerically to
float32 precision in `experiments/verify_phase_math.py`.

### 2.1 Rotation

```
T(z) = e^{iα} z,        α = angle in radians
|T z| = |z|             (exact)
arg(T z) = θ + α        (exact, mod 2π)
```

Rotation **translates the phase** by a constant. It is the one transformation
that interacts with a phase representation in a linear, structure-preserving
way.

### 2.2 Uniform scaling

```
T(z) = s z,  s > 0
|T z| = s |z|
arg(T z) = θ            (exact)
```

Uniform scaling **preserves the phase exactly** and rescales the magnitude.
Consequently a *pure* phase readout (cos θ, sin θ) is provably scale-invariant
at the input, while any magnitude feature (log\|z\|, or Re/Im) shifts by
log s under rescaling — this is the mechanism behind the scale fragility
already observed in Experiment C of the previous research programme.

### 2.3 Reflection

```
x-axis:  T(z) = conj(z)          arg → −θ
y-axis:  T(z) = −conj(z)         arg → π − θ
```

Reflections **reverse orientation**: the phase map θ → −θ is an anti-rotation,
not a translation. A phase readout can only absorb it by learning the
mirrored decision function; no constant offset helps.

### 2.4 Feature permutation (swap x and y)

```
T(z) = y + i x = i·conj(z)       arg → π/2 − θ
```

Also orientation-reversing, composed with a 90° phase translation.

### 2.5 Anisotropic scaling

```
T(z) = (sx·x) + i(sy·y)
arg(T z) = atan2(sy·sin θ, sx·cos θ)
```

The phase is **warped nonlinearly**: no per-point phase offset can undo it.
Phase structure degrades gracefully for small \|sy/sx − 1\| and is destroyed for
large anisotropy.

### 2.6 Translation

```
T(z) = z + t,   t = tx + i·ty
arg(z + t) has no simple relation to arg z
```

arg(z + t) is a nonlinear function of both θ and r. Verified numerically: the
phase shift arg(z+t) − arg(z) has standard deviation 0.13 rad for a small
translation and 0.80 rad for \|t\| ~ \|z\| — a translation is *not* a constant
phase shift, so no phase representation can be translation-invariant by
construction.

### 2.7 Summary table

| transform | r = \|z\| | θ = arg z | phase readout (cos θ, sin θ) |
|---|---|---|---|
| rotation by α | invariant | θ + α | rotates rigidly (equivariant) |
| uniform scale ×s | ×s | invariant | **invariant** |
| reflection | invariant | −θ | mirrored (must re-learn) |
| permutation | invariant | π/2 − θ | mirrored + rotated |
| anisotropic scale | warped | warped nonlinearly | distorted |
| translation | warped | nonlinear | unstructured |

## 3. Equivariance of the complex network itself

With zero biases, a complex affine layer is exactly phase-equivariant:

```
W(e^{iα} z) = e^{iα} (W z)        (linearity, W independent of z)
```

so the phase of the layer output shifts by exactly α. ModReLU preserves the
phase of every active unit, and Cardioid preserves it as well; hence a
bias-free deep complex network propagates an input rotation as a rigid phase
translation through all layers (verified numerically:
`zero_bias_layer_equivariance_*` in `phase_math_verification.json`, error
< 5e-7).

Real networks are **not** equivariant in this sense: Re/Im features mix
magnitude and phase, and ReLU/GELU treat the two coordinates asymmetrically.

Biases break exact equivariance: W(e^{iα}z) + b ≠ e^{iα}(Wz + b) in general.
So a trained complex network is phase-equivariant *up to a learned per-unit
phase offset*. This is the precise sense in which the architecture encodes
geometric structure — and the precise sense in which it can fail: the readout
classifier must either be trained on all orientations, or the offsets must
cancel.

This yields falsifiable predictions:

> **P1.** The phase readout (cos θ, sin θ) should be *naturally* robust to
> rotations (rigid feature rotation) and to uniform scaling (exact feature
> invariance of the phase part), but *not* to reflections, permutations,
> anisotropic scaling or translations.

> **P2.** The magnitude part of the `complex_phase` readout (log\|z\|) is *not*
> scale-invariant, so `complex_phase` should degrade under scaling while
> `complex_phase_only` should not.

> **P3.** The vanilla complex readout (Re, Im) and the real baseline should
> behave similarly under every transform, since both encode coordinates
> directly.

> **P4.** An architecture made invariant by construction (group-averaged real
> MLP) should be perfectly robust to rotation but should pay for the
> invariance wherever the label structure is not rotation-invariant (e.g.
> quadrant XOR under 90° rotations) and should lose angular information it
> might otherwise exploit.

## 4. Models compared

| label | preset | kind | role |
|---|---|---|---|
| A | `real` | RealMLP (128, 128) | standard baseline |
| B | `real_matched` | RealMLP parameter-matched to `complex` | capacity control |
| C | `complex` | ComplexMLP, cartesian readout | vanilla complex |
| D1 | `complex_phase` | readout (log\|z\|, cos θ, sin θ) | phase-aware (Mission-1 winner) |
| D2 | `complex_phase_only` | readout (cos θ, sin θ) | pure phase readout |
| E | `complex_no_phase` | readout log\|z\| | magnitude-only |
| F | `complex_input_zero_phase` | input phase zeroed | phase ablation control |
| G | `real_group_avg` | RealMLP averaged over 8 rotations | invariance-by-construction control |

Parameter counts (two-feature input, width 32, depth 2): A = G = 4482,
B = 2394, C = D2 = E = F = 2434, D1 = 2498. G reuses A's network (group
averaging adds no parameters, only K× compute). All models are trained with
the frozen protocol: Adam, lr 1e-3, 100 epochs, full batch, n = 2400.

## 5. Generalisation settings

1. **same_distribution** — train and evaluate on the original coordinates.
2. **unseen_rotation** — train at 0°, evaluate at 0°, 30°, …, 330°.
3. **mixed_rotation** — *training-time* transformation: each training point is
   rotated by a uniformly drawn angle from {0°, 30°, 90°, 150°, 210°, 270°,
   330°} (training set size unchanged); evaluation uses the **held-out**
   angles {60°, 120°, 180°, 240°, 300°}, which never occur in training.
4. **unseen_scale** — train at scale 1.0, evaluate at 0.5, 0.75, 1.25, 1.5, 2.0.
5. **single_transforms** — reflection x/y, feature permutation, anisotropic
   scaling (sx = 1.5 or sy = 1.5), translation (0.5, 0.5).
6. **combined_shift** — rotation + scaling + translation composed
   (T(z) = s·R(α)z + t with an optional anisotropy factor).

Data splits are fixed per seed and shared across all models (paired design).
No test data is used for any hyperparameter or model decision; the protocol
hyperparameters were frozen in the previous research programme.

## 6. Datasets

- **two_moons** — the original benchmark of the phase advantage.
- **circles** — concentric rings; rotation-symmetric label structure, so a
  phase-invariant model *should* excel here in principle.
- **spiral** — two-arm spiral; angular structure is informative and
  rotation-covariant.
- **quadrants** (new) — Gaussian blobs at (±1, ±1) with XOR labels
  (label = sign(x) ⊕ sign(y)). Labels are exactly preserved under 180°
  rotation but **flipped** by 90° rotations and by reflections; a model that
  conflates coordinate transforms with label changes is maximally exposed.

## 7. Statistical methodology

- 20-seed pilot per dataset; configurations with borderline or surprising
  results are expanded to 40 seeds.
- Models are compared pairwise on identical seeds and splits (paired
  sign-flip permutation test, 10 000 permutations, from
  `analysis.paired_comparison`).
- 95% CIs are ±1.96·σ/√n on the paired differences; effect size is paired
  Cohen's d = mean(difference)/sd(difference).
- The primary family — {complex_phase, complex_phase_only, real_group_avg,
  complex} vs `real_matched` on accuracy, for transforms {identity, rot 90°,
  rot 180°, scale 0.5, scale 2, reflect_x} × datasets — is corrected with
  Holm–Bonferroni (`analysis.holm_correction`).
- Robustness is summarised as the accuracy drop from identity under each
  transformation family, and as the mean accuracy over the rotation grid.

## 8. Results

Full statistical detail: `results/analysis/phase_geometry_analysis.md`
(runs `phaseF-pilot-20seed` + `phaseF-expand-40seed`; two-moons and circles
have 40 seeds, spiral and quadrants 20 seeds). Headline numbers:

### 8.1 The Mission-1 phase advantage replicates and is orientation-stable

Two-moons, accuracy vs the parameter-matched real baseline (40 seeds, paired,
Holm-corrected over the primary family):

| comparison | mean diff | 95% CI | p (Holm) | Cohen's d |
|---|---|---|---|---|
| complex_phase at identity | +2.3pp | ±0.35 | 0.011 | +2.08 |
| complex_phase_only at identity | +2.7pp | ±0.37 | 0.011 | +2.28 |
| complex_phase at 90° rotation | +3.3pp | ±0.60 | 0.011 | +1.69 |
| complex_phase at 180° rotation | +2.8pp | ±0.39 | 0.011 | +2.22 |
| complex_phase under x-reflection | +1.8pp | ±0.63 | 0.011 | +0.89 |

The advantage is not an artifact of the absolute coordinates: it survives
rotations and reflections of the evaluation inputs. It is, however, still
dataset-dependent — on circles it is negative (identity: −1.1pp, Holm p=0.010;
reproducing the Mission-1 inversion), on quadrants exactly zero
(all Holm p ≥ 0.059), and on spiral not significant after correction
(identity +2.0pp, Holm p=0.264).

### 8.2 No learned model is geometrically robust without training-time
 augmentation

Under unseen rotations every learned model — real and complex alike —
collapses: two-moons accuracy at 0° is 0.83–0.87 for all learned models but
0.27–0.31 at 90° and 0.17–0.21 at 180° (below chance: the rotated moons are
systematically predicted as the opposite class). Spiral shows the same
pattern; quadrants separates label-preserving (180°: 0.97) from
label-flipping (90°: 0.03) rotations exactly as its XOR structure predicts.

Two controls confirm the mechanism:

- `complex_input_zero_phase` (magnitude-only input) is **exactly flat** under
  every rotation, reflection and permutation (0.5932 at every angle on
  two-moons) — invariant by construction, at a 27pp identity cost. The phase
  channel, not the complex arithmetic, is what makes learned representations
  orientation-sensitive.
- `real_group_avg` (logits averaged over 8 rotations) is exactly rotation-flat
  but pays a large identity cost wherever the task is not
  rotation-invariant: two-moons 0.6037 (−23pp), spiral 0.4858 (−15pp), and a
  hard chance floor of 0.496 on quadrants, where 45°-averaging is
  *incompatible with the XOR labels*. Only on circles — whose Bayes rule is
  genuinely rotation-invariant — does it match the best learned model (0.7811).
  **Invariance is only free when the task has the corresponding symmetry.**

### 8.3 The predicted scale-invariance of the phase readout is refuted at
 network level

Prediction P2 (input phase is exactly scale-invariant, so a pure phase readout
should not degrade under rescaling) is **falsified** for trained networks:
on two-moons at scale 0.5 the phase models drop significantly *more* than the
matched real baseline (complex_phase −9.7pp, complex_phase_only −12.3pp vs
real_matched −0.4pp; both Holm p=0.011). The reason is visible in the
derivations: W(s·z) + b = s·Wz + b, and the bias b — plus the subsequent
nonlinearities — destroys the exact phase invariance after the very first
layer. Input-level phase invariance does not survive composition with affine
biases. (On circles the phase readout is the *most* scale-robust model:
+3.2pp at scale 0.5, Holm p=0.010 — the direction of the scale effect is
dataset-dependent.)

### 8.4 Mixed-orientation training is where the phase readout helps most

After training on mixed orientations and evaluating on held-out angles
(60°–300°, never seen in training), two-moons (40 seeds):

| model | held-out accuracy |
|---|---|
| real_group_avg (invariant control) | 0.6036 |
| complex_input_zero_phase | 0.5935 |
| **complex_phase** | **0.5877** |
| real | 0.5582 |
| complex_no_phase | 0.5463 |
| real_matched | 0.5396 |
| complex_phase_only | 0.4920 |
| complex (vanilla) | 0.4732 |

complex_phase beats the matched real baseline by +4.8pp (95% CI ±1.5,
paired permutation p=1e-4, Holm p=0.011, d=0.97), while the vanilla complex
readout is 6.6pp *worse* and the pure phase readout 4.8pp worse. The
log-magnitude + phase combination — not phase alone — is what transfers
across orientations on this dataset. On circles the real baseline remains
ahead (complex_phase 0.7712 vs real_matched 0.7814); on spiral and quadrants
the mixed-training setting separates no models.

### 8.5 Answer to the research question

**The phase-aware advantage is a representational property, not a coordinate
artifact — but it is not an inductive bias toward geometric invariance.**

1. Where the advantage exists (two-moons), it persists under every
   orientation- and reflection-reversal of the input coordinates, and it grows
   when the training distribution forces orientation generalisation. The
   advantage therefore cannot be explained by the arbitrary coordinate frame
   of the dataset.
2. Phase-aware complex computation provides **no automatic geometric
   invariance whatsoever**: the equivariance derivations hold only for
   zero-bias networks, and every trained complex model is exactly as brittle
   to rotations as the real baseline. The representation that is invariant by
   construction (input magnitude) achieves invariance only by discarding the
   information phase carries.
3. The benefit is conditional on (a) the task's label geometry (two-moons:
   yes; circles/spiral: no or negative; quadrants: zero) and (b) the readout
   containing magnitude *and* phase features (complex_phase), not phase alone.
4. Complex-valued phase representations are best understood as a
   **parameter-efficient feature parametrisation** (≈56% of the real
   baseline's parameters) whose benefits are task- and training-
   distribution-dependent — not as a geometrically privileged encoding.

Figures: `figures/fig_phaseF_rotation_curves.png` (accuracy vs angle),
`fig_phaseF_scale_curves.png`, `fig_phaseF_combined_bars.png`,
`fig_phaseF_degradation_heat.png`, `fig_phaseF_decision_boundaries_*.png`,
`fig_phaseF_phase_representation_*.png`, `fig_phaseF_calibration_*.png`.

## 9. Limitations

- 2-D inputs only; grouping into complex pairs is the repository's existing
  convention, and with two features there is exactly one phase per sample.
- The Bayes-invariance argument applies to the *distribution*, not to the
  finite test sample: rotated test sets reuse the same noise draws rotated
  along, which is the paired-by-construction comparison we intend.
- The group-averaged control is invariant only on the discrete group of 45°
  rotations; between grid points it is approximate (measured drift < 0.1
  logits at 21° in the unit tests).
- Simulation-only results; no claim about quantum computation is made or
  implied. Complex-valued classical features are classical.
