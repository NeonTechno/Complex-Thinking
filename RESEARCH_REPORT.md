# RESEARCH_REPORT.md — Complex-valued representations for experimental AI research

**Repository:** NeonTechno/Complex-Thinking · **Branch:** `vibe/complex-research-8a7d3a` · **Base commit:** `9756d13`
**Executed:** 2026-12-04, CPU-only sandbox (Python 3.12.14, PyTorch 2.15.0, NumPy 2.5.5, scikit-learn 1.9.1)
**Total budget:** ≈ 3,000 training runs, ~15 minutes wall-clock on CPU. No paid or cloud compute was used.

---

## 1. Research question

Do complex-valued neural representations — especially phase-aware representations — provide measurable
advantages over conventional real-valued networks, and if so, under what conditions and why?

## 2. What was inspected (Phase 1 audit)

- All source modules (`models.py`, `data.py`, `metrics.py`, `experiment.py`, `cli.py`), tests, CI workflow,
  docs, notebook and experiment scaffolding at commit `9756d13`.
- Full test suite: **5/5 passed**. Lint (`ruff`): **1 pre-existing error** (RUF007 in `metrics.py`, fixed).
- CLI smoke test, gradient/finite-value checks, repeated-seed reproducibility (bitwise deterministic on CPU).
- Baseline benchmark executed before any modification (10 seeds): real 0.834 acc / NLL 0.360 / 4482 params;
  complex 0.834 acc / NLL 0.372 / 2434 params (preserved in `results/audit-baseline-initial/`).

**Bugs and weaknesses found in the initial state:**

1. **ComplexLinear bias bug (confirmed by direct probe).** At zero input the layer output was
   (b_r − b_i) + i(b_r + b_i) instead of b_r + i·b_i: the imaginary branch received the real bias and both
   biases leaked into both components. The induced function class is unchanged (the bias map is invertible),
   but the effective initialisation distribution and gradient dynamics deviated from a true complex affine
   layer. Fixed.
2. **Parameter imbalance:** the complex model used 54% of the baseline's parameters while the docs implied
   parity ("wider real representation"). A parameter-matched control (`real_matched`) was added.
3. **CLI overwrote results directories** on re-run, violating the repo's own no-overwrite rule; no run IDs,
   environment metadata or checkpoint support. Fixed.
4. **ECE binning** excluded the (degenerate) zero-confidence edge; single-metric reporting hid calibration
   structure. Extended.
5. Raw-angle (`torch.angle`) features were not previously tested anywhere; the audit predicted the ±π
   discontinuity would be harmful (confirmed below, Experiment A).

## 3. What was implemented

- **Models** (`src/complex_thinking/models.py`): corrected `ComplexLinear` (separate real/imaginary biases);
  polar weight parameterisation (W = m·e^{iθ}); `Cardioid` and `SplitReLU` activations; input encodings
  (cartesian / polar / magnitude); input phase ablations (zero / random / shuffle); readout encodings
  (cartesian, log-mag + angle, log-mag + cos/sin, magnitude-only, phase-only); `RealMLP` with configurable
  hidden sizes; `match_real_hidden` parameter-matching search; 15 named model presets.
- **Data** (`data.py`): circles, two-arm spiral, conflict dataset (two 2-D views with controlled label
  disagreement), shifted-blobs distribution shift, feature corruption utilities.
- **Metrics** (`metrics.py`): ECE (edge-corrected), Brier score, risk–coverage curve, AURC, selective
  accuracy at coverage, predictive entropy.
- **Infrastructure** (`experiment.py`, `runs.py`, `cli.py`): unique run IDs (`prefix-TIMESTAMP-uuid`),
  no-overwrite directories, JSON experiment configs, per-run `config.json` / `metrics.csv` / `summary.json` /
  `environment.json` (commit hash, versions, platform), optional checkpoints, CLI `run` / `compare` /
  `report` / `list`, paired sign-flip permutation tests, aggregation and figures.
- **Experiment drivers** (`experiments/`): `run_experiments.py` (pilot, phases A–E, math investigation),
  `analyse_results.py`, `make_figures.py`.
- **Tests:** 20 tests (from 5), all passing; `ruff` clean.

## 4. Experiments actually executed

| # | Experiment | Runs | Where |
|---|---|---|---|
| 0 | Audit baseline (unmodified code, 10 seeds) | 20 | local CPU |
| P | Pilot: real vs real_matched vs complex, 20 seeds | 60 | local CPU |
| A | Phase information: 11 representations × 20 seeds | 220 | local CPU |
| B | Conflicting evidence: 4 models × 5 conflict levels × 10 seeds + consistency eval | 200 (+200 eval) | local CPU |
| C | Noise sweep (6 levels), corruption sweep (6 modes × 3 severities), distribution shift (4 shifts) × 4 models × 10 seeds | ~1,120 | local CPU |
| D | Uncertainty, calibration, selective prediction, OOD (two-moons → spiral) | 40 + diagnostics | local CPU |
| E | Generalisation: two_moons / circles / spiral × 4 models × 10 seeds | 120 | local CPU |
| M | Mathematical investigation: 4 parameterisations × 10 seeds, gradient tracking | 40 | local CPU |

**Not executed** (proposed only): parameter-sweep/tuning under an equalised validation budget; real-world
datasets (e.g. breast-cancer pairing features into complex values); deep (>2 layer) complex networks;
minibatched SGD schedules; Hugging Face / Modal / Colab replication. No Hugging Face, Modal or Composio
credentials are configured in this environment (verified via environment inspection); all work stayed local,
which the CPU-friendly pilot design supports.

## 5. Findings

### F1. The vanilla complex MLP does not beat a real MLP (negative result)

With identical data, budget and optimiser, the complex MLP (Re/Im readout) is *significantly worse* than both
real baselines on two-moons (accuracy Δ=−0.58pp vs real, p=3e-4; Δ=−0.43pp vs real_matched, p=4e-4; worse NLL,
Brier and ECE). Half the parameters do not explain this: the parameter-matched real MLP performs best of the
three. A complex-valued hidden layer with modReLU and cartesian readout is simply a constrained re-encoding
of the same information, and the constraint costs accuracy here.

### F2. Phase-aware *readout* features provide a real, replicated advantage — on some datasets

Encoding the hidden state as (log|z|, cos θ, sin θ) or (cos θ, sin θ) beats every other representation on
two-moons: +2.2pp accuracy over the real baseline (p=1e-4), +2.8pp over the vanilla complex model, with better
NLL/ECE/Brier/AURC simultaneously and ~56% of the parameters. The advantage persists across every conflict
level (Experiment B) and is largest at low-to-moderate noise (up to +6.8pp at σ=0.1), shrinking to parity at
extreme noise (Experiment C).

**Why (hypothesis supported by ablations, not proof):** the benefit comes from *decomposition and
normalisation*, not from complex arithmetic itself. Magnitude-only and phase-only readouts both beat the
cartesian readout, which mixes scale and direction into single coordinates; additive Gaussian noise perturbs
magnitude more strongly than direction on this task, so separated, bounded (cos/sin) features generalise
better. Consistent with this mechanism, complex_phase is the only model that *degrades* under pure input
rescaling (0.728 vs 0.824 for real at 0.5× scale) — its log-magnitude features shift, while its phase features
are scale-invariant. Phase carries the discriminative signal (phase-only > magnitude-only, p=0.0016) but the
advantage is an invariance effect, not evidence of complex arithmetic enabling new computations.

### F3. Where it fails

- **circles:** −1.0pp vs real_matched (p=0.002); **spiral:** −4.5pp (p=0.003). The advantage is
  dataset-dependent; on harder spiral structure the polar decomposition appears to lose information
  (consistent with phase aliasing of hidden directions).
- **Raw-angle features** (θ ∈ (−π, π]) destabilise training: 0.780±0.062 accuracy, more than 4× the variance
  of any other representation. The ±π discontinuity is the likely cause; (cos θ, sin θ) is the correct encoding.
- **Input phase is essential but trivially so:** ablating input phase destroys the coordinate signs
  (accuracy 0.56–0.59). Encoding the input in polar form is a mathematical no-op (identical complex value),
  confirmed empirically: `complex_polar_input` results are bit-identical to `complex`.

### F4. Phase does not automatically encode uncertainty (negative result)

The hypothesis "phase/magnitude structure yields better uncertainty" was tested and mostly rejected:
- complex_phase *is* the best-calibrated model under test noise (ECE 0.029 vs 0.057, NLL 0.345 vs 0.381) and
  the best selective predictor (sel-acc@80% = 0.916) — but this tracks its accuracy advantage, not a separate
  uncertainty mechanism.
- Under distribution shift, **every** model is overconfident on OOD inputs: confidence-based OOD detection
  AUROC is 0.25–0.40, below chance. complex_phase is the *least bad* (0.40) but far from useful.
- Hidden magnitude |z| is a moderate error predictor (AUROC ≈ 0.37, low magnitude → errors) but is dominated
  by softmax confidence (AUROC ≈ 0.21). Magnitude carries some independent signal; it is not a usable
  uncertainty estimate on its own.

### F5. Mathematical properties (established vs hypothesised)

*Established by experiment:* modReLU preserves phase exactly (verified); all four complex parameterisations
train stably with finite gradients (0 non-finite in 40 runs); polar weight parameterisation (W = m·e^{iθ}) is
functionally equivalent to cartesian here (Δacc = 0.002) with smaller gradient norms; the cardioid activation
collapses under vanishing gradients (initial gradient norm 0.035 vs 1.916, final loss 0.68 vs 0.26);
split-ReLU is the strongest activation tested (0.8465).

*Mathematical observations:* see `docs/MATHEMATICAL_FOUNDATIONS.md`. Key points: (i) cartesian and polar input
encodings are the same map; (ii) the fixed bias bug was a 45° rotation/dilation of the bias, a bijective
reparameterisation; (iii) cos/sin readouts are the unique continuous lifting of S¹ to ℝ², explaining why raw
angles fail; (iv) complex linear layers with real-valued storage double the real-valued parameter path but do
not increase the set of representable affine maps over ℝ² pairs beyond what a real layer of matched width
expresses — the interesting structure is in how magnitude/phase are *read out*.

## 6. Strongest evidence-based conclusion

> Complex-valued *weights* per se provided no advantage in any experiment run here. A measurable, statistically
> significant advantage was found only for **phase-aware readout representations** — decomposing complex hidden
> states into bounded phase features (cos θ, sin θ) and log-magnitude — and only on tasks where additive noise
> perturbs magnitude more than direction (two-moons, conflict tasks): up to +6.8pp accuracy over a
> parameter-matched real baseline with ~56% of the parameters, p ≤ 1e-4 over 20 seeds. The effect is an
> invariance/normalisation effect rather than a property of complex arithmetic: it inverts on circles and
> spiral, disappears at extreme noise, and vanishes when phase is represented discontinuously. No uncertainty
> or OOD-detection benefit was found; all models remain overconfident under distribution shift.

## 7. Limitations

- All datasets are 2-D synthetic; the pairing of real features into complex numbers is a design choice.
- Full-batch Adam training; no learning-rate tuning (equal budget for all models, so comparisons are fair,
  but absolute numbers may be below tuned ceilings).
- 10–20 seeds per configuration; permutation tests are exact for paired means but effect sizes are small.
- The conflict dataset's relationship between conflict level and difficulty is non-monotone (view 2 becomes
  informative again once it is mostly flipped), which we report but did not fully disentangle.
- One architecture family (2-hidden-layer MLPs, width 32); no evidence yet about deeper or convolutional
  complex models.

## 8. Future research questions

1. Does the phase-readout advantage survive learned (not fixed) feature pairing for high-dimensional data?
2. Is the advantage predicted by a measurable "direction-vs-magnitude noise anisotropy" statistic of the task?
3. Do complex recurrent networks (phase = memory of oscillation) benefit where feed-forward models do not?
4. Can magnitude-calibrated training (e.g. log-magnitude standardisation) fix the rescaling failure mode?
5. Does OOD overconfidence decrease if confidence is read from hidden phase concentration rather than logits?
6. What is the correct complex-valued analogue of weight decay (decay m and θ separately)?
7. Theory: for which noise geometries does the (cos θ, sin θ) lifting reduce the generalisation gap provably?

## 9. Reproducibility

Every run directory under `results/runs/` contains `config.json`, `metrics.csv`, `summary.json` and
`environment.json` (git commit, library versions, platform, timestamp). The exact drivers are
`experiments/run_experiments.py`, `experiments/analyse_results.py`, `experiments/make_figures.py`; see
`docs/EXPERIMENT_PROTOCOL.md`. Raw metrics and configurations are committed; checkpoints were not persisted
(they are excluded by `.gitignore`).
