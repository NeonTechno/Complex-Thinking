# EXPERIMENT_LOG.md — chronological experiment history

All times UTC, 2026-12-04. Environment: CPU sandbox, Python 3.12.14, PyTorch 2.15.0+cu132, NumPy 2.5.5,
scikit-learn 1.9.1. Base commit `9756d13` (main). Research branch `vibe/complex-research-8a7d3a`.

| time | action | outcome |
|---|---|---|
| 00:00 | Cloned/inspected repo at `9756d13`; created venv; installed package | install OK |
| 00:00 | Ran existing test suite | 5/5 passed |
| 00:00 | Ran `ruff check src tests` | 1 pre-existing error (RUF007, metrics.py) |
| 00:01 | Baseline run, unmodified code, 10 seeds → `results/audit-baseline-initial/` | real 0.834 acc/4482 params; complex 0.834 acc/2434 params; complex NLL/ECE worse |
| 00:02 | Determinism check: same seed twice | bitwise identical |
| 00:02 | Gradient probes; ModReLU near-zero gradient check | finite; no explosion |
| 00:02 | **Bug confirmed:** ComplexLinear bias mixing — zero input gives (b_r−b_i)+i(b_r+b_i) | documented; function class unchanged (bijective bias map) |
| 00:03 | Created branch `vibe/complex-research-8a7d3a` | — |
| 00:05–00:15 | Implemented extended models, datasets, metrics, run registry, CLI, tests | 20/20 tests pass; ruff clean |
| 00:16 | CLI smoke test (`run`/`compare`/`report`/`list`) | OK |
| 00:16 | Commit `66a8647` "Extend models, datasets, metrics and experiment infrastructure" | — |
| 00:19 | Pilot 3 seeds (sanity) | OK, ~1.6 s/run |
| 00:20 | Pilot 20 seeds → `results/runs/pilot-*82742a` | complex −0.58pp vs real (p=3e-4) — negative result for vanilla complex model |
| 00:22 | Experiment A: 11 representations × 20 seeds → `phaseA-*b15be2` | phase-readout (cos/sin) best: 0.861–0.867; raw angle unstable 0.780±0.062; input-phase ablation collapses to 0.56–0.59 |
| 00:26 | Experiment B: conflict dataset, 5 levels × 4 models × 10 seeds + view-consistency eval → `phaseB-*0440fd` | complex_phase best at all conflict levels; consistency nearly identical across families |
| 00:30 | Experiment C: noise sweep, corruption sweep, distribution shift → `phaseC-*756968` | advantage shrinks with noise; scale-0.5 corruption breaks complex_phase (0.728 vs 0.824) |
| 00:32 | Experiment D (first run) | two diagnostic bugs found (AUROC sign; duplicated-zero magnitude AUROC) — fixed and rerun |
| 00:34 | Experiment D rerun → `phaseD-*9e9191` | no OOD benefit (AUROC 0.25–0.40 for all); complex_phase best calibrated; \|z\| error-AUROC 0.37 < confidence 0.21 |
| 00:35 | Experiment E: two_moons / circles / spiral → `phaseE-*` | advantage inverts: circles −1.0pp, spiral −4.5pp vs real_matched |
| 00:36 | Mathematical investigation: 4 parameterisations × 10 seeds → `math-*e92c6e` | stable gradients everywhere; cardioid vanishing-gradient failure; polar weights ≈ cartesian |
| 00:40 | `analyse_results.py` consolidated analysis + paired permutation tests → `results/analysis/` | report written |
| 00:45 | `make_figures.py` → 9 figures in `figures/` | — |
| 00:50 | Deliverables written; final test + lint run; commits | see below |


| 22:17 | Google Colab pilot, 3 seeds × 50 epochs → `results/runs/colab-pilot-20261204T221707Z-d8e6b6/` | complex +0.28pp accuracy, but worse NLL/ECE; 2,434 vs 4,482 params; exploratory only |

## Commits on `vibe/complex-research-8a7d3a`

1. `66a8647` — Extend models, datasets, metrics and experiment infrastructure
2. `a1ce95e` — Add experiment driver, analysis pipeline and figures
3. (final) — Add research deliverables (reports, docs, results, figures)

## Deviations and integrity notes

- The original CLI/`run_one` signature was preserved; the initial 10-seed baseline was produced with
  unmodified code before any change.
- Two diagnostic-computation bugs in phase D were discovered by inspection of implausible values (negative
  AUROC from an inverted trapezoid; a duplicated-zero trick that corrupted the magnitude AUROC), fixed, and
  the whole experiment rerun. Earlier defective phase D outputs were superseded (new unique run IDs; nothing
  overwritten).
- Experiments proposed but **not** executed: hyperparameter tuning under an equalised validation budget,
  real-world datasets, deeper architectures, cloud replication (no HF/Modal credentials configured).

---

# Experiment F — Phase Geometry and Coordinate Invariance

**Branch:** `vibe/phase-geometry-8a7d3a` · **Date:** 2026-12-04 · **Hardware:** local CPU sandbox

| time (min) | action | outcome |
|---|---|---|
| 0 | Audit of models/data/experiment/analysis; branch created from `vibe/complex-lab-8a7d3a` (9bbcb56) | phase readout encodings and presets reused unchanged |
| 5 | `src/complex_thinking/transforms.py`: rotation/reflection/translation/uniform+anisotropic scaling/feature permutation/combined/random with exact math in docstrings | — |
| 7 | New dataset `quadrants` (Gaussian XOR); initial claim "rotation-invariant labels" **falsified by test**: 90° rotation flips XOR labels, 180° preserves them | docstring corrected before any experiment ran |
| 8 | Bug found & fixed: `GroupAveragedRealMLP` reshaped logits with wrong axis order (n-major vs k-major) — group-averaged outputs mixed samples | caught by invariance unit test |
| 10 | 28 transformation/invariance/equivariance tests (`tests/test_transforms.py`) | pass; zero-bias complex layer verified phase-equivariant to <1e-4 |
| 12 | `experiments/run_phase_geometry.py` driver: 8 models × 6 settings × 4 datasets, paired by seed, every eval row records the exact transform | — |
| 14 | Smoke run `phaseF-smoke` (3 models × 2 seeds) | pipeline OK; group-avg at chance on quadrants already visible |
| 15 | `experiments/verify_phase_math.py`: numerical verification of all analytic claims (rotation shifts arg by α; scaling preserves arg; reflection arg→−arg; anisotropic formula; translation nonlinear) | max error 5e-7 → `results/analysis/phase_math_verification.json` |
| 18 | `analysis.py`: added paired Cohen's d + Holm–Bonferroni `holm_correction` (unit-tested) | — |
| 20 | Pilot: 4 datasets × 8 models × 20 seeds × 6 settings → `phaseF-pilot-20seed` (34,560 eval rows, ~14 min CPU) | — |
| 36 | Pilot findings: all learned models collapse under rotation; zero-phase input exactly flat; group-avg chance-level on quadrants; **mixed-rotation training: complex_phase +9.1pp over real_matched (pilot)** — flagged for seed expansion | — |
| 40 | Figures (16) → `figures/fig_phaseF_*.png` | — |
| 55 | Expansion: two_moons + circles seeds 20–39 → `phaseF-expand-40seed` (17,280 rows, ~16 min) | mixed-rotation gap narrows +9.1pp → **+4.8pp** (Holm p=0.011, d=0.97); pure-phase readout flips to −4.8pp — expansion changed the story, pilot alone would have overstated it |
| 72 | Combined analysis (51,840 rows, exact-duplicate dedup) → `results/analysis/phase_geometry_analysis.md` | Holm-corrected primary family; effect sizes |
| 80 | `docs/PHASE_GEOMETRY.md` written (derivations, predictions P1–P4, results, limitations); RESULTS.md updated | P2 (phase scale-invariance at network level) **refuted**; P1 partially confirmed (advantage survives rotations but no automatic invariance) |
| 90 | Full test suite + lint + commit | see below |

## Integrity notes

- All transformations act on coordinates only; labels unchanged, so Bayes accuracy is transform-invariant and drops measure representation brittleness.
- Mixed-orientation training uses angles {0°,30°,90°,150°,210°,270°,330°}; evaluation on held-out {60°,120°,180°,240°,300°} only; unit-tested that held-out rotations are absent from the training set.
- No test data used for any decision; hyperparameters frozen from the Mission-1 protocol (Adam lr=1e-3, 100 epochs, width 32, depth 2, n=2400).
- Pilot-to-expansion discrepancy (+9.1pp → +4.8pp) is reported verbatim; the 20-seed pilot alone would have overstated the effect.
- Nothing overwritten: every run has a unique `phaseF-*` ID (`prepare_output_dir` raises on duplicates).
- Experiments proposed but not executed: larger K for the group-averaged control, learned canonicalisation networks, real-image datasets, rotation-ensemble evaluation at test time.
