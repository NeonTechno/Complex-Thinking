# Experiment G — Complex Cognitive Dynamics (CCD)

**Research question.** Can complex-valued neural dynamics improve the
*representation, revision and evaluation of competing hypotheses* over
time-varying evidence streams — specifically belief representation (H1),
contradiction handling (H2), counterfactual imagination (H3), belief revision
(H4), and their integration (H5)?

This experiment is sequential and evidence-centric. Earlier experiments in this
repository (A–F) studied static classification with conflicting views,
uncertainty and phase geometry; Experiment G adds **time**, **belief states**,
**hypothesis sets** and **revision dynamics**, none of which existed in the
repository before.

## Hypotheses (falsifiable operationalisations)

| ID | Operational definition | Falsifiable prediction | Experiment | Outcome measure | Baseline | Failure condition |
|---|---|---|---|---|---|---|
| H1 | Complex latent recurrent states can represent competing hypotheses and their evidence | Complex RNN ≥ parameter-matched real RNN/GRU on 4-state belief classification | D1 conflict, D5 multistep | 4-way accuracy, NLL, ECE, contradictory-class F1 | `real_rnn_matched`, `real_gru_matched` | Δaccuracy ≤ 0 with Holm-corrected p > 0.05, or complex significantly worse |
| H2 | Explicitly maintained conflicting evidence separates contradiction from uncertainty | Complex/CCD models improve contradictory-vs-unknown discrimination over matched real baselines | D1, D2, D4 | contradiction P/R/F1, unknown-vs-contradictory accuracy | `real_rnn_matched`, `real_gru_matched`, `symbolic_belief_only` | No significant improvement, or symbolic engine alone matches the neural models |
| H3 | Complex recurrent dynamics improve counterfactual hypothesis generation | Complex backbone ≥ matched real backbone on coverage@k, validity, diversity | D3 counterfactual | coverage@k, validity, unsupported rate, diversity | `imag_real` (matched real + identical head) | Δcoverage@k ≤ 0 at matched parameters |
| H4 | Maintaining and updating internal state revises beliefs more appropriately | Recurrent/CCD models beat the memoryless MLP and the static symbolic engine on revision metrics | D2 temporal, D4 misleading | revision accuracy, adaptation latency, unnecessary-change rate, resistance | `real_mlp`, `symbolic_belief_only` | No significant revision advantage for any recurrent model over these baselines |
| H5 | Integrating belief, contradiction, imagination and revision improves performance | Full CCD ≥ capacity-matched hybrid neuro-symbolic model with identical symbolic machinery | all datasets | all headline metrics | `hybrid_ns_matched` | CCD ≤ hybrid at matched parameters — complex workspace adds nothing beyond the symbolic prior |

A hypothesis is **supported** only by seed-joined paired permutation tests with
Holm correction against the stated baseline, and is **rejected** otherwise.
Prior findings from this repository constrain expectations: vanilla complex
MLPs showed no universal advantage, and phase-aware readouts showed
dataset-dependent advantages.

## Data-generating models (synthetic, seeded, split-controlled)

Every observation is `(value, polarity, reliability, source)` encoded as an
8-dimensional vector: signed weight, magnitude, polarity, reliability and a
source one-hot. Missing evidence is an explicit all-neutral step. The same raw
features are given to every model; no model receives privileged information.

| ID | name | task | seq len | description |
|---|---|---|---|---|
| D1 | `conflict` | final 4-state | 12 | supported / rejected / contradictory / unknown states generated from strong/weak evidence mixes with varied reliability |
| D2 | `temporal` | per-step 4-state | 24 | truth switches 1–2 times; 25 % of sources are stale (report with delay); labels reset per truth epoch so temporally compatible "contradictions" appear |
| D3 | `counterfactual` | explanation set | 12 | one of 4 explanation types generated the signature observations, 40 % masked; an analytic consistency mask marks which explanations remain viable |
| D4 | `misleading` | per-step 4-state | 20 | a strong low-reliability source pushes the wrong polarity until a reliable source reveals the truth; correct pre-reliable answer is UNKNOWN |
| D5 | `multistep` | final 4-state | 24 | key evidence near step 2 + decision evidence at step 23 separated by distractors; requires long-range integration |

Splits are 70/15/15 (train/val/test) from a seeded permutation; a given seed
produces the identical dataset instance for every model (paired design).

## Models

All models are registered in
`src/complex_thinking/cognitive/ccd_model.py::MODEL_REGISTRY` and share the
same interface, optimizer, budget and data. Parameter counts are real-scalar
counts (`count_parameters`); `*_matched` variants match the total model
parameter count of the corresponding complex model by searching real hidden
widths.

| model | backbone | symbolic belief | contradiction | imagination | revision gate |
|---|---|---|---|---|---|
| `symbolic_belief_only` | none (rule engine) | yes | yes | — | — |
| `real_mlp` | pooled MLP (no memory) | — | — | — | — |
| `real_rnn` / `real_rnn_matched` | tanh-RNN | — | — | — | — |
| `real_gru` / `real_gru_matched` | GRU (gated control) | — | — | — | — |
| `complex_rnn` | complex RNN, modReLU, cartesian readout | — | — | — | — |
| `complex_rnn_phase` | complex RNN, (log|z|, cos θ, sin θ) readout | — | — | — | — |
| `complex_belief_rnn` | complex RNN + belief features per step | yes | — | — | — |
| `real_belief_rnn` | tanh-RNN + belief features per step | yes | — | — | — |
| `hybrid_ns` / `hybrid_ns_matched` | real RNN + full symbolic stack | yes | yes | yes | yes |
| `ccd` | complex RNN + full symbolic stack | yes | yes | yes | yes |
| `imag_real` / `imag_complex` | matched real / complex + imagination head only | — | — | yes | — |
| `attn_real` / `attn_phase` | real RNN + real / phase-aware attention pooling | — | — | — | — |

**Information fairness.** The symbolic engines compute (s⁺, s⁻) streams from
the same raw evidence features every model sees; CCD and hybrid models receive
them as precomputed head inputs (an architectural prior, reported explicitly).
The revision gate mixes neural logits with the rule engine's four-state logits
via a learned scalar α = σ(gate). No model accesses ground truth.

## Training protocol (frozen before test evaluation)

- Adam, full batch, weight decay 0, max 300 epochs.
- Validation-based early stopping: evaluate val loss every 10 epochs, stop
  after 3 non-improving checks, restore best-validation weights.
- Learning-rate selection per (model, dataset) on **validation loss only**,
  grid {1e-3, 3e-3}, selection seeds {0, 1, 2}; frozen in
  `results/experiment_g/expG-lrselect-*/selection.json` before the main run.
  This stage exists because pilot runs showed the comparison at a single
  learning rate is dominated by optimization speed, not representation.
- Main runs: 20 seeds (0–19). Ablations: 20 seeds. All comparisons joined by
  actual seed IDs.

## Metrics

Belief representation: 4-state accuracy, NLL, ECE, Brier, per-class P/R/F1 for
CONTRADICTORY, unknown-vs-contradictory accuracy. Revision: per-step accuracy,
final accuracy, pre-switch accuracy, adaptation latency, unnecessary-change
rate, conflict-resolution accuracy. Imagination: coverage@k (k = 2), top-1
accuracy, validity, unsupported rate, diversity, hypothesis entropy, coverage
of valid explanations. System: real-scalar parameter count, wall-clock training
time, epochs used.

## Statistical analysis

Seed-joined paired sign-flip permutation tests (10,000 permutations) on
per-seed differences; 95 % CIs as 1.96·std/√n; Cohen's d effect sizes;
Holm-Bonferroni correction within each (dataset, comparison) metric family.
Implementation: `experiments/analyse_experiment_g.py` (reuses
`complex_thinking.analysis`).

## Exact reproduction commands

```bash
pip install -e ".[dev]"
python experiments/run_experiment_g.py smoke                                   # sanity
python experiments/run_experiment_g.py select_lr --seeds 0 1 2 --jobs 5        # validation-only LR selection
SEL=$(ls -d results/experiment_g/expG-lrselect-* | tail -1)/selection.json
python experiments/run_experiment_g.py main --lr-selection "$SEL" --jobs 5     # 20 seeds
python experiments/run_experiment_g.py ablations --lr-selection "$SEL" --jobs 5
python experiments/run_experiment_g.py symbolic --jobs 5                       # rule-engine reference
python experiments/run_experiment_g.py advanced --jobs 5                       # 7.1–7.5
python experiments/analyse_experiment_g.py results/experiment_g/expG-main-* results/experiment_g/expG-ablations-* results/experiment_g/expG-symbolic-*
python experiments/make_experiment_g_figures.py \
  --summary results/experiment_g/analysis/summary_by_model_dataset.csv \
  --advanced-run $(ls -d results/experiment_g/expG-advanced-* | tail -1)
```

## Ablations

`ccd` vs `ccd_no_phase` (magnitude-only readout), `ccd_no_magnitude`
(phase-only readout), `ccd_no_belief`, `ccd_no_contradiction`,
`ccd_no_imagination`, `ccd_no_revision` (gate removed, α = 1),
`ccd_no_recurrence` (pooled MLP backbone + full symbolic stack),
`ccd_random_phase` (input phase randomised every step), and
`ccd_shuffled_provenance` (source one-hot permuted). Together with
`hybrid_ns_matched` this separates complex arithmetic, phase, magnitude,
recurrent memory, and symbolic structure.

## Advanced experiments (Phase 7)

1. **7.1 Phase dynamics** — complex latent phase/magnitude trajectories
   aligned to truth switches and reliable-evidence arrivals
   (`advanced_phase_trajectories`).
2. **7.2 Memory persistence** — accuracy as a function of the distance between
   key and decision evidence (2–21 steps) across backbones
   (`advanced_memory_persistence`).
3. **7.3 Complex-valued attention** — phase-aware attention
   (`attn_phase`: relevance = |⟨q, z_t⟩|² with a complex query) vs real
   attention under matched budgets, part of the main run.
4. **7.4 Representation geometry** — mean angular phase distance between latent
   final states grouped by same vs different hypothesis/state, with a label
   permutation test; no geometric assumption is baked in
   (`advanced_geometry`).
5. **7.5 Generalisation** — train on reliable-only evidence, evaluate on
   mixed-reliability, unreliable, and noisier held-out regimes
   (`advanced_generalisation`).

## Edge cases covered by tests

`tests/cognitive/` (87 tests): no evidence, all-missing sequences,
contradictory evidence, extreme values (1e6 inputs), NaN/Inf rejection,
long sequences (T = 100), single-step sequences, empty candidate sets
(k > K raises), all-unreliable evidence, conflicting timestamps (D2 stale
sources), repeated evidence, deterministic reproducibility (bitwise), split
disjointness, seed-joined statistics, and parameter-count verification.

## Honesty rules observed in this experiment

- No result is reported that is absent from a committed `metrics.csv`.
- A pilot revealed that the initial 40-epoch budget manufactured an apparent
  complex advantage; the protocol was frozen with convergence guarantees and
  validation-based LR selection **before** any test evaluation. The pilot runs
  are preserved in `results/experiment_g/expG-pilot-*`.
- Negative results are reported with equal prominence in the research report.
- Computational belief states are never described as consciousness or genuine
  beliefs; all language uses hypothesis representation, evidence state,
  confidence and belief revision.
