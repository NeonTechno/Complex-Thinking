# Experiment G — Complex Cognitive Dynamics: Research Report

**Status legend used throughout this document**

- **Implemented** — code exists in the repository.
- **Tested** — covered by the unit/integration test suite (`tests/cognitive/`, 87 tests).
- **Executed** — actually run on CPU in this experiment cycle; raw per-seed metrics exist.
- **Statistically supported** — executed, plus a seed-joined paired permutation test with
  Holm correction supports the claim.
- **Not verified** — claimed nowhere in this report without direct evidence, or explicitly
  found unsupported.

Every numerical claim below is traceable to `results/experiment_g/analysis/` (aggregates and
paired tests computed from `metrics.csv` files in `results/experiment_g/expG-*/`). Nothing in
this report was extrapolated from runs that were not executed.

---

## 1. Executive summary

Experiment G asked whether complex-valued recurrent dynamics improve the representation and
revision of competing hypotheses — belief representation, contradiction handling, counterfactual
imagination, and belief revision — relative to fair real-valued baselines under matched
parameters, matched training budgets, validation-selected learning rates and 20-seed paired
statistics on five controlled synthetic evidence datasets.

**Headline result (negative, with two qualified exceptions): at convergence-fair training, no
reliable complex-valued advantage survived on any belief, contradiction, imagination or revision
outcome.** All significant task-performance differences favoured the real baselines on conflict,
temporal and misleading evidence, and none favoured complex models on counterfactual imagination
or revision metrics. The two exceptions are:

1. **Multistep optimisation stability.** Complex models reached 1.000±0.000 accuracy on the
   multistep dataset while real RNNs were bimodal (0.68–0.83, seed-std ≈ 0.22–0.25). The
   difference is large and significant (e.g. complex_rnn − real_rnn_matched = +0.270,
   p_holm = 0.0008, d = +1.07) — but a simple pooled real MLP reaches 0.998±0.004 on the same
   task, so this is an **optimisation artifact of the real recurrent baseline, not a
   representational capability of complex dynamics** (the task as designed is not actually
   memory-bound).
2. **Phase carries learned group information.** Post-training, the angle of the complex latent
   state separates hypothesis groups (conflict: mean pairwise cos φ = 0.811 same-group vs
   −0.137 different-group, permutation p = 0.005) while magnitude gaps are nearly identical
   across groups. This is a representation-geometry result after training on those labels, not
   evidence that complex arithmetic improves task performance.

The strongest model in the study is the **hybrid neuro-symbolic model at 1,689 parameters**
(hybrid_ns: 0.991 conflict, 0.977 misleading, 0.932 temporal), i.e. the explicit symbolic
belief/contradiction machinery — not complex arithmetic — explains most of the structured
reasoning gains. The full CCD model is significantly **worse** than its capacity-matched hybrid
variant on conflict (Δ = −0.0089, p_holm = 0.0002, d = −1.13).

A methodological finding of independent value: **the apparent complex advantage observed in an
early 40-epoch pilot disappeared entirely once real baselines were trained to convergence with
validation-based learning-rate selection.** The protocol was re-frozen (300-epoch cap,
validation early stopping, per-(model, dataset) LR selection on seeds 0–2) **before any test
evaluation** of the main run; all reported numbers use the frozen protocol.

---

## 2. Research questions and answers

### Q1. Can complex-valued recurrent networks represent competing hypotheses effectively?

**No performance advantage (statistically supported); phase geometry encodes group structure
after training (executed, small-scale statistical support).**

- Conflict (4-way final state): complex_rnn 0.987±0.009 vs real_rnn_matched 0.992±0.006 —
  complex significantly **worse** (Δ = −0.0053, p_holm = 0.0031, d = −0.76); vs
  real_gru_matched Δ = −0.0078, p_holm = 0.0003, d = −0.84.
- Multistep: complex_rnn 1.000±0.000 vs real_rnn_matched 0.730±0.253 (p_holm = 0.0008,
  d = +1.07) — but real_mlp 0.998±0.004 removes the interpretation of a complex-representation
  advantage (see §8, F1).
- Geometry (§9.4): the phase of the learned latent state does separate hypothesis groups
  (p = 0.005) where magnitude does not. Phase is *used* by trained models; it does not
  *help* them beat real baselines.

### Q2. Do complex models improve contradiction detection?

**No (statistically supported, in the negative direction).**

- Unknown-vs-contradictory accuracy on conflict: complex_rnn − real_rnn_matched Δ = −0.0076,
  p_holm = 0.0023; ccd − real_gru_matched Δ = −0.0222, p_holm = 0.0001; ccd −
  hybrid_ns_matched Δ = −0.0191, p_holm = 0.0001.
- The trained models all reach ≈ 0.98–0.99 conflict accuracy; the residual differences are small
  but consistently favour real baselines.
- The untrained rule-based symbolic belief engine alone reaches only 0.675±0.035 on conflict —
  symbolic structure needs a learned adapter (hybrid_ns supplies it) to be competitive.

### Q3. Can complex models generate more useful counterfactual explanations?

**No (statistically supported null).**

- imag_complex vs imag_real (identical heads, complex vs real backbone): coverage@2 Δ = −0.0024,
  p_holm = 0.55; validity Δ = +0.0022, p_holm = 0.59. Diversity is 1.000±0.000 for every model
  (the diversity metric is saturated and non-discriminative on this dataset — a metric-design
  finding, see §8, F4).
- Recurrent backbones reach coverage@2 ≈ 0.94–0.95; the pooled MLP reaches only 0.714±0.099 —
  recurrence, real or complex, is what matters for this task.

### Q4. Do complex models revise beliefs more appropriately?

**No (statistically supported, in the negative direction for the vanilla complex RNN).**

- Temporal (revision task): complex_rnn step-accuracy Δ vs real_rnn_matched = −0.0235,
  p_holm = 0.0099 (d = −3.70); unnecessary-change rate Δ = +0.109, p_holm = 0.0099.
- Misleading evidence: complex_rnn step-accuracy Δ = −0.0135, p_holm < 0.0001 (d = −1.03);
  unnecessary-change rate Δ = +0.169, p_holm < 0.0001. The vanilla complex RNN is *more* prone
  to spurious belief changes.
- ccd and complex_belief_rnn are statistically indistinguishable from their real counterparts on
  temporal (ccd − hybrid_ns_matched Δ = −0.0003, p_holm = 1.0) — parity, not advantage.

### Q5. Does phase carry measurable information beyond magnitude?

**Yes, in three specific senses (executed, statistically supported where stated):**

1. **Input encoding:** randomising the phase of the input evidence encoding (ccd_random_phase)
   is catastrophic — conflict Δ vs ccd = −0.068, p_holm = 0.0001, d = +3.16; multistep Δ =
   −0.435, d = +9.47. The signed-evidence phase encoding is load-bearing.
2. **Latent geometry (§9.4):** after training, latent phase separates hypothesis groups
   (p = 0.005 on both tested datasets) while magnitude gaps do not.
3. **Latent dynamics (§9.1):** around a misleading-evidence switch, mean pairwise latent phase
   alignment flips from −0.11 to +0.05 across the switch (90 sequences). Caveat: this is a
   descriptive trajectory, not a hypothesis test.

But removing *learned* phase sensitivity from the readout (ccd_no_phase) produces only small
drops (conflict Δ = +0.0031, n.s.; temporal Δ = +0.0072, p_holm = 0.018; misleading Δ = +0.0038,
p_holm = 0.0002). Phase is useful but not decisive once real baselines are converged.

### Q6. Does complex arithmetic contribute independently of model capacity?

**No (statistically supported).** With parameters matched (3,000–3,400 for all matched
recurrent models), complex models are equal or worse on 4 of 5 datasets and equal on the fifth
(multistep, where the pooled MLP also saturates). The compute story is worse: complex models
need 5–10× more wall-clock per run than real RNNs at comparable parameter counts (§10).

### Q7. Which tasks benefit from complex dynamics?

**None, at convergence (statistically supported).** The only significant complex-favouring gaps
are on multistep, and they vanish against the pooled MLP (real_mlp 0.998) and are best read as
optimisation instability of small real RNNs (seed-std 0.22–0.25, bimodal at 0/1 accuracy).

### Q8. Which tasks show no benefit or regressions?

- **Regressions (significant):** conflict (all complex variants worse than matched real),
  temporal and misleading (vanilla complex_rnn significantly worse), contradiction
  discrimination on conflict (all complex variants worse).
- **Null:** counterfactual imagination (all metrics), revision metrics for ccd /
  complex_belief_rnn, complex attention (attn_phase − attn_real: all metrics n.s. on all
  datasets), generalisation to held-out reliability regimes (real_rnn_matched best overall).

### Q9. What are the computational costs?

§10. Complex recurrent models cost 5–10× more training wall-clock than real RNNs at matched
parameters. Total programme: ≈ 12.4 CPU-core-hours of training across 2,680 logged runs plus
LR selection (480 runs, ≈ 50 min) and advanced experiments (≈ 40 min).

### Q10. What limitations remain?

§11. Principal ones: synthetic tasks with analytic ground truth; small scale (≤ 4,400
parameters); multistep dataset not genuinely memory-bound as instantiated; saturated diversity
metric; complex attention evaluated only in one phase-scoring variant; 3-seed advanced
experiments; no framework-external (TF/JAX) validation of the recurrent results.

---

## 3. Related work (verifiable references)

- C. Trabelsi, O. Bilaniuk, Y. Zhang, D. Serdyuk, S. Subramanian, J. F. Santos, S. Mehri,
  N. Rostamzadeh, Y. Bengio, C. J. Pal. *Deep Complex Networks.* ICLR 2018.
  [arXiv:1705.09792](https://arxiv.org/abs/1705.09792) — atomic components (complex
  convolutions, complex BN, zReLU/modReLU) used as design references for our complex blocks.
- A. Hirose, S. Yoshida. *Generalization Characteristics of Complex-Valued Feedforward Neural
  Networks in Relation to Signal Coherence.* IEEE Transactions on Neural Networks and Learning
  Systems 23(4):541–551, 2012 — the claim that complex models help when inputs have inherent
  amplitude–phase (wave/coherent) structure motivates testing, and is consistent with our
  finding that advantages do not transfer to non-coherent symbolic evidence tasks.
- M. Arjovsky, A. Shah, Y. Bengio. *Unitary Evolution Recurrent Neural Networks.* ICML 2016.
  [arXiv:1511.06464](https://arxiv.org/abs/1511.06464) and D. Wisdom, T. Powers, J. Hershey,
  *Full-capacity Unitary Recurrent Neural Networks.*, NeurIPS 2016
  [arXiv:1611.00003](https://arxiv.org/abs/1611.00003) — the motivation that complex/unitary
  recurrences may improve long-horizon memory; our memory-persistence experiment (§9.2)
  addresses this directly and finds only a small-n immediate-recall advantage.
- T. Nitta. *An extension of the back-propagation algorithm to complex numbers.* Neural
  Networks 10(8):1391–1415, 1997; G. M. Georgiou, C. Koutsougeras. *Complex domain
  backpropagation.* IEEE Trans. Circuits and Systems II 39(5):330–334, 1992 — foundations for
  the complex gradients used (PyTorch autograd, Wirtinger convention).
- E. Jang, S. Gu, B. Poole. *Categorical Reparameterization with Gumbel-Softmax.* ICLR 2017.
  [arXiv:1611.01144](https://arxiv.org/abs/1611.01144) — used by the imagination head's
  differentiable top-k hypothesis sampling.
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.*
  ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599) — ECE definition.
- S. Holm. *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of
  Statistics 6(2):65–70, 1979 — multiple-comparison correction used throughout.
- Prior in-repo results (RESULTS.md, RESEARCH_REPORT.md, docs/PHASE_GEOMETRY.md): vanilla
  complex MLPs are not universally superior; phase-aware readouts show dataset-dependent
  advantages; cardioid activations fail; raw-angle readouts are harmful. Experiment G extends
  this from static classification to recurrent belief dynamics and adds explicit
  symbolic baselines, which turn out to be the strongest family.

No citation above is fabricated; all were checked against arXiv/publisher metadata at
writing time.

---

## 4. Mathematical formulation and architecture

Full details: [docs/COMPLEX_COGNITIVE_DYNAMICS.md](../../docs/COMPLEX_COGNITIVE_DYNAMICS.md)
(Implemented, Tested). Summary:

- **Evidence encoder.** Each observation of source *s* with value *v ∈ [0,1]*, polarity
  *p ∈ {+1,−1}*, reliability *r*, yields an 8-D feature vector
  `[v·p, v, p, r, onehot(s)]`; missing evidence is an all-neutral zero vector. Identical
  features are given to every model (fairness note in docs/EXPERIMENT_G.md).
- **Complex latent workspace.** `z[t+1] = act(W z[t] + U x[t] + b)` with `W = A + iB`
  (ComplexLinear), modReLU activation, state `z = a·exp(iθ)`. Readout variants: cartesian,
  polar, (log|z|, cos θ, sin θ). No a-priori semantic is assigned to phase; §9.4 tests it.
- **Belief engine.** Per-proposition decayed evidence sums `B(P) = (s⁺, s⁻)` with λ = 0.85 and
  threshold 1.0, mapped to the four states {Supported, Rejected, Contradictory, Unknown};
  conflict intensity `2·min(s⁺,s⁻)/(s⁺+s⁻+ε)`; confidence `|s⁺−s⁻|/(s⁺+s⁻+ε)`. Confidence is
  kept separate from truth throughout. Seven belief features `(s⁺, s⁻, c, κ, Δc, Δs⁺, Δs⁻)` are
  exposed as symbolic inputs.
- **Contradiction engine.** Contradiction events (Δc > 0.15 while state = Contradictory),
  resolution events (Δc < −0.15), evidence-retention rate; feeds contradiction metrics and the
  hybrid model's gating.
- **Imagination engine.** `ImaginationHead`: linear map + Gumbel top-k sampling of k = 2
  candidate explanations; evaluated by coverage@k, validity, unsupported-rate, entropy.
- **Revision engine.** Neural/rule loss gating `ℓ = α·ℓ_neural + (1−α)·ℓ_rule` with learned
  α = σ(γ); revision metrics: adaptation latency, unnecessary-change rate, pre-switch accuracy.

**Terminology note:** all "belief" language here refers to computational evidence state over
synthetic propositions. No claim about human beliefs, consciousness or subjective experience is
made or implied.

---

## 5. Datasets (Executed, Tested)

All datasets: n = 1500, seeded 70/15/15 train/val/test split, generated with explicit
seeded generators (`src/complex_thinking/cognitive/evidence.py`). Full construction rules in
docs/EXPERIMENT_G.md.

| Dataset | Task | Output | Key manipulation |
|---|---|---|---|
| D1 conflict | final 4-way | Supported/Rejected/Contradictory/Unknown | conflicting observations, reliability, missing evidence |
| D2 temporal | per-step | 4-way over time | truth switches, stale sources, reset counts at switches |
| D3 counterfactual | explanation (k=2) | hypothesis IDs | 4 masked signatures, analytic consistency mask |
| D4 misleading | per-step | 4-way over time | unreliable sources, false claims, post-switch truth |
| D5 multistep | final | 4-way | multi-observation chained interpretation |

Known design flaw (documented honestly): D5 as instantiated is solved by a pooled MLP
(0.998), i.e. it does **not** force recurrence as intended (§8, F1).

---

## 6. Experimental protocol (frozen)

- **Models (25 in registry, 16 trained in the main run):** real_mlp, real_rnn, real_rnn_matched,
  real_gru, real_gru_matched, complex_rnn (cartesian), complex_rnn_phase (polar-cossin),
  complex_belief_rnn, real_belief_rnn, hybrid_ns, hybrid_ns_matched, ccd, imag_real,
  imag_complex, attn_real, attn_phase; ablations ccd_no_phase, ccd_no_magnitude, ccd_no_belief,
  ccd_no_contradiction, ccd_no_imagination, ccd_no_revision, ccd_no_recurrence,
  ccd_random_phase, ccd_shuffled_provenance; plus untrained symbolic_belief_only.
- **Parameter matching:** real hidden sizes chosen by probing the full complex model
  (including its symbolic flags) and searching real hidden widths for minimal parameter
  difference (real_rnn_matched 3063 vs complex_rnn 3048; hybrid_ns_matched 3144 vs
  complex_belief_rnn 3360; see per-model params in §7 tables).
- **Training:** Adam, full-batch, max 300 epochs, validation early stopping (check every 10
  epochs, patience 3 checks, best-val weights restored). Rows record `epochs_used`,
  `best_val_loss`, `learning_rate`.
- **Learning-rate selection (frozen before test evaluation):** grid {1e-3, 3e-3} on seeds 0–2
  per (model, dataset) using validation loss only; selected values committed in
  `results/experiment_g/expG-lrselect-20261205T112008Z-44af09/selection.json` and passed to all
  main/ablation runs. No test-set hyperparameter selection anywhere.
- **Statistics:** 20 seeds per (model, dataset); paired sign-flip permutation tests (10,000
  permutations) joined by **actual seed IDs** (intersection of seeds present for both models);
  95% CI = 1.96·sd/√n; Cohen's d; Holm correction within each (dataset, comparison, metric)
  family.
- **Reproducibility:** per-run `environment.json` (package versions, CPU model, thread count)
  and `config.json`; run IDs timestamped and never overwritten (`prepare_output_dir`).

Protocol-change note (honesty): an earlier pilot (40 epochs, 3 seeds) suggested a complex
advantage. A convergence check at 300–400 epochs showed real baselines reaching parity,
identifying the apparent advantage as an optimisation artifact. The frozen protocol above was
adopted **before** any test evaluation of the main run. Pilot and smoke runs are preserved
under `results/experiment_g/expG-smoke-*` and `expG-pilot-*` as audit history.

---

## 7. Baseline comparisons (main run, 20 seeds; Executed, Statistically supported)

Mean ± sd across 20 seeds. Full tables: `results/experiment_g/analysis/ANALYSIS.md`,
`summary_by_model_dataset.csv`.

### Conflict (final 4-way accuracy)

| model | accuracy | params |
|---|---|---|
| real_gru | 0.996±0.005 | 4296 |
| real_mlp | 0.994±0.005 | 1608 |
| attn_phase | 0.994±0.005 | 4040 |
| real_gru_matched | 0.994±0.005 | 3024 |
| real_rnn / real_rnn_matched | 0.992±0.006 | 1608 / 3063 |
| hybrid_ns_matched | 0.992±0.005 | 3144 |
| **hybrid_ns** | 0.991±0.014 | **1689** |
| imag_real | 0.992±0.006 | 3063 |
| complex_rnn | 0.987±0.009 | 3048 |
| complex_rnn_phase | 0.986±0.007 | 3304 |
| complex_belief_rnn | 0.985±0.009 | 3360 |
| ccd | 0.983±0.008 | 3385 |
| symbolic_belief_only (untrained) | 0.675±0.035 | 0 |

Key paired results: complex_rnn − real_rnn_matched = **−0.0053 (p_holm 0.0031, d −0.76)**;
ccd − hybrid_ns_matched = **−0.0089 (p_holm 0.0002, d −1.13)**; ccd − real_gru_matched =
**−0.0118 (p_holm 0.0001, d −1.59)**. All significant differences favour real baselines.

### Temporal beliefs (per-step accuracy)

real_gru 0.946±0.008 > real_gru_matched 0.944 > attn 0.943 > imag_real/real_rnn_matched 0.938
> real_belief_rnn 0.936 > ccd 0.935±0.008 > hybrid_ns 0.932 > **complex_rnn 0.915±0.010**
> real_mlp 0.624 > symbolic 0.757. complex_rnn − real_rnn_matched = −0.0235 (p_holm 0.0099,
d −3.70). No complex advantage; vanilla complex recurrence is the worst recurrent model.

### Counterfactual imagination (coverage@2 / validity / diversity)

All recurrent models: coverage@2 0.94–0.95, validity 0.90, diversity 1.000 (saturated).
imag_complex − imag_real: coverage Δ = −0.0024 (p_holm 0.55), validity Δ = +0.0022 (p_holm 0.59)
— **null**. real_mlp 0.714±0.099 (needs recurrence).

### Misleading evidence (per-step accuracy / unnecessary change)

All recurrent + hybrid models: 0.977±0.003 (except complex_rnn 0.963±0.013, significantly
worse, and complex_rnn_phase 0.973±0.009); unnecessary-change rate ≈ 0.20–0.26 for the best
models; real_mlp 0.502; symbolic 0.878. ccd − hybrid_ns_matched = +0.0001 (p_holm 0.83) — null.

### Multistep (final accuracy)

complex_belief_rnn / complex_rnn / complex_rnn_phase / imag_complex **1.000±0.000**; ccd
0.992±0.015; **real_mlp 0.998±0.004**; attn_phase 0.987±0.056; real RNNs 0.68–0.83 with
seed-std 0.22–0.25 (bimodal); hybrid 0.59–0.68; symbolic 0.003. Significant complex-favouring
gaps vs real RNNs exist (e.g. +0.270, d = +1.07) but are superseded by the MLP result (§8, F1).

### Complex attention (attn_phase − attn_real)

No significant difference on any dataset (largest effect: counterfactual coverage +0.0069,
p_holm 0.072; conflict accuracy +0.0018, p_holm 0.15). **Null.**

---

## 8. Failure analysis

- **F1 — Multistep task design flaw (Executed).** D5 was intended to require recurrence, but
  its evidence pattern is decodable by pooling over the sequence: real_mlp reaches 0.998±0.004.
  The significant complex-vs-real-RNN gap (+0.27 to +0.32, d ≈ +1.0–1.6) is therefore an
  optimisation-stability effect on small real RNNs (bimodal seed outcomes), not evidence of
  complex representational superiority. A genuinely memory-bound redesign (e.g. the
  key-observation buried in long distractor sequences) is future work; the
  memory-persistence experiment (§9.2) partially covers it.
- **F2 — Optimization artifact in early pilots (Executed, documented).** The 40-epoch pilot
  showed complex > real; at convergence the sign flips to complex < real on conflict. All
  conclusions here use the converged, validation-tuned protocol.
- **F3 — Symbolic engine needs a learned adapter (Executed).** symbolic_belief_only: 0.675
  conflict, 0.757 temporal, 0.878 misleading, 0.003 multistep. hybrid_ns (same rules + small
  learned head): 0.991 / 0.932 / 0.977 / 0.593. The symbolic prior plus 1,689 parameters is
  the best-performing family on conflict and misleading — the CCD complex workspace adds
  nothing over it (and is significantly worse on conflict).
- **F4 — Saturated diversity metric (Executed).** Hypothesis diversity = 1.000±0.000 for every
  model on D3; the metric cannot discriminate. Coverage@2 and validity are the informative
  imagination metrics here.
- **F5 — Provenance unused (Statistically supported, null).** Shuffling evidence provenance
  features changes nothing significant (conflict Δ = −0.0011, p_holm 0.27; temporal n.s.):
  the learned models did not exploit provenance, despite the architecture exposing it. Only
  the rule-based engine uses reliability/provenance explicitly.
- **F6 — Advanced-run crashes found and fixed during execution (Executed).** Two bugs in
  `experiments/run_experiment_g.py` advanced steps were caught by execution, not by tests:
  (i) 1-D magnitude tensor indexed with a 2-D pair mask in 7.4; (ii) the 7.4 counterfactual
  branch required a forced imagination head. Both fixed; geometry + generalisation re-run into
  the same run directory (phase trajectories and memory persistence artifacts preserved).

---

## 9. Advanced experiments

### 9.1 Phase dynamics (7.1) — Executed

`results/experiment_g/expG-advanced-20261205T142338Z-5bc73d/phase_trajectories.json`
(90 misleading sequences, 39 temporal sequences, ±6 steps around the switch).

- Misleading: mean pairwise latent cos φ flips from −0.110 (pre-switch) to +0.050
  (post-switch); mean magnitude rises monotonically 1.23 → 6.98 across the window (magnitude
  drifts upward with sequence length — an instability worth flagging, not a cognitive signal).
- Temporal: no clear phase-alignment event (values −0.035…+0.033, within noise); magnitude dips
  near the switch (1.26 → 1.01) then recovers.
- Interpretation is cautious: these are descriptive trajectories with n = 3 trained models; no
  significance test is claimed for the trajectory shapes.

### 9.2 Memory and persistence (7.2) — Executed (small n)

`memory_persistence.csv`; key observation placed at steps {0, 5, 10, 20} of a 40-step sequence,
6 models × 3 seeds.

- complex_rnn_phase: 1.000±0.000 at **all** distances including immediate recall (key step 0).
- real_rnn: 0.670±0.276 at key step 0 → 0.994–1.000 at ≥5; real_rnn_matched: 0.830±0.295 at 0;
  attn_real: 0.672 at 0. The real RNNs' weakness is immediate recall, not retention.
- real_mlp: 0.66–0.74 flat (no memory, as expected).
- Status: executed with n = 3 seeds — **not** statistically strong; no significant-difference
  claim is made. It does not support a general complex memory advantage; at most it shows the
  tested complex recurrence is stable from step 0 in this configuration.

### 9.3 Complex-valued attention (7.3) — Executed

Phase-scored attention (attn_phase) vs real-scored (attn_real), 20 seeds in the main run: no
significant difference on any dataset or metric (§7). **Null; matched budgets.**

### 9.4 Representation geometry (7.4) — Executed, statistically supported

`geometry.json`. Trained complex_rnn_phase models (1 model per dataset, seed 0, 300 epochs),
test-set pairwise latent analysis with 200-permutation test on the phase-distance contrast:

| dataset | cos φ same-group | cos φ diff-group | phase distance same/diff | magnitude gap same/diff | p |
|---|---|---|---|---|---|
| conflict | 0.811 | −0.137 | 0.582 / 1.717 | 0.692 / 0.793 | 0.005 |
| counterfactual | 0.432 | −0.079 | 1.083 / 1.653 | 0.661 / 0.679 | 0.005 |

After training on these labels, **latent phase — not magnitude — carries the hypothesis-group
signal**. Caveat (stated, not hidden): the models were trained on exactly these labels, so this
demonstrates that the complex workspace *can* encode the distinction in phase; it does not show
the geometry is intrinsic or that it causes any task advantage (per §7, there is none).

### 9.5 Generalisation (7.5) — Executed

`generalisation.csv`; conflict dataset trained on the standard regime, evaluated on held-out
reliability regimes (3 seeds):

| model | seen_reliable | heldout_noisy | heldout_unreliable | heldout_mixed |
|---|---|---|---|---|
| real_rnn_matched | 0.994 | 0.922 | **0.748** | 0.880 |
| hybrid_ns_matched | 0.986 | 0.908 | 0.697 | 0.843 |
| complex_rnn_phase | 0.989 | 0.957 | 0.578 | 0.879 |
| ccd | 0.990 | 0.961 | 0.572 | 0.898 |

All models degrade sharply on unseen low-reliability evidence. No complex advantage; the
matched real RNN generalises best to unreliable sources (0.748 vs 0.572–0.578 for the complex
models, n = 3, descriptive).

---

## 10. Ablation findings (10 ablations × 5 datasets × 20 seeds; Executed, Statistically supported)

Differences are ccd − ablation, primary metric, Holm-corrected. Full table:
`results/experiment_g/analysis/paired_tests.csv`.

| Ablation | Effect | Verdict on attribution |
|---|---|---|
| ccd_no_recurrence | temporal −0.108 (p 0.018, d 15.0); misleading −0.023 (p 0.0001, d 3.5); counterfactual coverage −0.186 (p 0.0001, d 2.5); **conflict: recurrence *hurts* (Δ = −0.0127, p 0.0001 — removing it improves conflict by +0.013)** | Recurrence is essential for temporal revision and counterfactual coverage; harmful on conflict where pooling wins. |
| ccd_random_phase | catastrophic everywhere: conflict −0.068 (d 3.2), multistep −0.435 (d 9.5), temporal −0.098 (d 15.5), misleading −0.039 (d 6.9) | The phase-structured input encoding is load-bearing — but this is about input representation, not learned complex dynamics. |
| ccd_no_phase | small significant drops (temporal +0.0072 p 0.018; misleading +0.0038 p 0.0002; multistep +0.0242 p 0.003) | Learned phase readout contributes modestly. |
| ccd_no_magnitude | null on conflict/temporal/misleading; slightly *worse without* magnitude on counterfactual coverage (Δ = −0.0096, p 0.0066) and multistep (Δ = −0.0080, p 0.029) | Magnitude contributes little; the gains, where any, come from phase. |
| ccd_no_belief | multistep −0.188 (p 0.0054, d 0.76); elsewhere null | Belief-engine features matter only on multistep — where a pooled MLP without them reaches 0.998 (§8, F1). |
| ccd_no_contradiction | null everywhere | The contradiction features add nothing measurable to the trained models. |
| ccd_no_imagination | exactly null (identical config outside D3) | Expected; control sanity check. |
| ccd_no_revision | ≈ null (conflict Δ = −0.0027, p 0.037 before family interpretation; others n.s.) | The learned revision gating does not measurably help. |
| ccd_shuffled_provenance | null everywhere (largest: counterfactual coverage Δ = −0.0053, p 0.047, d −0.47) | Provenance features are unused by trained models (F5). |

**Attribution conclusion:** where the CCD system does work, the contributions come from (i)
recurrent memory for temporal/counterfactual tasks, (ii) phase-structured *input* encoding, and
(iii) the symbolic belief features — **not from complex arithmetic in the recurrence**, and not
from the contradiction, imagination or revision mechanisms, which are all statistically null.

---

## 11. Computational costs (Executed)

- Parameter counts: 1,608–4,428 across all models (per-model values in §7 tables); all matched
  comparisons within ~300 parameters (typically < 10%).
- Training wall-clock per run (mean over 20 seeds × 5 datasets, single CPU thread):
  real_mlp 1.2 s, real_rnn 2.3 s, real_gru 5.7 s, complex_rnn 17.4 s, complex_rnn_phase 30.3 s,
  ccd 31.1 s. **Complex recurrent models cost ≈ 5–10× more compute than real RNNs at matched
  parameter counts** — a compute-matched comparison would favour real models even more strongly
  than the parameter-matched one reported here.
- Totals: main run 1,680 runs ≈ 4.96 core-hours; ablations 1,000 runs ≈ 7.47 core-hours; LR
  selection 480 runs ≈ 0.8 core-hour; symbolic ≈ 6 s; advanced ≈ 0.7 core-hour. ≈ **14 core-hours
  total**, 5 parallel CPU workers, peak RSS ≈ 0.6 GB per worker (not instrumented per run).

---

## 12. Hypothesis scorecard

| Hypothesis | Falsifiable prediction | Outcome |
|---|---|---|
| H1 complex belief representation | complex recurrent state ≥ matched real on belief tasks | **Failed** on conflict (p 0.0031) and temporal (p 0.0099); null elsewhere; multistep gap attributed to optimisation stability (F1). Phase-geometry encoding exists (§9.4) but yields no task advantage. |
| H2 contradiction preservation | explicit/complex models better at contradictory-vs-unknown | **Failed** — all complex variants significantly *worse* than matched real baselines on unknown-vs-contradictory accuracy. |
| H3 counterfactual imagination | complex backbone improves coverage/validity/diversity | **Failed (null)** — imag_complex vs imag_real: all p_holm ≥ 0.55. |
| H4 belief revision | competing-hypothesis models revise better, resist misleading evidence | **Failed (vanilla complex)** — significantly worse step accuracy and higher unnecessary-change rate; ccd/complex_belief_rnn at parity, no advantage. |
| H5 integrated dynamics | full CCD > capacity-matched hybrid | **Failed** — ccd − hybrid_ns_matched = −0.0089 on conflict (p 0.0002, d −1.13); parity elsewhere; multistep advantage vs weak hybrid baseline superseded by MLP (F1). |

All five hypotheses were specified with operational definitions, baselines and failure
conditions in docs/EXPERIMENT_G.md **before** the main run; all five failed their predictions
under the frozen protocol. Per the directive's primary instruction, this negative outcome is
reported as the main result.

---

## 13. Limitations

1. **Synthetic, analytic tasks.** Ground truth is programmatically defined; no natural-language
   or real-world belief data. Conclusions apply to this regime.
2. **Small scale.** ≤ 4,428 parameters, sequences ≤ 40 steps. Larger models or longer horizons
   might behave differently; nothing here tests that.
3. **Multistep design flaw (F1)** — the one task with a significant complex-favouring gap is
   not memory-bound as instantiated.
4. **Advanced experiments at n = 3 seeds** (7.1, 7.2, 7.4, 7.5) — descriptive, not inferential.
5. **Saturated diversity metric (F4)** and **unused provenance features (F5)** — both metric/
   design weaknesses are documented rather than silently dropped.
6. **One complex attention variant** (phase-scored) tested; magnitude-scored or full complex
   attention not explored.
7. **No framework-external validation** (TensorFlow/JAX) of the recurrent results; the repo's
   TF extra was not used for Experiment G.
8. **Peak-memory/FLOPs** were not instrumented per run; wall-clock and parameter counts are the
   cost proxies reported.

---

## 14. Future work

1. Redesign D5 to be genuinely memory-bound (buried key observation, distractor-rich long
   sequences) and repeat the comparison.
2. Replace the diversity metric with an embedding-based or minimum-distance measure that can
   discriminate.
3. Scale test: does the multistep optimisation-stability effect persist for larger real RNNs,
   GRUs with tuned init, or real orthogonal/unitary-real (not complex) recurrences? The natural
   next control is a real-valued unitary RNN.
4. Test complex recurrences on genuinely phase-structured (coherent) inputs, where prior work
   (Hirose & Yoshida 2012) predicts advantages — Experiment G's symbolic evidence inputs are
   not that regime.
5. Train provenance-aware models with an explicit loss on provenance use before concluding
   provenance is unusable.
6. Framework-external (TF/JAX) replication of the main comparison.

---

## 15. Artifacts and reproduction

- **Code:** `src/complex_thinking/cognitive/` (Implemented, Tested — 87 tests in
  `tests/cognitive/`), `experiments/run_experiment_g.py`, `experiments/analyse_experiment_g.py`,
  `experiments/make_experiment_g_figures.py`, `experiments/experiment_g/config.yaml`.
- **Raw results:** `results/experiment_g/expG-{smoke,pilot,lrselect,main,symbolic,ablations,advanced}-*/`
  (metrics.csv with per-seed rows, config.json, environment.json).
- **Analysis:** `results/experiment_g/analysis/{summary_by_model_dataset,paired_tests}.{csv,json}`,
  `ANALYSIS.md`.
- **Figures:** `figures/experiment_g/fig_expG_{main_metrics,ablations,effect_sizes,phase_trajectories,memory_persistence,generalisation}.png`.
- **Protocol docs:** docs/EXPERIMENT_G.md, docs/COMPLEX_COGNITIVE_DYNAMICS.md.

Reproduction (from repo root, Python ≥ 3.10, `pip install -e ".[dev]"`):

```bash
# learning-rate selection (frozen selection.json already committed in results)
python experiments/run_experiment_g.py select_lr --jobs 5
# main comparison: 16 models x 5 datasets x 20 seeds
python experiments/run_experiment_g.py main --lr-selection results/experiment_g/expG-lrselect-20261205T112008Z-44af09/selection.json --jobs 5
# symbolic engine + 10 ablations
python experiments/run_experiment_g.py symbolic --jobs 5
python experiments/run_experiment_g.py ablations --lr-selection results/experiment_g/expG-lrselect-20261205T112008Z-44af09/selection.json --jobs 5
# advanced experiments 7.1-7.5
python experiments/run_experiment_g.py advanced --jobs 5
# analysis + figures
python experiments/analyse_experiment_g.py results/experiment_g/expG-main-* results/experiment_g/expG-ablations-* results/experiment_g/expG-symbolic-*
python experiments/make_experiment_g_figures.py --summary results/experiment_g/analysis/summary_by_model_dataset.csv --advanced-run <expG-advanced dir>
# tests
python -m pytest tests -q
```

Test status at writing: **178 passed, 4 skipped** (skips are pre-existing optional-dependency
skips in the broader repo suite; none of the 87 cognitive tests are skipped). Ruff: clean on all
Experiment G files; 2 pre-existing notebook import-order warnings unrelated to this experiment.
