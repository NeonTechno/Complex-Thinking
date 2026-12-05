# Complex Cognitive Dynamics (CCD) — architecture and mathematics

CCD is the model family introduced for Experiment G. It is a computational
framework for maintaining, contradicting, imagining and revising **hypotheses**
over evidence streams. Nothing in this document claims consciousness, subjective
experience or genuine belief: all states are computational evidence states.

## 1. Evidence encoder

Observation *o_t = (v_t, p_t, r_t, s_t)*: value *v_t ∈ [0, 1]*, polarity
*p_t ∈ {−1, +1}*, reliability *r_t ∈ [0, 1]*, provenance *s_t* (source id).
Encoded per step as an F-dimensional real vector:

```
x_t = [ v_t·p_t , v_t , p_t , r_t , onehot(s_t) ]        F = 4 + n_sources
```

Missing evidence is an explicit all-neutral vector (magnitude 0). The encoder
is deliberately simple; it defines the *same* input interface for every model
so that comparisons isolate the recurrent dynamics, not the encoding.

## 2. Complex latent workspace

With inputs paired into complex numbers
*z^x_t = x_t[2j] + i·x_t[2j+1]*, the complex recurrent cell is

```
z_{t+1} = modReLU( W z_t + U z^x_t + b )          W, U ∈ C^{H×H}, C^{F/2×H}
modReLU(z) = z · max(|z| + b, 0) / (|z| + ε)
```

with `W = A + iB` stored as real parameters (repo convention, `ComplexLinear`).
The magnitude branch of modReLU is *not* saturating, unlike tanh; this is the
architectural property that phase trajectories can exploit. Readouts tested:
`(Re, Im)`, `(log|z|, θ)`, `(log|z|, cos θ, sin θ)`, `log|z|` only
(phase-ablated), `(cos θ, sin θ)` only (magnitude-ablated).

Phase trajectories are recorded as `z_t` over time; 7.1 analyses cos-phase and
magnitude around evidence transitions.

## 3. Belief engine (symbolic)

For each proposition, exponentially decayed reliability-weighted sums:

```
s⁺_t = λ s⁺_{t−1} + Σ_{o_t: p=+} v_t r_t        s⁻_t analogously       λ = 0.85
```

Four-state rule (threshold τ = 1.0):

| s⁺ > τ | s⁻ > τ | state |
|---|---|---|
| yes | no | SUPPORTED |
| no | yes | REJECTED |
| yes | yes | CONTRADICTORY |
| no | no | UNKNOWN |

**Conflict intensity**: `c_t = 2·min(s⁺, s⁻)/(s⁺ + s⁻ + ε)`.
**Confidence** (kept separate from truth):
`κ_t = |s⁺_t − s⁻_t| / (s⁺_t + s⁻_t + ε)`.

Per-step symbolic features appended to the backbone readout for
belief/CCD models: `(s⁺, s⁻, c, κ, Δc, Δs⁺, Δs⁻)`.

## 4. Contradiction engine

Rule-based on the belief streams: a *contradiction event* at t is
`Δc_t > 0.15` while the four-state rule says CONTRADICTORY; a *resolution
event* is `Δc_t < −0.15` while the state leaves CONTRADICTORY. Evaluation is
against ground-truth state labels: precision/recall/F1 for the contradictory
class, unknown-vs-contradictory two-class accuracy, conflict-resolution
accuracy (final step correct after a labelled conflict window).

The engine is *explicitly symbolic* (no learning), so any advantage of neural
models over it measures what learning adds; any failure of the neural models
to beat it measures what the symbolic prior already provides.

## 5. Imagination engine

A linear head maps the workspace features to K logits over candidate
explanation types. Hypothesis sets are drawn by Gumbel top-k sampling without
replacement:

```
π = softmax(h_θ(h_T))        H = topk(π + Gumbel noise, k)
```

Metrics (never assumed, always measured against the analytic consistency mask
C ∈ {0,1}^{N×K}):
- **coverage@k**: true explanation ∈ H;
- **validity**: mean C[n, h] over sampled h (constraint satisfaction);
- **unsupported rate**: 1 − validity;
- **diversity**: fraction of adjacent sampled pairs that differ;
- **hypothesis entropy**: H(π), distribution sharpness;
- **coverage of valid explanations**: |H ∩ C_n| / |C_n|.

Ground truth for generation is the D3 consistency mask computed from observed
evidence — validity is scored externally, not by the model's own confidence.

## 6. Revision engine

Per-step predictions are compared against per-step ground-truth state labels:

- **revision accuracy**: mean per-step accuracy over the whole sequence;
- **pre/post-switch accuracy** (resistance to misleading evidence / adaptation);
- **adaptation latency**: first step after a labelled switch at which the
  prediction matches the label (capped at sequence length);
- **unnecessary-change rate**: prediction flips while the label is constant;
- **conflict-resolution accuracy**: final-step correctness on sequences whose
  label changed after the switch.

In CCD (and hybrid) models the neural logits are gated with the symbolic
four-state logits:

```
ℓ_final = α·ℓ_neural + (1 − α)·ℓ_rule ,     α = σ(γ) learned scalar
```

so belief revision is a measurable, differentiable mixture — and the ablation
`ccd_no_revision` (α = 1) tests whether the gate helps or hurts.

## 7. Provenance, reliability and timestamps

Source identity is a one-hot input; reliability an input scalar; timestamps are
implicit in step order and the decay rate λ. The `ccd_shuffled_provenance`
ablation permutes source one-hots to test whether provenance information is
actually used; D2's stale sources operationalise conflicting timestamps.

## 8. Terminology

- *hypothesis representation*: the (s⁺, s⁻) pair and the workspace state;
- *evidence state*: the full per-step feature bundle;
- *confidence*: κ_t — separation of the two evidence sums, never a claim of
  subjective certainty;
- *belief revision*: an update of the argmax state, not a phenomenological act.
