# Mathematical foundations of the complex-valued models

This document separates **definitions and proofs** from **experimental observations** (marked *observed*,
with pointers to `results/`). No claims about quantum computing, consciousness or general intelligence are
made or implied.

## 1. Representation of complex numbers

Two equivalent representations are used:

- **Cartesian:** z = a + ib, with a, b ∈ ℝ.
- **Polar:** z = r·e^{iθ}, r = |z| = √(a² + b²), θ = arg z = atan2(b, a).

The maps between them are bijections on ℝ² \ {0}; at the origin the angle is undefined (all implementations
here guard with ε). *Observed:* encoding the two-moons input as e^{i·atan2(x₁,x₀)}·√(x₀²+x₁²) instead of
x₀ + ix₁ produces **bit-identical** results (run `phaseA-*`, models `complex` vs `complex_polar_input`) —
as it must, because both construct the same complex number. Input "polar encoding" is a null transformation;
only operations that treat magnitude and phase *separately* can differ.

## 2. The complex affine layer

A complex linear map W ∈ ℂ^{m×n} with bias b ∈ ℂ^m acts on z = x + iy as

    Wz + b = (W_r x − W_i y + b_r) + i(W_r y + W_i x + b_r')   [correct form]

with W = W_r + iW_i, b = b_r + i·b_i. The audited implementation instead computed

    real ← W_r x − W_i y + (b_r − b_i),   imag ← W_r y + W_i x + (b_r + b_i).

**Analysis.** The induced bias map β: (b_r, b_i) ↦ (b_r − b_i, b_r + b_i) is linear with determinant 2, hence
a bijection composed with a 45° rotation and √2 dilation. Therefore the *function class* was unchanged: every
complex affine map remained representable. What changed was (i) the effective initialisation distribution of
the bias (rotated, doubled variance, correlated components) and (ii) gradient routing (each component of the
true bias receives gradients from both stored parameters). *Observed:* pilot accuracies before the fix
(0.834 complex vs 0.834 real, 10 seeds) and after (0.834 vs 0.840, 20 seeds) are statistically consistent —
the bug was a correctness defect, not a capacity defect.

## 3. Activations

- **modReLU:** f(z) = z · relu(|z| + b) / (|z| + ε). Phase-preserving by construction
  (verified numerically: arg f(z) = arg z within 1e-5). It is *not* holomorphic; gradients are computed by
  PyTorch's Wirtinger convention for the real/imaginary split, which is exact for real-valued loss
  composition.
- **split-ReLU:** ReLU applied to Re and Im independently. Breaks phase structure but is scale-preserving
  per part. *Observed:* best accuracy of the activations tested (0.8465).
- **cardioid (Trabelsi et al. style):** f(z) = e^{iθ}·(1 + cos r)/2. Output magnitude ∈ [0, 1] regardless of
  input scale, so for typical pre-activation magnitudes r ≈ 0 the factor (1 + cos r)/2 ≈ 1 − r²/4 is flat and
  its gradient ∝ sin r ≈ r vanishes. *Observed:* initial gradient norm 0.035 vs 1.916 for modReLU — a
  55× reduction, with final loss 0.68 vs 0.26. This is a concrete instance of the known scale-sensitivity
  failure of bounded complex activations.

## 4. Phase readouts and the topology of S¹

The hidden state after the last complex layer is a vector z ∈ ℂ^w. Readouts tested:

| readout | features | properties |
|---|---|---|
| cartesian | (Re z, Im z) | mixes scale and direction |
| log-polar | (log(1+\|z\|), θ) | θ has a jump discontinuity at ±π |
| cos/sin polar | (log(1+\|z\|), cos θ, sin θ) | continuous, bounded phase part |
| magnitude | log(1+\|z\|) | discards direction |
| phase | (cos θ, sin θ) | discards scale |

θ ∈ (−π, π] is a chart on the circle S¹, which is not homeomorphic to an interval: any real-valued "angle"
feature is discontinuous somewhere. The map θ ↦ (cos θ, sin θ) is the unique (up to rotation) continuous
lifting of S¹ into ℝ². *Observed:* the raw-angle readout trains poorly and with >4× the variance of every
other representation (0.780 ± 0.062), while the cos/sin readout is the best representation overall
(0.867 ± 0.013). The topology predicts exactly this.

## 5. Magnitude/phase decomposition as invariance

Writing the hidden features as (ρ = log|z|, u = (cos θ, sin θ)), the readout separates a *radial* part from a
*directional* part. Additive input noise η ~ N(0, σ²) perturbs both, but for the two-moons geometry the
direction of the hidden state varies less than its magnitude (the class boundary is angular in the complex
plane after the first linear layer). The bounded phase features therefore have lower noise sensitivity.
*Observed (supporting):* phase-only > magnitude-only readout (p=0.0016); advantage largest at low noise
(+6.8pp at σ=0.1) and gone at σ≥0.4. *Observed (contradicting):* under a pure input rescaling ×0.5, the
log-magnitude features shift by log 2 while phase is unchanged, and complex_phase is the *only* model whose
accuracy degrades sharply (0.728 vs 0.824 real) — confirming the readout's scale sensitivity is localised in
its radial component. **Interpretation status:** a mechanistic hypothesis with consistent ablation evidence
across four experiments; not a proof.

## 6. Polar weight parameterisation

Storing W = M ⊙ e^{iΘ} (entrywise magnitude/phase) rather than W_r + iW_i is again a bijection (away from M=0),
so the function class is identical; only the optimisation geometry changes — the gradient of a loss L w.r.t.
the magnitude is Re(∂L/∂W* · e^{iΘ}) and w.r.t. the phase is −Im(∂L/∂W* · W), i.e. phase gradients scale with
|W|, making small weights rotationally "frozen". *Observed:* essentially identical accuracy (0.8370 vs 0.8350)
with ≈40% smaller gradient norms; no benefit at this scale.

## 7. Gradient flow and stability

Because all parameters are stored as real tensors and complex outputs are constructed with
`torch.complex`, PyTorch autograd differentiates through the real/imaginary split; the effective update is
Wirtinger-conjugate gradient descent on the real-valued loss. *Observed:* across 40 tracked runs (4
parameterisations × 10 seeds × 100 epochs) there were zero non-finite gradients, gradient norms decayed
monotonically in aggregate (1.9 → 0.03), and ModReLU's ε-guard prevented division blow-up near zero
(gradient at |z| = 1e-10 measured finite and small).

## 8. What complex structure can and cannot add

With real-valued inputs grouped as pairs (x_{2j}, x_{2j+1}) ↦ z_j, a complex linear layer is a real linear
map with a specific 2×2 block structure [[W_r, −W_i], [W_i, W_r]] acting on stacked coordinates. This block
structure commutes with the "complex scalar multiplication" algebra but is a *strict subset* of general real
linear maps of the same size. Complex-valued networks therefore cannot represent more than real networks of
matched width; any advantage must come from (a) parameter efficiency of the structured blocks, (b) inductive
bias (e.g. equivariance under rotations in feature-pair planes), or (c) the explicit decomposition of features
into magnitude and phase. The experimental results here support (c) as the only mechanism that produced a
measurable gain.

---

# Part II — Extensions in the unified lab (2024 lab expansion)

The sections above cover the core complex-valued research stack. The lab
expansion added quantum simulation and cross-framework tooling. The
mathematical objects new to this part:

## 10. Parameterised quantum circuits

A PQC acts on n qubits: |ψ(θ)⟩ = U_L(θ_L)⋯U_1(θ_1)|φ(x)⟩, where each
U_j(θ_j) = ∏_k exp(−iθ_{jk}P_k/2) is generated by Pauli operators P_k and
|φ(x)⟩ encodes input x. Because every U_j is unitary, ‖ψ‖ is preserved and
the model cannot scale activations — it can only rotate amplitude in
Hilbert space. Readouts are Born-rule observables ⟨ψ|Z_k|ψ⟩ ∈ [−1, 1].

Contrast with the complex MLP of §2: there, complex weights W freely change
magnitude *and* phase; here the only freedom is the finite set of rotation
angles. A 4-qubit, 2-layer data-re-uploading PQC has 16 variational angles
against ~2,400 real parameters in the complex MLPs — the expressive gap is
structural, which is one reason the hybrid model underperforms on two moons
(*observed*, `results/runs/lab-benchmark`).

## 11. The parameter-shift rule

For U(θ) = exp(−iθP/2) with P² = I, the expectation of any observable A is a
trigonometric polynomial in θ of degree 1, hence

    ∂_θ ⟨A⟩ = [⟨A⟩(θ + π/2) − ⟨A⟩(θ − π/2)] / 2

*exactly* — no finite-difference error. This is the quantum analogue of a
two-point stencil whose error term vanishes because of the harmonic
structure. It is implemented as a `torch.autograd.Function` and validated
against central differences to 1e-5 (test `test_parameter_shift_matches_finite_difference`).
Note the analogy to wavefunction phases: gradients of oscillating
expectations are recovered by shifting the phase by a quarter period.

## 12. Noise channels and stabilizer codes

A depolarising channel with probability p replaces a state by the maximally
mixed state with probability p: E(ρ) = (1−p)ρ + p·I/2ⁿ. For Bell-state
preparation fidelity measured in `quantum/noise.py`, the leading behaviour
is approximately F(p) ≈ (1−p)^k for k circuit locations touched —
*observed* fidelities 1.000, 0.967, 0.846, 0.717 at p = 0, 0.01, 0.05, 0.1.

Repetition-code memory: encode one logical qubit in n physical qubits,
repeatedly measure stabilizers Z_i Z_{i+1}, and decode by majority. The
detection-event rate grows roughly linearly with the physical error rate at
low p (*observed*: 0.019, 0.042, 0.080 at p = 0.005, 0.01, 0.02 for n = 3,
6 rounds) — the code corrects single errors, so logical failure is
second-order in p for distance-3 codes at low physical error rates.

## 13. Discrete Fourier structure of the QFT

The QFT circuit (Hadamards + controlled phase gates CZ**(1/2)^d + output
swaps) realises the same unitary as `cirq.qft` — verified exactly for n = 2, 3.
Mathematically it is the DFT matrix F_{xy} = ω^{xy}/√N, ω = e^{2πi/N},
factorised into O(n²) two-qubit gates. Two practical remarks validated
numerically: (i) omitting the final bit-reversal swaps gives the
"without-reverse" variant (cirq's `without_reverse=True`), still unitary but
with permuted output convention; (ii) Cirq state vectors index qubit_order[0]
as the *most significant* bit, so comparisons against NumPy's DFT require
bit-reversal of the index.
