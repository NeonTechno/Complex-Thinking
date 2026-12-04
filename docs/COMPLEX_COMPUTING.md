# Complex-valued classical computing

This guide covers the `complex_thinking.complex` package: complex-valued
layers, loss functions and signal-processing utilities built on PyTorch
complex tensors and NumPy.

**Scope statement.** Complex arithmetic here is ordinary classical
linear algebra over ℂ. It is *not* quantum computing. The connection to
quantum mechanics is historical and mathematical (amplitudes are complex),
but a complex-valued neural network on a CPU shares nothing operationally
with a quantum computer. See [QUANTUM_MACHINE_LEARNING.md](QUANTUM_MACHINE_LEARNING.md)
for what actually changes in the quantum setting.

## Complex numbers as computation

A complex number z = a + ib carries two real degrees of freedom with a
non-trivial group structure: multiplication by e^{iθ} is an exact rotation,
|z| is rotation-invariant, and arg z lives on a circle. Networks that
separate magnitude and phase can build in these symmetries; networks that
flatten ℂ to ℝ² must learn them. The cost is that ℂ is not an ordered field
— there is no canonical "greater than", so comparisons, losses and
probabilistic readouts must be constructed carefully.

## Layers (`complex/layers.py`)

`ComplexConv1d` / `ComplexConv2d` implement the conjugate-linear product

    Wz = (W_r + iW_i)(x + iy) = (W_r x − W_i y) + i(W_r y + W_i x)

with two real-valued convolution stacks (`real` and `imag`). This is the
standard split-complex parameterisation: identical gradient behaviour to a
holomorphic treatment for these bilinear maps, but usable with any
real-valued optimiser. Verified in `tests/test_complex_computing.py` —
including the hand-checkable case W = 1 + 0.5i applied to 1 + i, which must
produce 0.5 + 1.5i.

## Losses (`complex/losses.py`)

- `complex_mse_loss` — ||p − t||² in ℂ; equivalent to real MSE on stacked components.
- `magnitude_loss` — |‖p‖ − ‖t‖|; rotation-invariant target matching.
- `circular_phase_loss` — phase distance mapped through a trigonometric
  identity so the ±π wrap-around is smooth: it measures sin²(Δθ/2)-type
  disagreement instead of naive |θ₁ − θ₂|, which would treat −π and +π as far apart.
- `phase_aware_loss` — magnitude MSE + phase circular loss; used when both
  components of the representation matter.

## Signal processing (`complex/signal.py`)

The analytic signal x_a(t) = x(t) + i·H[x(t)] (H = Hilbert transform,
implemented exactly via the FFT: zero out negative frequencies, double
positive) turns a real band-limited signal into a complex signal whose
argument is the instantaneous phase and whose modulus is the instantaneous
amplitude. This is the canonical example of phase carrying information that
magnitude-only processing discards — and it is a classical, non-quantum fact.

Provided:

- `analytic_signal(x)` — FFT Hilbert transform.
- `instantaneous_phase(x)` — arg of the analytic signal.
- `bandpass_filter_complex(x, low, high, sample_rate)` — FFT mask filter returning an analytic signal.
- `stft_magnitude_phase(x, ...)` — short-time Fourier magnitude and phase
  (SciPy STFT when available, NumPy fallback otherwise).

Verified numerically: a 10 Hz pure tone yields a constant instantaneous
frequency of 10 Hz, and a 5–20 Hz band-pass extracts a 10 Hz component from
a 10 Hz + 80 Hz mixture (`tests/test_complex_computing.py`).

## Gradient and stability notes

- PyTorch complex tensors propagate gradients through conjugate maps
  correctly for these layers; we still construct the convolution from real
  tensors to keep optimiser behaviour (Adam moment estimates, weight decay)
  real-valued and interpretable.
- `arg` is discontinuous at ±π; every phase use in this repo either unwraps
  first (`np.unwrap`), uses the circular loss above, or feeds cos θ, sin θ
  as separate real features. Raw angles fed directly to a network are known
  to be unstable — this was measured, not assumed (see the research report:
  the raw-angle readout underperformed the (log|z|, cos θ, sin θ) readout).
