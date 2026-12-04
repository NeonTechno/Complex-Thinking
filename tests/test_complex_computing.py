"""Tests for complex-valued computing primitives (layers, losses, signal)."""

import numpy as np
import torch

from complex_thinking.complex.layers import ComplexConv1d, ComplexConv2d
from complex_thinking.complex.losses import (
    complex_mse_loss,
    magnitude_loss,
    phase_aware_loss,
)
from complex_thinking.complex.signal import (
    analytic_signal,
    bandpass_filter_complex,
    instantaneous_phase,
    stft_magnitude_phase,
)


def test_analytic_signal_of_pure_tone_has_linear_phase():
    fs = 512
    t = np.arange(512) / fs
    signal = np.sin(2 * np.pi * 10 * t)
    phase = instantaneous_phase(analytic_signal(signal))
    unwrapped = np.unwrap(phase)
    freq = np.diff(unwrapped) / (2 * np.pi / fs)
    core = freq[16:-16]
    assert abs(np.mean(core) - 10.0) < 0.05


def test_analytic_signal_doubles_positive_spectrum():
    t = np.arange(256) / 256
    signal = np.cos(2 * np.pi * 8 * t)
    analytic = analytic_signal(signal)
    spectrum = np.abs(np.fft.fft(analytic))
    positive = spectrum[1:128].sum()
    negative = spectrum[129:].sum()
    assert positive > 100 * negative


def test_bandpass_selects_target_frequency():
    fs = 512
    t = np.arange(512) / fs
    signal = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 80 * t)
    filtered = bandpass_filter_complex(signal, low=5, high=20, sample_rate=fs)
    spectrum = np.abs(np.fft.fft(filtered))
    freqs = np.fft.fftfreq(len(filtered), d=1 / fs)
    peak = abs(freqs[int(np.argmax(spectrum))])
    assert abs(peak - 10.0) < 1.0


def test_stft_shapes_and_phase_range():
    fs = 128
    t = np.arange(256) / fs
    signal = np.sin(2 * np.pi * 16 * t)
    magnitudes, phases = stft_magnitude_phase(signal, n_per_segment=32, sample_rate=fs)
    assert magnitudes.shape == phases.shape
    assert magnitudes.shape[0] > 0
    assert np.all(phases >= -np.pi - 1e-9) and np.all(phases <= np.pi + 1e-9)


def test_complex_conv_shape_and_gradient_flow():
    x = torch.randn(4, 2, 16) + 1j * torch.randn(4, 2, 16)
    conv = ComplexConv1d(2, 4, kernel_size=3, padding=1)
    out = conv(x)
    assert out.shape == (4, 4, 16)
    assert torch.is_complex(out)
    loss = complex_mse_loss(out, torch.zeros_like(out))
    loss.backward()
    grads = [p.grad for p in conv.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_complex_conv2d_linear_expansion_matches_conjugate_algebra():
    conv = ComplexConv2d(1, 1, kernel_size=1)
    with torch.no_grad():
        conv.real.weight.fill_(1.0)
        conv.imag.weight.fill_(0.5)
        conv.real.bias.zero_()
        conv.imag.bias.zero_()
    x = torch.ones(1, 1, 1, 1) + 1j * torch.ones(1, 1, 1, 1)
    out = conv(x)
    centre = out[0, 0, 1, 1]
    assert torch.isclose(centre.real, torch.tensor(0.5))
    assert torch.isclose(centre.imag, torch.tensor(1.5))


def test_complex_losses_are_nonnegative_and_zero_at_identity():
    z = torch.complex(torch.randn(8, 3), torch.randn(8, 3))
    assert complex_mse_loss(z, z) == 0.0
    assert magnitude_loss(z, z) == 0.0
    assert phase_aware_loss(z, z) == 0.0
    z_other = -z
    assert complex_mse_loss(z, z_other) > 0
    assert phase_aware_loss(z, z_other) > 0


def test_complex_losses_support_grad():
    real = torch.randn(4, 2, requires_grad=True)
    imag = torch.randn(4, 2, requires_grad=True)
    z1 = torch.complex(real, imag)
    z2 = torch.complex(torch.randn(4, 2), torch.randn(4, 2))
    loss = phase_aware_loss(z1, z2)
    loss.backward()
    assert real.grad is not None
    assert imag.grad is not None
    assert torch.isfinite(real.grad).all()
