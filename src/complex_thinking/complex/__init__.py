"""Complex-valued computing: signal processing, convolutions, losses and stability tools."""

from complex_thinking.complex.layers import ComplexConv1d, ComplexConv2d
from complex_thinking.complex.losses import (
    circular_phase_loss,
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

__all__ = [
    "ComplexConv1d",
    "ComplexConv2d",
    "analytic_signal",
    "bandpass_filter_complex",
    "circular_phase_loss",
    "complex_mse_loss",
    "instantaneous_phase",
    "magnitude_loss",
    "phase_aware_loss",
    "stft_magnitude_phase",
]
