"""Complex-valued signal processing: analytic signal, band-pass, STFT.

Run: python examples/complex_signal.py
"""

import numpy as np

from complex_thinking.complex.signal import (
    analytic_signal,
    bandpass_filter_complex,
    instantaneous_phase,
    stft_magnitude_phase,
)


def main() -> None:
    fs = 512
    t = np.arange(512) / fs
    signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 40 * t)

    analytic = analytic_signal(signal)
    inst_freq = np.diff(np.unwrap(instantaneous_phase(analytic))) / (2 * np.pi / fs)
    print(f"10 Hz component instantaneous frequency (core mean): {inst_freq[20:-20].mean():.3f} Hz")

    filtered = bandpass_filter_complex(signal, low=5, high=20, sample_rate=fs)
    spectrum = np.abs(np.fft.fft(filtered))
    freqs = np.fft.fftfreq(len(filtered), d=1 / fs)
    print(f"5-20 Hz band-pass peak: {abs(freqs[int(np.argmax(spectrum))]):.1f} Hz")

    magnitudes, phases = stft_magnitude_phase(signal, n_per_segment=64, sample_rate=fs)
    print(f"STFT magnitude {magnitudes.shape}, phase {phases.shape}")


if __name__ == "__main__":
    main()
