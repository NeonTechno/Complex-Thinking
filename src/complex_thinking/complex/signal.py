"""Complex signal processing utilities (NumPy/SciPy)."""

import numpy as np

try:
    from scipy.signal import stft
except ImportError:
    stft = None


def analytic_signal(x: np.ndarray) -> np.ndarray:
    """Hilbert-transform analytic signal; falls back to an FFT implementation."""
    x = np.asarray(x)
    n = x.shape[-1]
    spectrum = np.fft.fft(x, axis=-1)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spectrum * h, axis=-1)


def instantaneous_phase(x: np.ndarray) -> np.ndarray:
    return np.angle(analytic_signal(x))


def bandpass_filter_complex(
    x: np.ndarray, low: float, high: float, sample_rate: float = 1.0
) -> np.ndarray:
    """FFT band-pass filter, returning a complex analytic signal."""
    x = np.asarray(x)
    n = x.shape[-1]
    freqs = np.fft.fftfreq(n, d=1.0 / sample_rate)
    mask = (np.abs(freqs) >= low) & (np.abs(freqs) <= high)
    spectrum = np.fft.fft(x, axis=-1) * mask
    return np.fft.ifft(spectrum, axis=-1)


def stft_magnitude_phase(
    x: np.ndarray,
    n_per_segment: int = 64,
    sample_rate: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Time-frequency magnitude and phase of a real signal."""
    if stft is not None:
        _, _, z = stft(x, fs=sample_rate, nperseg=n_per_segment)
        return np.abs(z), np.angle(z)
    x = np.asarray(x)
    hop = n_per_segment // 2
    window = np.hanning(n_per_segment)
    n_frames = 1 + (x.shape[-1] - n_per_segment) // hop
    frames = np.stack(
        [x[i * hop : i * hop + n_per_segment] * window for i in range(max(n_frames, 1))]
    )
    spectrum = np.fft.rfft(frames, axis=-1)
    return np.abs(spectrum), np.angle(spectrum)
