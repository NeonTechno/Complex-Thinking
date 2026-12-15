"""Signal representation utilities for real-world time series (Experiment H4).

The mathematically justified complex representation of a real oscillatory
signal is its short-time Fourier transform (STFT): each time-frequency cell
carries a complex coefficient whose magnitude is the local amplitude of the
frequency component and whose phase is the local phase alignment relative to
the analysis window. Magnitude-only and phase-only models therefore consume
strictly less information than the complex STFT, which is exactly the
ablation structure Experiment H4 requires.

The analytic signal (Hilbert transform) is provided as an alternative
complexification, appropriate for narrowband signals.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.signal import stft

DEFAULT_STFT_NPERSEG = 32
DEFAULT_STFT_HOP = 8


def load_ucr_tsv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a UCR archive TSV (class label in column 0, series thereafter)."""
    raw = np.loadtxt(path, delimiter="\t", ndmin=2)
    labels = raw[:, 0].astype(np.int64)
    labels = labels - labels.min()
    series = raw[:, 1:].astype(np.float32)
    return series, labels


def stft_complex(
    series: np.ndarray,
    nperseg: int = DEFAULT_STFT_NPERSEG,
    hop: int = DEFAULT_STFT_HOP,
) -> np.ndarray:
    """Complex STFT of a batch of real series, shape [batch, freq, time]."""
    _, _, zxx = stft(
        series, nperseg=nperseg, noverlap=nperseg - hop, return_onesided=True, axis=-1
    )
    return zxx


def stft_to_flat_complex(zxx: np.ndarray) -> np.ndarray:
    """Flatten a complex STFT to [batch, 2 * n_cells] as (re, im) per cell.

    The flat layout places the real and imaginary parts of each time-frequency
    cell adjacently, so a model that groups adjacent features into complex
    numbers recovers exactly the original complex coefficients: the
    "domain-informed" pairing is the natural one.
    """
    flat = zxx.reshape(zxx.shape[0], -1)
    out = np.empty((flat.shape[0], flat.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = flat.real
    out[:, 1::2] = flat.imag
    return out


def stft_to_flat_magnitude(zxx: np.ndarray) -> np.ndarray:
    """Flatten a complex STFT to its magnitude only, [batch, n_cells]."""
    return np.abs(zxx).reshape(zxx.shape[0], -1).astype(np.float32)


def stft_to_flat_phase(zxx: np.ndarray) -> np.ndarray:
    """Flatten a complex STFT to phase information (cos, sin) per cell."""
    angle = np.angle(zxx).reshape(zxx.shape[0], -1)
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1).reshape(
        zxx.shape[0], -1
    ).astype(np.float32)


def normalize_train_test(
    x_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Z-normalise each series using training statistics only (no leakage)."""
    mean = x_train.mean()
    std = x_train.std() + 1e-8
    return (x_train - mean) / std, (x_test - mean) / std


def analytic_signal(series: np.ndarray) -> np.ndarray:
    """Complex analytic signal via the Hilbert transform, [batch, time]."""
    from scipy.signal import hilbert

    return hilbert(series, axis=-1)


def analytic_to_flat_complex(z: np.ndarray) -> np.ndarray:
    """Flatten an analytic-signal batch to interleaved (re, im) features."""
    out = np.empty((z.shape[0], z.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = z.real
    out[:, 1::2] = z.imag
    return out


def to_tensors(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
