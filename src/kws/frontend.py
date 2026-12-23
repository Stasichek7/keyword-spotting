"""Log-mel features in NumPy: the same code feeds training and the streaming detector."""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
WINDOW = 480  # 30 ms
HOP = 160  # 10 ms
N_FFT = 512
N_MELS = 40
CLIP = SAMPLE_RATE  # one second
N_FRAMES = 1 + (CLIP - WINDOW) // HOP
FLOOR = 1e-6

HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)


def mel_filterbank(low_hz: float = 40.0, high_hz: float = 7600.0) -> np.ndarray:
    """Triangular filters [n_mels, n_bins], evenly spaced on the mel scale."""

    def to_mel(hz):
        return 2595 * np.log10(1 + np.asarray(hz) / 700)

    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    edges = to_hz(np.linspace(to_mel(low_hz), to_mel(high_hz), N_MELS + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising, falling = (bins - left) / (centre - left), (right - bins) / (right - centre)
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


MEL = mel_filterbank()


def log_mel(audio: np.ndarray) -> np.ndarray:
    """float audio [..., samples] in [-1, 1] -> [..., frames, n_mels]."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW, axis=-1)[..., ::HOP, :]
    spectrum = np.abs(np.fft.rfft(frames * HANN, N_FFT)) ** 2
    return np.log(spectrum @ MEL.T + FLOOR).astype(np.float32)
