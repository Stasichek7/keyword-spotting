"""Speech Commands subset, split by speaker, with an open-set twist.

Six words are keywords. "left" trains the "unknown" class, while "right" is kept out of
training completely and tests how the model treats a word it has never heard.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kws.frontend import CLIP, SAMPLE_RATE

URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
KEYWORDS = ("yes", "no", "stop", "go", "up", "down")
UNKNOWN_WORD, UNSEEN_WORD = "left", "right"
CLASSES = (*KEYWORDS, "unknown", "background")
UNKNOWN, BACKGROUND = len(KEYWORDS), len(KEYWORDS) + 1


@dataclass(frozen=True)
class Clips:
    audio: np.ndarray  # float32 [n, samples]
    words: np.ndarray  # str [n]

    def of(self, *words: str) -> Clips:
        keep = np.isin(self.words, words)
        return Clips(self.audio[keep], self.words[keep])


def download(directory: Path) -> Path:
    root = directory / "mini_speech_commands"
    if not root.exists():
        with urllib.request.urlopen(URL, timeout=600) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        names = [n for n in archive.namelist() if not n.startswith("__MACOSX")]
        archive.extractall(directory, members=names)
    return root


def speaker_split(filename: str, val_share: float = 0.1, test_share: float = 0.2) -> str:
    """Stable split by speaker id, so no voice is shared between train and test."""
    speaker = filename.split("_nohash_")[0]
    position = int(hashlib.sha1(speaker.encode()).hexdigest(), 16) % 10_000 / 10_000
    if position < test_share:
        return "test"
    return "val" if position < test_share + val_share else "train"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as file:
        if file.getframerate() != SAMPLE_RATE or file.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit audio at {SAMPLE_RATE} Hz")
        channels = file.getnchannels()
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    return samples.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768


def fit_length(audio: np.ndarray, length: int = CLIP) -> np.ndarray:
    """Centre-crop or zero-pad to a fixed length."""
    if len(audio) > length:
        start = (len(audio) - length) // 2
        return audio[start : start + length]
    before = (length - len(audio)) // 2
    return np.pad(audio, (before, length - len(audio) - before))


def load(root: Path) -> dict[str, Clips]:
    parts: dict[str, list] = {"train": [], "val": [], "test": []}
    for word in (*KEYWORDS, UNKNOWN_WORD, UNSEEN_WORD):
        for path in sorted((root / word).glob("*.wav")):
            parts[speaker_split(path.name)].append((fit_length(read_wav(path)), word))
    return {
        name: Clips(np.stack([a for a, _ in rows]), np.array([w for _, w in rows]))
        for name, rows in parts.items()
    }


def noise(rng: np.random.Generator, n: int, samples: int = CLIP) -> np.ndarray:
    """Unit-power coloured noise: spectra fall as 1/f^a with a random a from 0 to 2."""
    freqs = np.fft.rfftfreq(samples, 1 / SAMPLE_RATE)
    slope = rng.uniform(0, 2, (n, 1))
    shape = np.maximum(freqs, 20.0) ** (-slope / 2)
    spectrum = shape * (rng.normal(size=(n, len(freqs))) + 1j * rng.normal(size=(n, len(freqs))))
    out = np.fft.irfft(spectrum, samples)
    return (out / np.sqrt((out**2).mean(axis=1, keepdims=True))).astype(np.float32)


def add_noise(audio: np.ndarray, background: np.ndarray, snr_db: np.ndarray) -> np.ndarray:
    """Mix unit-power noise at the requested signal-to-noise ratio per clip."""
    power = np.maximum((audio**2).mean(axis=-1, keepdims=True), 1e-8)
    scale = np.sqrt(power / 10 ** (np.asarray(snr_db)[..., None] / 10))
    return np.clip(audio + scale * background, -1, 1).astype(np.float32)


def shift(audio: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Delay (positive) or advance clips, filling with silence."""
    out = np.zeros_like(audio)
    for row, offset in enumerate(offsets):
        if offset >= 0:
            out[row, offset:] = audio[row, : audio.shape[1] - offset]
        else:
            out[row, :offset] = audio[row, -offset:]
    return out


def make_examples(
    clips: Clips,
    rng: np.random.Generator,
    *,
    augment: bool,
    background_share: float = 0.12,
    fragment_share: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Waveforms and labels, including synthetic background clips.

    With ``augment`` some words are also added pushed half out of the window and labelled
    "unknown". A sliding window sees such fragments all the time, and without them the
    model happily hears "up" in the end of "stop".
    """
    lookup = {word: index for index, word in enumerate(KEYWORDS)}
    labels = np.array([lookup.get(word, UNKNOWN) for word in clips.words])
    audio = clips.audio
    if augment:
        cut = rng.permutation(len(audio))[: int(len(audio) * fragment_share)]
        distance = rng.integers(8000, 12_001, len(cut)) * rng.choice([-1, 1], len(cut))
        fragments = shift(audio[cut], distance)
        audio = shift(audio, rng.integers(-3200, 3201, len(audio)))
        audio = np.concatenate([audio, fragments])
        labels = np.concatenate([labels, np.full(len(cut), UNKNOWN)])
        audio = audio * rng.uniform(0.5, 1.5, (len(audio), 1)).astype(np.float32)
        noisy = add_noise(audio, noise(rng, len(audio)), rng.uniform(0, 30, len(audio)))
        audio = np.where(rng.random((len(audio), 1)) < 0.8, noisy, audio)
    n_background = int(len(audio) * background_share)
    level = 10 ** rng.uniform(-4, -1, (n_background, 1))
    quiet = np.clip(noise(rng, n_background) * level, -1, 1).astype(np.float32)
    return (
        np.concatenate([audio, quiet]).astype(np.float32),
        np.concatenate([labels, np.full(n_background, BACKGROUND)]),
    )
