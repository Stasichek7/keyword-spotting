import numpy as np
import pytest

from kws.data import BACKGROUND, CLASSES
from kws.frontend import CLIP, N_FRAMES, N_MELS, SAMPLE_RATE, log_mel
from kws.stream import StreamingDetector


class LoudnessModel:
    """Says "yes" when the middle of the window is loud."""

    def __init__(self):
        self.seen = []

    def __call__(self, features):
        self.seen.append(features[0])
        loud = features[0, N_FRAMES // 2 - 10 : N_FRAMES // 2 + 10].mean() > -5
        out = np.zeros((1, len(CLASSES)), np.float32)
        out[0, 0 if loud else BACKGROUND] = 1
        return out


def stream_with_bursts(times, seconds=8):
    audio = np.zeros(seconds * SAMPLE_RATE, np.float32)
    rng = np.random.default_rng(0)
    for t in times:
        start = int(t * SAMPLE_RATE)
        audio[start : start + 6400] = rng.normal(scale=0.3, size=6400)
    return audio


def run(audio, chunk):
    detector = StreamingDetector(LoudnessModel())
    found = [d for i in range(0, len(audio), chunk) for d in detector.feed(audio[i : i + chunk])]
    return found, detector


def test_each_burst_is_reported_once():
    found, _ = run(stream_with_bursts([2.0, 5.0]), 1600)
    assert [d.keyword for d in found] == ["yes", "yes"]
    assert [d.time for d in found] == pytest.approx([2.8, 5.8], abs=0.5)


@pytest.mark.parametrize("chunk", [100, 777, 16_000])
def test_chunk_size_does_not_matter(chunk):
    audio = stream_with_bursts([2.0, 5.0])
    assert run(audio, chunk)[0] == run(audio, 1600)[0]


def test_incremental_features_equal_offline_features():
    audio = np.random.default_rng(1).normal(scale=0.1, size=2 * SAMPLE_RATE).astype(np.float32)
    _, detector = run(audio, 333)
    first = detector.model.seen[0]
    offline = log_mel(audio)
    assert first.shape == (N_FRAMES, N_MELS)
    start = -N_FRAMES % 10  # the first full window that ends on a step boundary
    assert np.allclose(first, offline[start : start + N_FRAMES], atol=1e-4)


def test_cooldown_and_silence():
    assert run(np.zeros(3 * CLIP, np.float32), 1600)[0] == []
    detector = StreamingDetector(LoudnessModel(), cooldown=100)
    assert len(detector.feed(stream_with_bursts([2.0, 5.0]))) == 1
