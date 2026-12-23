import wave

import numpy as np
import pytest

from kws import data
from kws.data import BACKGROUND, UNKNOWN, Clips, add_noise, fit_length, make_examples, noise, shift
from kws.frontend import CLIP, MEL, N_FRAMES, N_MELS, SAMPLE_RATE, log_mel


def tone(hz, seconds=1.0, level=0.3):
    return (
        level * np.sin(2 * np.pi * hz * np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE)
    ).astype(np.float32)


def test_feature_shape_and_batching():
    batch = np.stack([tone(300), tone(3000)])
    features = log_mel(batch)
    assert features.shape == (2, N_FRAMES, N_MELS)
    assert np.allclose(features[1], log_mel(batch[1]))


def test_higher_tones_land_in_higher_bands():
    peaks = [log_mel(tone(hz)).mean(axis=0).argmax() for hz in (200, 800, 2000, 6000)]
    assert peaks == sorted(peaks) and len(set(peaks)) == 4


def test_every_filter_has_weight():
    assert (MEL.sum(axis=1) > 0).all()


def test_silence_is_finite():
    assert np.isfinite(log_mel(np.zeros(CLIP, np.float32))).all()


def test_split_keeps_speakers_together_and_shares_are_close():
    names = [f"{i:08x}_nohash_{j}.wav" for i in range(3000) for j in range(2)]
    splits = np.array([data.speaker_split(n) for n in names])
    assert (splits[::2] == splits[1::2]).all()
    assert (splits == "test").mean() == pytest.approx(0.2, abs=0.03)
    assert (splits == "val").mean() == pytest.approx(0.1, abs=0.03)


def test_noise_is_mixed_at_the_requested_level():
    rng = np.random.default_rng(0)
    clean = np.stack([tone(500, level=0.05)] * 2)
    mixed = add_noise(clean, noise(rng, 2), np.array([0.0, 20.0]))
    power = ((mixed - clean) ** 2).mean(axis=1)
    measured = 10 * np.log10((clean**2).mean(axis=1) / power)
    assert measured == pytest.approx([0, 20], abs=0.1)


def test_shift_and_fit_length():
    row = np.arange(1, 6, dtype=np.float32)[None].repeat(3, axis=0)
    assert shift(row, np.array([2, -2, 0])).tolist() == [
        [0, 0, 1, 2, 3],
        [3, 4, 5, 0, 0],
        [1, 2, 3, 4, 5],
    ]
    assert fit_length(np.arange(5), 3).tolist() == [1, 2, 3]
    assert fit_length(np.array([1, 2]), 5).tolist() == [0, 1, 2, 0, 0]


def test_examples_are_labelled():
    clips = Clips(np.stack([tone(300)] * 20), np.array(["yes", "left"] * 10))
    audio, labels = make_examples(clips, np.random.default_rng(0), augment=True)
    # 20 words, 4 fragments, 2 background clips
    assert audio.shape == (26, CLIP) and audio.dtype == np.float32
    assert np.abs(audio).max() <= 1
    assert labels[:2].tolist() == [0, UNKNOWN]
    assert labels[20:].tolist() == [UNKNOWN] * 4 + [BACKGROUND] * 2
    plain, _ = make_examples(clips, np.random.default_rng(0), augment=False)
    assert np.array_equal(plain[:20], clips.audio)


def test_wav_round_trip(tmp_path):
    path = tmp_path / "a.wav"
    samples = (tone(440, 0.1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(np.repeat(samples, 2).tobytes())
    assert np.allclose(data.read_wav(path), samples / 32768)
