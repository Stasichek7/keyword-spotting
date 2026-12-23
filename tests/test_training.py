import numpy as np
import pytest
import torch

from kws.data import KEYWORDS, UNKNOWN_WORD, Clips
from kws.evaluation import Event, clip_accuracy, make_stream, run_stream, score_stream
from kws.frontend import CLIP, N_FRAMES, N_MELS, SAMPLE_RATE, log_mel
from kws.stream import Detection, OnnxModel
from kws.training import TrainConfig, export, mask_features, quantize, train

PITCH = {word: 250 * 1.7**i for i, word in enumerate((*KEYWORDS, UNKNOWN_WORD))}


def tones(per_word, seed):
    """Stand-in speech: every word is a 0.4 s tone of its own pitch."""
    rng = np.random.default_rng(seed)
    audio, words = [], []
    for word, hz in PITCH.items():
        for _ in range(per_word):
            clip = np.zeros(CLIP, np.float32)
            t = np.arange(6400) / SAMPLE_RATE
            pitch = hz * rng.uniform(0.95, 1.05)
            clip[4800:11200] = 0.3 * np.sin(2 * np.pi * pitch * t)
            audio.append(clip)
            words.append(word)
    return Clips(np.stack(audio), np.array(words))


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    directory = tmp_path_factory.mktemp("models")
    clips = tones(40, 0)
    config = TrainConfig(epochs=8, batch_size=32, lr=1e-2)
    model = train(clips, tones(8, 1), config, log=lambda _: None)
    export(model, directory / "float.onnx")
    quantize(directory / "float.onnx", directory / "int8.onnx", log_mel(clips.audio[::3]))
    return model, directory


def test_onnx_matches_pytorch_for_any_batch_size(models):
    model, directory = models
    features = log_mel(tones(1, 2).audio)
    with torch.inference_mode():
        expected = model(torch.from_numpy(features)).softmax(1).numpy()
    onnx = OnnxModel(directory / "float.onnx")
    assert np.allclose(onnx(features), expected, atol=1e-4)
    assert np.allclose(onnx(features[:1]), expected[:1], atol=1e-4)


def test_int8_is_smaller_and_still_accurate(models):
    directory = models[1]
    sizes = [(directory / n).stat().st_size for n in ("float.onnx", "int8.onnx")]
    assert sizes[1] < sizes[0]
    assert not list(directory.glob("*.prepared.onnx"))
    test = tones(10, 3)
    full = clip_accuracy(OnnxModel(directory / "float.onnx"), test)
    small = clip_accuracy(OnnxModel(directory / "int8.onnx"), test)
    assert full["keywords"] > 0.9
    assert small["keywords"] > full["keywords"] - 0.1


def test_streaming_finds_words_in_noise(models):
    clips = tones(3, 4)
    audio, events = make_stream(clips, seed=0, snr_db=20)
    assert len(events) == len(clips.words)
    found = run_stream(OnnxModel(models[1] / "float.onnx"), audio, 0.6)
    assert score_stream(found, events, len(audio) / SAMPLE_RATE)["detected"] > 0.7


def test_stream_scoring_by_hand():
    events = [Event("yes", 1, 2), Event("no", 4, 5), Event("left", 7, 8)]
    detections = [
        Detection("yes", 1.8, 1.0),  # correct
        Detection("yes", 1.9, 1.0),  # the same event again
        Detection("stop", 4.5, 1.0),  # wrong word
        Detection("no", 5.9, 1.0),  # too late
    ]
    assert score_stream(detections, events, 3600) == {
        "detected": 0.5,
        "false_alarms_per_hour": 3.0,
    }


def test_masking_blanks_stripes_only():
    x = torch.randn(50, N_FRAMES, N_MELS)
    masked = mask_features(x, torch.Generator().manual_seed(0))
    changed = masked != x
    assert 0 < changed.float().mean() < 0.35
    rows, columns = changed.all(dim=2), changed.all(dim=1)
    assert torch.equal(changed, rows[:, :, None] | columns[:, None, :])
