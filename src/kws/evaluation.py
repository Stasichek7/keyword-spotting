"""Clip accuracy and streaming quality of an ONNX model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kws.data import BACKGROUND, CLASSES, KEYWORDS, UNKNOWN, Clips, make_examples, noise
from kws.frontend import CLIP, SAMPLE_RATE, log_mel
from kws.stream import Detection, StreamingDetector


@dataclass(frozen=True)
class Event:
    word: str
    start: float
    end: float


def clip_accuracy(model, clips: Clips) -> dict[str, float]:
    audio, labels = make_examples(clips, np.random.default_rng(0), augment=False)
    predicted = np.concatenate(
        [model(log_mel(audio[i : i + 64])).argmax(1) for i in range(0, len(audio), 64)]
    )
    keyword = labels < UNKNOWN
    return {
        "accuracy": float((predicted == labels).mean()),
        "keywords": float((predicted[keyword] == labels[keyword]).mean()),
        "unknown": float((predicted[labels == UNKNOWN] == UNKNOWN).mean()),
        "background": float((predicted[labels == BACKGROUND] == BACKGROUND).mean()),
    }


def accepted_as_keyword(model, clips: Clips) -> dict[str, float]:
    """For words that are not keywords: how often the model still names a keyword."""
    probabilities = np.concatenate(
        [model(log_mel(clips.audio[i : i + 64])) for i in range(0, len(clips.audio), 64)]
    )
    predicted = probabilities.argmax(1)
    return {
        "any": float((predicted < UNKNOWN).mean()),
        **{
            CLASSES[i]: float((predicted == i).mean())
            for i in range(UNKNOWN)
            if (predicted == i).any()
        },
    }


def make_stream(clips: Clips, seed: int, snr_db: float) -> tuple[np.ndarray, list[Event]]:
    """All clips in random order with gaps of 0.3-1.5 s, under continuous noise.

    Noise is set relative to the median clip level, so quiet speakers get a worse ratio,
    as they would in a room.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips.audio))
    gaps = (rng.uniform(0.3, 1.5, len(order)) * SAMPLE_RATE).astype(int)
    stream = np.zeros(int(gaps.sum()) + len(order) * CLIP + 2 * CLIP, np.float32)
    events, position = [], CLIP
    for index, gap in zip(order, gaps, strict=True):
        stream[position : position + CLIP] = clips.audio[index]
        start = position / SAMPLE_RATE
        events.append(Event(str(clips.words[index]), start, start + 1))
        position += CLIP + int(gap)
    level = np.sqrt(np.median((clips.audio**2).mean(axis=1)) / 10 ** (snr_db / 10))
    n_blocks = len(stream) // CLIP + 1
    background = noise(rng, n_blocks).ravel()[: len(stream)] * level
    return np.clip(stream + background, -1, 1).astype(np.float32), events


def score_stream(
    detections: list[Detection], events: list[Event], seconds: float, tolerance: float = 0.6
) -> dict[str, float]:
    """Match each detection to an event with the same word; the rest are false alarms."""
    targets = [e for e in events if e.word in KEYWORDS]
    matched: set[int] = set()
    false_alarms = 0
    for detection in detections:
        hit = next(
            (
                i
                for i, e in enumerate(targets)
                if i not in matched
                and e.word == detection.keyword
                and e.start <= detection.time <= e.end + tolerance
            ),
            None,
        )
        if hit is None:
            false_alarms += 1
        else:
            matched.add(hit)
    return {
        "detected": len(matched) / len(targets),
        "false_alarms_per_hour": false_alarms / seconds * 3600,
    }


def run_stream(model, audio: np.ndarray, threshold: float) -> list[Detection]:
    detector = StreamingDetector(model, threshold=threshold)
    return [
        detection
        for start in range(0, len(audio), 1600)
        for detection in detector.feed(audio[start : start + 1600])
    ]
