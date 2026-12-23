"""Real-time detector: consumes audio chunks of any size and emits detections."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from kws.data import CLASSES, KEYWORDS
from kws.frontend import HOP, N_FRAMES, N_MELS, SAMPLE_RATE, WINDOW, log_mel


@dataclass(frozen=True)
class Detection:
    keyword: str
    time: float  # seconds from the start of the stream, when the detection fired
    score: float


class OnnxModel:
    """Runs one feature window through an ONNX file on a single CPU thread."""

    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, features: np.ndarray) -> np.ndarray:
        """[batch, frames, mels] -> class probabilities."""
        logits = self.session.run(None, {"features": features})[0]
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)


class StreamingDetector:
    """Slides a one-second window over the stream.

    Spectral frames are computed once and kept in a ring, so each step costs only the new
    frames plus one model call. Scores are averaged over the last few steps, and after a
    detection the detector stays silent for ``cooldown`` seconds.
    """

    def __init__(
        self,
        model,
        *,
        threshold: float = 0.8,
        step_frames: int = 10,
        smoothing: int = 3,
        cooldown: float = 0.8,
    ):
        self.model = model
        self.threshold = threshold
        self.step_frames = step_frames
        self.cooldown = cooldown
        self.pending = np.empty(0, dtype=np.float32)
        self.frames: deque[np.ndarray] = deque(maxlen=N_FRAMES)
        self.scores: deque[np.ndarray] = deque(maxlen=smoothing)
        self.n_frames = 0
        self.quiet_until = 0.0

    def feed(self, chunk: np.ndarray) -> list[Detection]:
        """Process float audio in [-1, 1] at 16 kHz."""
        self.pending = np.concatenate([self.pending, np.asarray(chunk, dtype=np.float32)])
        if len(self.pending) < WINDOW:
            return []
        fresh = log_mel(self.pending)
        self.pending = self.pending[len(fresh) * HOP :]
        detections = []
        for frame in fresh:
            self.frames.append(frame)
            self.n_frames += 1
            if len(self.frames) == N_FRAMES and self.n_frames % self.step_frames == 0:
                detection = self._step()
                if detection:
                    detections.append(detection)
        return detections

    def _step(self) -> Detection | None:
        features = np.stack(self.frames).reshape(1, N_FRAMES, N_MELS)
        self.scores.append(self.model(features)[0])
        if len(self.scores) < self.scores.maxlen:
            return None
        now = ((self.n_frames - 1) * HOP + WINDOW) / SAMPLE_RATE
        mean = np.mean(self.scores, axis=0)
        best = int(mean[: len(KEYWORDS)].argmax())
        if now < self.quiet_until or mean[best] < self.threshold:
            return None
        self.quiet_until = now + self.cooldown
        return Detection(CLASSES[best], round(now, 3), float(mean[best]))
