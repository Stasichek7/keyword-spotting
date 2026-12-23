"""Depthwise-separable CNN, its training and ONNX export with int8 quantization."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from torch.nn import functional as F

from kws.data import CLASSES, Clips, make_examples
from kws.frontend import N_FRAMES, N_MELS, log_mel


class SeparableBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.body(x)


class DSCNN(nn.Module):
    """Input [batch, frames, mels]; normalisation is part of the network and the export."""

    def __init__(self, channels: int = 64, n_blocks: int = 4, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels, (10, 4), stride=2, padding=(4, 1), bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(SeparableBlock(channels) for _ in range(n_blocks)))
        self.dropout = nn.Dropout(dropout)
        # Average over time only: which mel band is active separates one vowel from another.
        self.classifier = nn.Linear(channels * (N_MELS // 2), len(CLASSES))

    def forward(self, features):
        x = ((features - self.mean) / self.std).unsqueeze(1)
        x = self.blocks(self.stem(x)).mean(dim=2).flatten(1)
        return self.classifier(self.dropout(x))


def mask_features(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """SpecAugment: blank one time stripe and one frequency stripe per clip."""
    n, frames, mels = x.shape
    for size, widest, dim in ((frames, 15, 1), (mels, 6, 2)):
        width = torch.randint(0, widest + 1, (n, 1), generator=generator)
        start = (torch.rand(n, 1, generator=generator) * (size - width)).long()
        steps = torch.arange(size)
        stripe = (steps >= start) & (steps < start + width)
        x = x.masked_fill(stripe.unsqueeze(3 - dim), float(x.mean()))
    return x


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 4e-3
    weight_decay: float = 1e-3
    label_smoothing: float = 0.05
    seed: int = 42


def train(train_clips: Clips, val_clips: Clips, config: TrainConfig, log=print) -> DSCNN:
    """Waveforms are re-augmented every epoch; the best validation epoch is kept."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    val_audio, val_labels = make_examples(val_clips, np.random.default_rng(0), augment=False)
    val_x, val_y = torch.from_numpy(log_mel(val_audio)), torch.from_numpy(val_labels)

    model = DSCNN()
    clean = log_mel(train_clips.audio[:1000])
    model.mean.fill_(float(clean.mean()))
    model.std.fill_(float(clean.std()))
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda epoch: (
            min(1.0, (epoch + 1) / 3) * (1 + math.cos(math.pi * epoch / config.epochs)) / 2
        ),
    )
    best, best_state, started = -1.0, None, time.perf_counter()
    for epoch in range(config.epochs):
        audio, labels = make_examples(train_clips, rng, augment=True)
        x, y = torch.from_numpy(log_mel(audio)), torch.from_numpy(labels)
        model.train()
        total = 0.0
        for batch in torch.randperm(len(y), generator=generator).split(config.batch_size):
            logits = model(mask_features(x[batch], generator))
            loss = F.cross_entropy(logits, y[batch], label_smoothing=config.label_smoothing)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        schedule.step()
        model.eval()
        with torch.inference_mode():
            accuracy = (model(val_x).argmax(1) == val_y).float().mean().item()
        elapsed = time.perf_counter() - started
        log(f"epoch {epoch + 1:2d}  loss {total / len(y):.3f}  val {accuracy:.3f}  {elapsed:.0f}s")
        if accuracy > best:
            best, best_state = accuracy, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def export(model: DSCNN, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(2, N_FRAMES, N_MELS),),
        str(path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_shapes={"features": {0: torch.export.Dim("batch")}},
        dynamo=True,
        external_data=False,
        verbose=False,
    )


class _Calibration(CalibrationDataReader):
    def __init__(self, features: np.ndarray, batch_size: int = 32):
        self.batches = iter(
            features[i : i + batch_size] for i in range(0, len(features), batch_size)
        )

    def get_next(self):
        batch = next(self.batches, None)
        return None if batch is None else {"features": batch}


def quantize(source: Path, target: Path, calibration: np.ndarray) -> None:
    """Static int8 quantization; activation ranges come from the calibration features."""
    prepared = target.with_suffix(".prepared.onnx")
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    try:
        quantize_static(
            str(prepared),
            str(target),
            _Calibration(calibration),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    finally:
        prepared.unlink()
