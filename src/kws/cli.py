"""Command line: train, evaluate, detect."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from kws import data
from kws.frontend import N_FRAMES, N_MELS, log_mel
from kws.stream import OnnxModel, StreamingDetector


def run_train(args) -> None:
    from kws.training import TrainConfig, export, quantize, train

    parts = data.load(data.download(args.data))
    known = (*data.KEYWORDS, data.UNKNOWN_WORD)
    clips = parts["train"].of(*known)
    model = train(clips, parts["val"].of(*known), TrainConfig(epochs=args.epochs, seed=args.seed))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    export(model, args.models / "kws.onnx")
    rng = np.random.default_rng(args.seed)
    audio, _ = data.make_examples(clips, rng, augment=True)
    sample = log_mel(audio[rng.permutation(len(audio))[:512]])
    quantize(args.models / "kws.onnx", args.models / "kws.int8.onnx", sample)


def run_evaluate(args) -> None:
    from kws.evaluation import (
        accepted_as_keyword,
        clip_accuracy,
        make_stream,
        run_stream,
        score_stream,
    )

    parts = data.load(data.download(args.data))
    known = (*data.KEYWORDS, data.UNKNOWN_WORD)
    report: dict = {"clips": {}, "streaming": {}}
    for name in ("kws.onnx", "kws.int8.onnx"):
        path = args.models / name
        model = OnnxModel(path)
        report["clips"][name] = {
            **clip_accuracy(model, parts["test"].of(*known)),
            "unseen_word_as_keyword": accepted_as_keyword(
                model, parts["test"].of(data.UNSEEN_WORD)
            ),
            "kilobytes": path.stat().st_size / 1024,
            "latency_ms": latency(model),
        }
        print(name, json.dumps(report["clips"][name]), flush=True)

    model = OnnxModel(args.models / "kws.int8.onnx")
    thresholds = (0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
    audio, events = make_stream(parts["val"], seed=1, snr_db=args.snr)
    seconds = len(audio) / data.SAMPLE_RATE
    sweep = {t: score_stream(run_stream(model, audio, t), events, seconds) for t in thresholds}
    # The lowest threshold within the false alarm budget detects the most words.
    allowed = [t for t in thresholds if sweep[t]["false_alarms_per_hour"] <= args.max_false_alarms]
    chosen = min(allowed, default=max(thresholds))
    audio, events = make_stream(parts["test"], seed=2, snr_db=args.snr)
    seconds = len(audio) / data.SAMPLE_RATE
    started = time.perf_counter()
    detections = run_stream(model, audio, chosen)
    elapsed = time.perf_counter() - started
    report["streaming"] = {
        "snr_db": args.snr,
        "validation": {str(t): scores for t, scores in sweep.items()},
        "threshold": chosen,
        "test": score_stream(detections, events, seconds),
        "test_minutes": seconds / 60,
        "real_time_factor": elapsed / seconds,
    }
    print(json.dumps(report["streaming"], indent=2))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def latency(model: OnnxModel, runs: int = 500) -> float:
    """Median time of a single-window call in milliseconds."""
    window = np.zeros((1, N_FRAMES, N_MELS), np.float32)
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        model(window)
        times.append(time.perf_counter() - started)
    return float(np.median(times) * 1000)


def run_detect(args) -> None:
    audio = data.read_wav(args.wav)
    # Half a second of silence lets a word at the very end pass through the window.
    audio = np.concatenate([np.zeros(8000, np.float32), audio, np.zeros(8000, np.float32)])
    detector = StreamingDetector(OnnxModel(args.model), threshold=args.threshold)
    for start in range(0, len(audio), 1600):
        for found in detector.feed(audio[start : start + 1600]):
            print(f"{max(0.0, found.time - 0.5):7.2f}s  {found.keyword:5s} {found.score:.2f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kws", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("train", help="train, export to ONNX and quantize")
    command.add_argument("--epochs", type=int, default=30)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=run_train)

    command = commands.add_parser("evaluate", help="clip and streaming metrics on test speakers")
    command.add_argument("--snr", type=float, default=10.0, help="stream noise level in dB")
    command.add_argument("--max-false-alarms", type=float, default=60.0, help="per hour")
    command.add_argument("--report", type=Path, default=Path("reports/metrics.json"))
    command.set_defaults(run=run_evaluate)

    command = commands.add_parser("detect", help="find keywords in a 16 kHz WAV file")
    command.add_argument("wav", type=Path)
    command.add_argument("--model", type=Path, default=Path("models/kws.int8.onnx"))
    command.add_argument("--threshold", type=float, default=0.8)
    command.set_defaults(run=run_detect)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
