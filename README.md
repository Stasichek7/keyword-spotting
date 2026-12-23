# Streaming keyword spotting

[![tests](https://github.com/Stasichek7/keyword-spotting/actions/workflows/tests.yml/badge.svg)](https://github.com/Stasichek7/keyword-spotting/actions/workflows/tests.yml)

Listens to a continuous audio stream and reports when somebody says *yes, no, stop, go, up* or *down*. The network has 33 thousand parameters, takes 82 KB as int8 ONNX and needs about half a millisecond of CPU time per decision.

```mermaid
flowchart LR
    A[Audio chunks<br/>of any size] --> F[Log-mel frames<br/>computed once]
    F --> R[Ring of the last<br/>second]
    R --> N[Depthwise-separable CNN<br/>every 100 ms]
    N --> S[Average of 3 steps,<br/>threshold, cooldown]
    S --> D[Detection]
```

## Results

All numbers come from speakers the model has never heard.

**Single one-second clips**

| Model | Accuracy | Keywords only | Size | Time per window |
|---|---|---|---|---|
| float32 | 94.8% | 94.2% | 170 KB | 0.45 ms |
| int8 | 94.8% | 94.2% | 82 KB | 0.48 ms |

Quantization halves the file and costs nothing in accuracy. It does not make this small network faster on a desktop CPU.

**Continuous stream**, 49 minutes with a word roughly every two seconds under constant noise

| Noise level (SNR) | Words detected | False alarms per hour |
|---|---|---|
| 20 dB | 81% | 67 |
| 10 dB | 74% | 47 |
| 0 dB | 54% | 59 |

The threshold is picked on validation speakers, with a budget of 60 false alarms per hour. The stream holds about 1,900 words per hour, so 47 false alarms means one for every 40 words spoken. The detector processes audio about 120 times faster than real time on one core.

The gap between 95% on clips and 74% in a stream is the point of this project. A clip has one centred word. A stream has half-words entering and leaving the window, background noise and other words close by.

## What helped in the stream

Training on fragments. The first version only saw whole words, so the end of "stop" triggered "up". I added words pushed half out of the window, labelled "unknown". At 10 dB, detection rose from 67% to 74% with the same false alarm rate, while clip accuracy fell from 95.6% to 94.8%.

## Unknown words

"left" is used to train the "unknown" class. "right" never appears in training, and the model still calls it a keyword 17% of the time, mostly "go". One example of an unknown word is not enough to learn what unknown means. The full Speech Commands dataset, with 35 words, would be the next step.

## Run it

```bash
pip install -e ".[dev]"
kws train                   # downloads 180 MB, then trains and exports
kws evaluate
kws detect recording.wav    # 16 kHz, 16-bit WAV
```

Inference needs only NumPy and ONNX Runtime (`pip install -e .`):

```python
from kws.stream import OnnxModel, StreamingDetector

detector = StreamingDetector(OnnxModel("models/kws.int8.onnx"))
for chunk in microphone:  # float32 in [-1, 1], 16 kHz, any chunk length
    for found in detector.feed(chunk):
        print(found.keyword, found.time, found.score)
```

## Design notes

- **One feature implementation.** Training and streaming call the same NumPy code, which rules out a mismatch between them. Tests check that incremental features equal offline ones and that the chunk size does not change the result.
- **Split by speaker.** A random split would put the same voice in train and test and inflate the score.
- **Frequency position is kept.** The network averages over time but not over mel bands, because the active band is what separates one vowel from another.

## Limitations

- The stream is assembled from recorded clips and synthetic noise. Real rooms add echo, music and overlapping speech.
- Six keywords from one dataset, in English.

## Data

`mini_speech_commands`, a subset of [Speech Commands](https://arxiv.org/abs/1804.03209) by Pete Warden, CC BY 4.0.
