# Wren

Wren is a 22k-parameter audio model for always-on recording devices. Once per second it decides whether the last second contains speech that is clear enough to be worth keeping, so that a device feeding an AI memory can drop the silence, noise, music and unintelligible speech before it transmits, stores or transcribes anything.

A voice activity detector asks whether someone is speaking. Wren asks whether the speech is usable, regardless of who is speaking, how far away they are, or whether the voice is live or played back.

Paper: *Wren: A 22k-Parameter Intelligibility Gate for Always-On Wearable Audio on a Microcontroller* ([arXiv:2612.33478](https://arxiv.org/abs/2612.33478)).

## At a glance

| | |
|---|---|
| Model | DS-CNN, width 64, four depthwise-separable blocks, five classes |
| Size | 22,149 parameters, 44.5 KB as int8 TFLite, about 10.6 M multiply-accumulates per inference |
| Input | one second of 16 kHz mono audio as a 49 x 40 log-mel patch |
| Output | silence, noise, music, unclear speech, clear speech; the score is the clear-speech probability |
| Rule used in the paper | keep a second when the score is at least 0.5, plus the five seconds before and after it |
| On an ESP32-S3 | about 0.16 s of processing per second of audio, 109 KB tensor arena |

## What the paper found

Audio that has to be kept, with the ±5 s window, to retain 95% of the characters that Whisper large-v3-turbo transcribes confidently (lower is better):

| | Stationary, 63.3 h | Stationary, held out, 13.3 h | On the wrist, held out, 3.1 h |
|---|---|---|---|
| Label oracle (100% retention) | 8.6% | 2.4% | 17.7% |
| Energy gate | 36.5% | 31.9% | 70.0% |
| WebRTC VAD | 27.3% | 12.6% | 54.8% |
| Silero VAD v6.3 | 17.6% | 7.6% | 43.5% |
| Wren | 17.0% | 7.2% | 37.2% |

Wren matches Silero VAD, which has 11 times as many learned parameters; it does not beat it. The differences in the table are within sampling uncertainty, and three hours on the wrist are too few to rank the two. Read the paper before relying on any single number. In particular:

- Without the context window Silero needs less audio, unless the Wren score is first averaged over three seconds (`infer.py --smooth 3 --window 0`).
- On far-field meetings (AISHELL-4) Wren is too strict and keeps fewer of the transcribed characters than Silero.
- A fixed threshold does not give a fixed retention. Calibrate it on your own audio.
- All recordings come from one device, one wearer, one home and one office, in Mandarin.

## Try it

```bash
pip install numpy soundfile onnxruntime
python scripts/infer.py examples/clear_speech.wav
python scripts/infer.py your_recording.wav --quiet
```

`your_recording.wav` must be 16 kHz; the first channel is used. The script prints the five class probabilities for every second and which seconds the rule keeps.

## Models

| File | Parameters | Multiply-accumulates | Notes |
|---|---|---|---|
| `models/wren_v3.tflite` | 22,149 | 10.6 M | int8, the model that ran on the device |
| `models/wren_v3.onnx` | 22,149 | 10.6 M | float, used for the offline results in the paper |
| `models/wren_v3_weights.npz` | 22,149 | | float weights with batch norm folded, plus the input mean and standard deviation |
| `models/wren_v3_tiny.onnx` | 5,605 | 2.6 M | float; does as well as the deployed model on the paper's recordings; not yet run on a device |
| `models/wren_v3_medium.onnx` | 94,853 | 46.4 M | float; no better than the deployed model |

The ONNX models take the raw log-mel patch `[1, 49, 40]` and return five logits; normalisation is inside the model. The TFLite model takes the normalised, quantised patch; the C front end does both steps.

See [MODEL_CARD.md](MODEL_CARD.md) for training data, intended use and limits.

## On a microcontroller

`firmware/` holds what runs on the ESP32-S3:

- `wren_frontend.c`, `wren_frontend.h`, `wren_frontend_tables.h`: the log-mel front end in plain C99, with no platform dependencies.
- `wren_model_data.h`: the int8 model as a C array.
- `wren_tflm.cpp`, `wren_tflm.h`: a wrapper around TensorFlow Lite Micro.
- `wren_testvec.h`: four one-second clips with the outputs expected from the int8 model, for a parity check on the target.
- `test_frontend.c`: runs the front end on a PC so its output can be compared with `scripts/features.py`.

See [firmware/README.md](firmware/README.md).

## Training

The pipeline is in `scripts/`. It downloads public corpora, builds source pools, mixes one-second clips with automatic intelligibility labels, extracts features and trains.

```bash
pip install -r requirements.txt
cd scripts
export NF_DATA=/path/to/data            # about 20 GB of raw audio plus the mixtures

python download.py all                  # MUSAN, AISHELL-1 subset, SLR28 simulated RIRs, FSD50K subset, synthetic wind
python build_pools.py
python check_pools.py --pool noise      # needs third_party/silero_vad/silero_vad.onnx; finds noise clips that contain speech
python build_pools.py                   # rebuild without them
python mix.py --version v3 --profile v3 --estoi-unclear 0.33 --estoi-clear 0.45 --per-class 8000 --per-class-eval 1000
python features.py --version v3
python train.py --feat v3 --size small --epochs 30
```

Two third-party components are fetched separately and go in `third_party/` at the top of the repository:

```bash
git clone https://github.com/audiolabs/sc-wind-noise-generator third_party/sc-wind-noise-generator   # MIT; used by `download.py wind`
mkdir -p third_party/silero_vad    # then copy silero_vad.onnx (MIT) from https://github.com/snakers4/silero-vad into it; used by `check_pools.py`
```

`train.py` writes the checkpoint, a float ONNX model, an int8 ONNX model and a report to `$NF_DATA/runs/v3_small/`. `pt2npz.py` and `to_tflite.py` turn the checkpoint into the int8 TFLite model and the C headers; `to_tflite.py` needs calibration and validation patches that you supply, as described at the top of the script.

The released weights cannot be reproduced exactly from public data alone: the mixtures used for them also drew on 40 minutes of speech-free background recorded with the device, which is private and not part of this repository. Without that pool `mix.py` falls back to its other background sources. [DATA.md](DATA.md) lists every source and its licence.

## Evaluation

- `scripts/gate_metric.py`: the keep-fraction metric, the label oracle, score smoothing and the block bootstrap. It reproduces the paper's numbers from per-second scores and labels.
- `scripts/reference_labels.py`: the Whisper settings and the rule that grades transcribed segments as good or bad.
- `scripts/baselines.py`: per-second scores for Silero VAD, WebRTC VAD and the energy gate, computed as in the paper.
- `scripts/aishell4_eval.py`: the AISHELL-4 experiment, which uses public data only.

The recordings behind the paper contain private conversations. The audio, the transcripts and the per-second scores and labels derived from them are not released.

## Licence

The code and the model weights are released under the Apache License 2.0; see [LICENSE](LICENSE). The example clips and the training data come from third-party corpora under their own licences; see [DATA.md](DATA.md) and `ATTRIBUTION.csv`.

## Citation

```bibtex
@misc{tian2026wren,
  title  = {Wren: A 22k-Parameter Intelligibility Gate for Always-On Wearable Audio on a Microcontroller},
  author = {Tian, Jian},
  year   = {2026},
  eprint = {2612.33478},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD}
}
```

Generative AI tools assisted with the code in this repository. The author reviewed and tested it and takes responsibility for it.
