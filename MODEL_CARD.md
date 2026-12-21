# Model card: Wren v3

## Purpose

Wren is a gate for always-on audio devices. It scores each second of audio for the presence of speech that is clear enough to transcribe, so that the device can keep those seconds and drop the rest before transmission, storage or recognition. It does not transcribe, identify speakers or judge whether the content matters; those decisions are left to the backend.

## Model

- DS-CNN with width 64 and four depthwise-separable blocks: 22,725 parameters during training, 22,149 after folding batch normalisation, about 10.6 M multiply-accumulates per inference.
- Input: one second of 16 kHz mono audio as a 49 x 40 log-mel patch (512-sample Hann frames, 320-sample hop, 40 HTK-mel bands from 50 to 8000 Hz, natural log), normalised with a fixed global mean and standard deviation. There is no per-clip level normalisation, so absolute level is a cue.
- Output: five classes, in this order: silence, noise, music, unclear speech, clear speech. The gate score is the softmax probability of clear speech.

## Training data

All training clips are one-second synthetic mixtures: 8,000 training, 1,000 validation and 1,000 test clips per class.

- Speech: 400 speakers of AISHELL-1 (Mandarin read speech).
- Noise and music: MUSAN, and the CC0 and CC BY clips of FSD50K.
- Reverberation: the simulated room impulse responses of OpenSLR SLR28.
- Wind: synthesised with SC-Wind-Noise-Generator.
- Device matching: a self-noise spectrum measured on the target hardware, and 40 minutes of speech-free background (room tone and non-speech events) recorded with the device. These recordings are private and are not released.

Speakers, uploaders and background clips are disjoint across the training, validation and test splits. [DATA.md](DATA.md) gives the licences.

**Labels.** A speech clip is rendered as a close talker, a nearby talker, a meeting, media playback, a far talker or babble, with random level, direct-to-reverberant ratio, room, background and signal-to-noise ratio. ESTOI is computed between a three-second mixture and its clean source. Mixtures with ESTOI of 0.45 or more are labelled clear, those with 0.33 or less unclear, and those in between are discarded.

**Recipe.** AdamW, peak learning rate 3e-3 with a one-cycle schedule, 30 epochs, label smoothing 0.05.

## Quantisation

`models/wren_v3.tflite` is fully int8. Post-training quantisation was calibrated on 3,000 log-mel patches: 1,500 from the synthetic training set and 1,500 from one session of device recordings (private). Calibration sets activation ranges only; the weights were trained on the synthetic mixtures alone. The offline results in the paper were computed with the float model.

## Results

On the synthetic test set, float and int8:

| | Recall | Precision |
|---|---|---|
| Silence | 88.1% | 81.9% |
| Noise | 71.9% | 75.3% |
| Music | 74.4% | 79.8% |
| Unclear speech | 75.3% | 75.5% |
| Clear speech | 93.9% | 90.4% |

Five-class accuracy is 80.7%.

On real recordings the model is measured as a gate, by the share of audio it has to keep to retain a given share of confidently transcribed characters. See the table in [README.md](README.md) and the paper. In short: with a ±5 s context window it matches Silero VAD v6.3 on 63.3 hours of stationary recordings and on 13.3 further hours, three hours on the wrist are too few to rank the two, and on AISHELL-4 far-field meetings it is worse.

## Limits

- **Language.** Trained on Mandarin speech and evaluated on Mandarin recordings. Other languages are untested.
- **Quiet and far-field speech.** Wren is stricter than a VAD on quiet, distant speech that a recogniser can still transcribe. In medium and large meeting rooms it drops much of it.
- **Threshold.** At 0.5 with the window it retained about 90% of the good characters on most of our recordings but only 62% on a quiet night. Calibrate the threshold on the audio the device will hear.
- **Context.** Wren scores each second in isolation. It relies on the context window, or on averaging its score over about three seconds, to recover the quieter speech around the seconds it fires on.
- **Evidence.** One device, one wearer, one home and one office over one week; 3.1 of about 80 hours were recorded on the body.
- **Labels.** The reference labels are one recogniser's confidence and have not been checked against human judgement.

## Use with care

An always-on microphone records people who have not agreed to it. Wren reduces what leaves the device; it does not anonymise what is kept, and it keeps clear speech from any talker and from loudspeakers. Whoever deploys it is responsible for consent and for the handling of the audio that is kept.
