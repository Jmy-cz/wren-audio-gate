# Data

## Sources used for training

Only sources whose licences allow commercial use were used. `ATTRIBUTION.csv` lists every public source file that went into the v3 mixtures, with its dataset, licence and, for Freesound clips, uploader, title and link.

| Used for | Source | Licence | Files in the v3 mixtures |
|---|---|---|---|
| Speech | AISHELL-1, 400 speakers | Apache-2.0 | 13,980 |
| Noise, music, crowd | FSD50K, CC0 clips | CC0 1.0 | 9,255 |
| Noise, music, crowd | FSD50K, CC BY clips | CC BY 3.0 | 9,142 |
| Noise, music | MUSAN | CC BY 4.0 for the corpus; individual files are public domain or Creative Commons, as listed in the LICENSE files inside MUSAN | 1,578 |
| Reverberation | OpenSLR SLR28, simulated room impulse responses only | Apache-2.0 | 30,778 |
| Wind | synthesised with SC-Wind-Noise-Generator | MIT (code) | 1,498 |

FSD50K clips under CC BY-NC or Sampling+ licences were excluded, as were the real recorded impulse responses of SLR28.

`scripts/download.py` fetches all of the above. It reads OpenSLR from a European mirror and FSD50K file by file from a Hugging Face mirror; change `OPENSLR` and `FSD50K_HF` in `scripts/common.py` if other mirrors are faster for you.

## What is not released

- **Device background recordings.** The mixtures behind the released weights also used 169 speech-free background clips (39.7 minutes of room tone and non-speech events) recorded with the device. They come from a private home and office and are not released. The `watchbg` pool in `scripts/mix.py` refers to them; when the pool is absent the script uses its other background sources.
- **Quantisation calibration data.** Half of the 3,000 calibration patches came from device recordings.
- **The evaluation recordings.** The 80 hours of recordings behind the paper contain private conversations. The audio, the transcripts and the per-second scores and labels derived from them stay on a local machine.

Because of the first point, retraining with this repository gives a model trained on public data only, which is not identical to the released one.

## Data used for evaluation only

- **AISHELL-4** test set (CC BY-SA 4.0), first channel, with its manual transcripts. `scripts/aishell4_eval.py` reproduces that experiment. It was not used for training.
- Baselines: Silero VAD v6.3 (MIT), WebRTC VAD through `webrtcvad-wheels`, and Whisper large-v3-turbo through `faster-whisper` for the reference labels.

## Example clips

The four one-second clips in `examples/` are also the parity test vectors in `firmware/wren_testvec.h`. They are synthetic test-set mixtures built from public sources only:

| Clip | Sources |
|---|---|
| `clear_speech.wav` | AISHELL-1 speaker S0341 (Apache-2.0); SLR28 simulated impulse responses (Apache-2.0); MUSAN `noise-free-sound-0600` (public domain); Freesound clips "snap_4.wav" by Snapper4298 (https://freesound.org/s/177498/) and "Drawer-Wooden-Empty-Close-03.wav" by D W (https://freesound.org/s/152304/), both CC BY 3.0 |
| `unclear_speech.wav` | AISHELL-1 speaker S0724 (Apache-2.0); SLR28 simulated impulse responses (Apache-2.0); MUSAN `noise-free-sound-0480` (public domain); Freesound clips "R05_0111.flac" by Omar Alvarado (https://freesound.org/s/329809/) and "industrial_thunder03.aif" by thanvannispen (https://freesound.org/s/9573/), both CC BY 3.0 |
| `noise.wav` | Freesound clip "Small Dog Barking" by josepharaoh99 (https://freesound.org/s/361544/), CC0; SLR28 simulated impulse response (Apache-2.0) |
| `silence.wav` | synthetic noise floor only |

The Freesound clips were obtained through FSD50K and were cut, filtered, reverberated and mixed.
