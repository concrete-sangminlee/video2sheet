# Third-party notices

## Included in this repository

**Basic Pitch model** (`src/video2sheet/models/basic_pitch/nmp.onnx`)
Copyright 2022 Spotify AB. Apache License 2.0; the licence and notice are in that
folder. `src/video2sheet/transcribe.py` reimplements Basic Pitch's note decoding
(`basic_pitch.note_creation`) so that it runs without TensorFlow.
<https://github.com/spotify/basic-pitch>

## Installed as dependencies

| Library | Used for | Licence |
| --- | --- | --- |
| [Verovio](https://www.verovio.org) | drawing the score | LGPL-3.0 |
| [music21](https://github.com/cuthbertLab/music21) | writing MusicXML | BSD-3-Clause |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | downloading audio | Unlicense |
| [librosa](https://librosa.org) | audio loading, beat tracking | ISC |
| [ONNX Runtime](https://onnxruntime.ai) | running the Basic Pitch model | MIT |
| [pretty_midi](https://github.com/craffel/pretty-midi) | MIDI files | MIT |
| [resvg-py](https://github.com/baseplate-admin/resvg-py) | SVG to PNG | MIT |
| [Pillow](https://python-pillow.org) | PDF pages | MIT-CMU |
| NumPy, SciPy, soundfile | numerics, audio files | BSD-3-Clause |

## Optional

| Library | Used for | Licence |
| --- | --- | --- |
| [Transkun](https://github.com/Yujia-Yan/Transkun) | piano transcription (`piano` extra) | MIT |
| [PyTorch](https://pytorch.org) | running Transkun | BSD-3-Clause |
