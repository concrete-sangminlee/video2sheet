# Third-party notices

## Included in this repository

**Basic Pitch model** (`src/video2sheet/models/basic_pitch/nmp.onnx`)
Copyright 2022 Spotify AB. Apache License 2.0; the licence and notice are in that
folder. `src/video2sheet/transcribe.py` reimplements Basic Pitch's note decoding
(`basic_pitch.note_creation`) so that it runs without TensorFlow.
<https://github.com/spotify/basic-pitch>

**TeX Gyre Schola** (`src/video2sheet/assets/schola-*.woff2`), the web page's text face:
a modified version (Latin only, WOFF2, renamed V2S Schola) of TeX Gyre Schola 2.005 by
B. Jackowski and J. M. Nowacki (GUST e-foundry), copyright 2007–2009, based on URW's
Century Schoolbook L. GUST Font License, an instance of the LaTeX Project Public License
1.3c; the licence and what was changed are in that folder.
<https://www.gust.org.pl/projects/e-foundry/tex-gyre/schola>

## Downloaded when asked for

**DDSP solo-violin model** (Google Magenta), fetched by `video2sheet get-violin` from
`storage.googleapis.com/ddsp/models/timbre_transfer_colab/2021-07-08/solo_violin_ckpt`
and kept in `~/.video2sheet/models`; not included in this repository.
`src/video2sheet/voice.py` reimplements, in NumPy, DDSP's decoder (`RnnFcDecoder`), its
harmonic and filtered-noise synthesizers and its reverb, which are
Copyright Google LLC, Apache License 2.0. <https://github.com/magenta/ddsp>
Engel, Hantrakul, Gu and Roberts, "DDSP: Differentiable Digital Signal Processing", ICLR 2020.

## Leipzig

The web page's music symbols (`src/video2sheet/assets/music_symbols.json`) are outlines from the
Leipzig font that comes with Verovio, by Etienne Darbellay, Jean-François Marti, Laurent Pugin and
Klaus Rettinghaus. SIL Open Font License 1.1 (`src/video2sheet/assets/LEIPZIG-OFL.txt`).

## Installed as dependencies

| Library | Used for | Licence |
| --- | --- | --- |
| [Verovio](https://www.verovio.org) | drawing the score | LGPL-3.0 |
| [music21](https://github.com/cuthbertLab/music21) | writing MusicXML | BSD-3-Clause |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | downloading audio | Unlicense |
| [yt-dlp-ejs](https://github.com/yt-dlp/ejs) and [Deno](https://deno.com) | reading YouTube's pages for yt-dlp | Unlicense; MIT |
| [librosa](https://librosa.org) | audio loading | ISC |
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

## Data used for fitting and measuring (not included)

`benchmarks/real.py` measures the beat and bar lines on recorded piano performances.
The data is downloaded separately and is not part of this repository:

| Data | Used for | Licence |
| --- | --- | --- |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) MIDI (Google LLC) | the performances | CC BY-NC-SA 4.0 |
| Beat and bar annotations of the [ASAP dataset](https://github.com/fosfrancesco/asap-dataset) (Foscarin et al., ISMIR 2020), as released in the [Beat This annotations](https://zenodo.org/records/13922116) | the right answers | MIT (Beat This annotations) |

The violin sound's harmonic balance (`_FUNDAMENTAL`, `_HARMONIC_DB` in `voice.py`) was
measured on the odd-numbered pieces of [Bach10 v1.1](https://github.com/flippy-fyp/Bach10_v1.1)
(Zhiyao Duan and Bryan Pardo; `benchmarks/violin_sound.py`); no data from it is stored.

`benchmarks/real_pairs.csv` (which annotation belongs to which MAESTRO file, and at
what offset) was worked out for this project. The weights of the network that
judges beats (`src/video2sheet/models/beat_evidence.npz`) were fitted on the training half
of these performances and on half of the folk tunes of three collections that come with
[music21](https://github.com/cuthbertLab/music21) (`benchmarks/fit_evidence.py`): the Essen
folksong collection (Helmut Schaffrath and Ewa Dahlig-Turek; ABC versions by Seymour
Shlien; its legal status is described there as unclear, with permission for non-commercial
use), O'Neill's *Music of Ireland* and *Ryan's Mammoth Collection*. No performance or tune is
stored. MAESTRO and the Essen collection are offered for non-commercial use: consider that
before using these weights commercially, or fit your own.
