# video2sheet

Turn a music video into sheet music. Give it a YouTube link (or an audio file) and
it writes a piano score as PDF, MusicXML and MIDI.

![Greensleeves, transcribed from a recording](docs/example-greensleeves.png)

*Transcribed by `video2sheet quick` from a piano recording; nothing was edited by hand.*

> **Status:** the transcription pipeline and the `quick` command are in place. The AI
> agent that reviews and corrects the score is the next step.

## What to expect

It works best on **solo piano**. On the built-in test set (nine short public-domain
pieces, performed with human-like timing and rendered with a piano soundfont) the
piano model finds every note, and when the bar lines are right every note is
written in exactly the right place:

| Note model | Notes found (F1) | Key right | Meter exact | Meter readable | Notes in the right place |
| --- | --- | --- | --- | --- | --- |
| `piano` (optional extra) | 1.00 | 9 / 9 | 6 / 9 | 8 / 9 | 100% (7 pieces) |
| `general` (built in) | 0.90 | 9 / 9 | 5 / 9 | 8 / 9 | 92% (6 pieces) |

"Readable" means the score is correct but written another way than the original,
for example 4/4 with eighth notes where the composer wrote 2/4 with sixteenths.
"Notes in the right place" is measured on the pieces whose bar lines match.

These are clean recordings of simple pieces. Real videos are harder:

- **The beat is the weak point.** Free tempo, long intros and pieces built on triplets
  can be barred wrongly. `--time` and `--bpm` fix most cases; the command prints its
  second guess.
- **Songs with a band or vocals** come out as a rough piano reduction of everything
  that sounds, not as an arrangement.
- **Each hand gets one voice.** A held bass note under moving chords is shortened.
- No dynamics, pedal marks, fingering or lyrics.
- Nothing here has been checked against a real YouTube download yet (see below).

## Install

Needs Python 3.11 or newer and [ffmpeg](https://ffmpeg.org) (for video links).

```bash
pip install -e .
```

For piano music, also install the piano model. It is much more accurate, and needs
PyTorch (about 200 MB for the CPU build):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -e ".[piano]"
```

## Use

```bash
video2sheet quick "https://www.youtube.com/watch?v=..."
```

```bash
video2sheet quick recording.mp3 --time 3/4 --key "G major"
```

Results go to `output/<name>/`:

| File | What it is |
| --- | --- |
| `score.pdf` | the sheet music, ready to print |
| `score.html` | the same pages in one web page |
| `score.musicxml` | open this in MuseScore, Sibelius, Dorico or Finale to edit |
| `score.mid` | the score as written, to listen to |
| `performance.mid`, `notes.json` | the notes as played, before they were fitted to bars |
| `summary.json` | what was detected, and the alternatives that were considered |

Useful options (`video2sheet quick --help` lists all):

| Option | Meaning |
| --- | --- |
| `--model piano\|general` | note model; default uses `piano` when installed |
| `--start 0:30 --end 2:15` | transcribe only part of the recording |
| `--time 6/8`, `--bpm 60`, `--key "A minor"` | fix what was guessed wrongly |
| `--finest 8th\|16th\|32nd` | shortest note value to write |
| `--melody` | only the top line, on one staff |
| `--cookies-from-browser chrome` | use your browser's sign-in if the site asks for one |

### About video links

Downloading uses [yt-dlp](https://github.com/yt-dlp/yt-dlp). YouTube refuses
downloads from cloud servers and sometimes asks for a signed-in browser; on your own
computer it normally just works, and `--cookies-from-browser` covers the rest. This
project was developed on a cloud machine where YouTube blocks downloads, so the link
path is tested only up to the download itself.

Only transcribe music you have the right to: your own playing, public-domain works,
or recordings whose owner allows it. A site's terms of use may restrict downloading.

## How it works

1. **Listen** – a neural network turns the audio into notes (pitch, start, end).
   `piano` is [Transkun](https://github.com/Yujia-Yan/Transkun); `general` is
   Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch), run through ONNX.
2. **Find the beat** – several tempos are tracked, and every reading (tempo, beats per
   bar, where bar one starts, beats dividing in two or three) is scored by how well
   bass notes, long notes and chord changes fall on its strong beats.
3. **Find the key** – from which pitches sound most.
4. **Write it down** – notes are snapped to the beat grid, split between the hands,
   spelled for the key (F♯ or G♭), and cut with ties wherever a note would hide the beat.
5. **Engrave** – [music21](https://github.com/cuthbertLab/music21) writes MusicXML and
   [Verovio](https://www.verovio.org) draws the pages.

## Develop

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

The benchmark needs a General MIDI soundfont (for example FluidR3_GM.sf2) and
`pip install --no-deps tinysoundfont`:

```bash
V2S_SOUNDFONT=/path/to/FluidR3_GM.sf2 python benchmarks/run.py --model piano
```

## Credits

The Basic Pitch model file in `src/video2sheet/models/basic_pitch` is © 2022 Spotify AB,
Apache License 2.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the
libraries this project builds on.
