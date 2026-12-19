"""Play a written score back as sound, to check it by ear against the recording.

A violin part is played on a violin that sounds bowed (`voice`, a model learned from a
violinist's recordings) once its weights are downloaded with `video2sheet get-violin`.
Otherwise, and for piano, the notes are drawn with a few harmonics and an envelope (`synthesize`):
bowed and held for a violin, struck and dying away for piano. That is not meant to sound
like the instrument, only to let a wrong pitch or rhythm be heard. The sound is written as
MP3 with ffmpeg, or as WAV where ffmpeg is not installed. A small copy of the recording
(`listening_copy`) lets the two be heard one after the other, bar by bar.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050
_HARMONICS = 8
_ATTACK = {"violin": 0.04, "piano": 0.005}  # seconds for a note to reach full sound
_RELEASE = 0.06  # seconds for a note to fade once it ends
_PIANO_DECAY = 0.9  # seconds for a struck note's sound to fall to a third
_VIBRATO = (5.5, 0.15, 0.15)  # a violin's: times a second, semitones deep, seconds before it starts
_TAIL = 0.5  # seconds of quiet after the last note
_PEAK = 0.8  # loudest sample, of full scale


def synthesize(notes: list[tuple[float, float, int]], instrument: str = "piano") -> np.ndarray:
    """Mono samples at SAMPLE_RATE for (start seconds, end seconds, MIDI pitch) notes."""
    end = max((stop for _, stop, _ in notes), default=0.0)
    out = np.zeros(int((end + _RELEASE + _TAIL) * SAMPLE_RATE) + 1, dtype=np.float64)
    violin = instrument == "violin"
    harmonics = np.arange(1, _HARMONICS + 1)
    weights = 1 / harmonics ** (1.0 if violin else 1.5)
    attack = _ATTACK["violin" if violin else "piano"]
    for start, stop, pitch in notes:
        first = int(round(start * SAMPLE_RATE))
        length = max(stop - start, 0.03) + _RELEASE
        t = np.arange(int(length * SAMPLE_RATE)) / SAMPLE_RATE
        frequency = 440.0 * 2 ** ((pitch - 69) / 12)
        phase = 2 * np.pi * frequency * t
        if violin:
            rate, depth, delay = _VIBRATO
            swing = depth / 12 * np.log(2) * frequency * np.clip((t - delay) / delay, 0, 1)
            phase += swing * np.sin(2 * np.pi * rate * t) / rate
        audible = harmonics * frequency < SAMPLE_RATE / 2
        tone = np.sin(np.outer(phase, harmonics[audible])) @ weights[audible]
        envelope = np.minimum(1.0, t / attack) * np.clip((length - t) / _RELEASE, 0, 1)
        if not violin:
            envelope *= np.exp(-t / _PIANO_DECAY)
        out[first : first + len(t)] += (tone * envelope)[: len(out) - first]
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    return (out * (_PEAK / peak if peak > 0 else 0.0)).astype(np.float32)


def play(notes: list[tuple[float, float, int]], instrument: str = "piano") -> tuple[np.ndarray, int]:
    """The notes as sound, and its samples a second: a violin part on the violin `voice` when
    its weights are downloaded, everything else drawn by `synthesize`."""
    if instrument == "violin" and notes:
        from . import voice

        if voice.available():
            try:
                samples = voice.render(notes)
            except (OSError, ValueError, KeyError) as error:  # a damaged download: the plain sound will do
                print(f"The violin sound could not be used ({error}); run `video2sheet get-violin` again.",
                      file=sys.stderr)
            else:
                peak = float(np.max(np.abs(samples)))
                return (samples * (_PEAK / peak if peak > 0 else 0.0)).astype(np.float32), voice.SAMPLE_RATE
    return synthesize(notes, instrument), SAMPLE_RATE


def bars_file(sound: Path) -> Path:
    """Where the start of each written bar in a score's sound is kept, next to the sound
    (written by `pipeline.export`, read by the web page to follow the score as it plays)."""
    return sound.with_suffix(".bars.json")


def listening_copy(recording: Path, path: Path, bitrate: str = "48k") -> Path | None:
    """A small mono MP3 of a recording (or a video's sound), to hear next to the score: about
    a third of a megabyte a minute. None if ffmpeg is not installed or cannot read it."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    part = path.with_name(f"{path.stem}.part{path.suffix}")
    command = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(recording), "-vn", "-ac", "1",
               "-codec:a", "libmp3lame", "-b:a", bitrate, str(part)]
    try:
        done = subprocess.run(command, capture_output=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        done = None
    if done is None or done.returncode != 0 or not part.is_file() or part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        return None
    part.replace(path)
    return path


def write(samples: np.ndarray, path: Path, rate: int = SAMPLE_RATE) -> Path:
    """Write the samples (`rate` a second) next to `path`, whose suffix is replaced: MP3 if
    ffmpeg can make one, else WAV. Returns the file written."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        mp3 = path.with_suffix(".mp3")
        command = [ffmpeg, "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(rate), "-ac", "1",
                   "-i", "pipe:0", "-codec:a", "libmp3lame", "-ar", str(SAMPLE_RATE), "-b:a", "64k", str(mp3)]
        try:
            done = subprocess.run(command, input=samples.astype("<f4").tobytes(), capture_output=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            done = None
        if done is not None and done.returncode == 0 and mp3.is_file():
            return mp3
        mp3.unlink(missing_ok=True)
    import soundfile

    wav = path.with_suffix(".wav")
    soundfile.write(str(wav), samples, rate, subtype="PCM_16")
    return wav
