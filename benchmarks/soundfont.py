"""Render notes to audio with a real General MIDI soundfont (benchmark only).

Needs `pip install --no-deps tinysoundfont` and a .sf2 file, given by the
V2S_SOUNDFONT environment variable (FluidR3_GM.sf2 works well).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf

from video2sheet.notes import Note

SR = 44100


def soundfont_path() -> Path:
    path = os.environ.get("V2S_SOUNDFONT")
    if not path or not Path(path).exists():
        raise SystemExit("Set V2S_SOUNDFONT to a General MIDI .sf2 file to run the benchmark.")
    return Path(path)


def render(notes: list[Note], out: Path, program: int = 0, tail: float = 1.5) -> None:
    import tinysoundfont

    synth = tinysoundfont.Synth(samplerate=SR)
    font = synth.sfload(str(soundfont_path()))
    synth.program_select(0, font, 0, program)

    events = sorted(
        [(n.start, 1, n.pitch, n.velocity) for n in notes] + [(n.end, 0, n.pitch, 0) for n in notes]
    )
    chunks = []
    cursor = 0
    for time, is_on, pitch, velocity in events:
        target = int(time * SR)
        if target > cursor:
            chunks.append(np.frombuffer(synth.generate(target - cursor), dtype=np.float32).copy())
            cursor = target
        if is_on:
            synth.noteon(0, pitch, velocity)
        else:
            synth.noteoff(0, pitch)
    chunks.append(np.frombuffer(synth.generate(int(tail * SR)), dtype=np.float32).copy())

    audio = np.concatenate(chunks).reshape(-1, 2)
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio * (0.8 / peak)
    sf.write(str(out), audio, SR)
