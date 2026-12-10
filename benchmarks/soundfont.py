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


def render_parts(
    parts: list[tuple[list[Note], int, bool]],
    out: Path,
    tail: float = 1.5,
    vibrato_cents: float = 25.0,
    vibrato_hz: float = 5.5,
) -> None:
    """Render several parts together, each (notes, General MIDI program, vibrato) on its own
    channel. A part with vibrato bends its pitch by up to `vibrato_cents`, as a string player
    does, starting a little after each note begins."""
    import tinysoundfont

    synth = tinysoundfont.Synth(samplerate=SR)
    font = synth.sfload(str(soundfont_path()))
    for channel, (_, program, _) in enumerate(parts):
        synth.program_select(channel, font, 0, program)
    events = sorted(
        [(n.start, 1, channel, n.pitch, n.velocity) for channel, (notes, _, _) in enumerate(parts) for n in notes]
        + [(n.end, 0, channel, n.pitch, 0) for channel, (notes, _, _) in enumerate(parts) for n in notes]
    )
    wobbly = [channel for channel, (_, _, vibrato) in enumerate(parts) if vibrato]
    last_onset = dict.fromkeys(wobbly, -10.0)
    block = SR // 200  # the bend is updated every 5 ms
    chunks = []
    cursor = 0

    def advance(to: int) -> None:
        nonlocal cursor
        while cursor < to:
            size = min(block, to - cursor) if wobbly else to - cursor
            for channel in wobbly:
                now = cursor / SR
                depth = vibrato_cents * min(1.0, max(0.0, (now - last_onset[channel] - 0.12) / 0.25))
                swing = np.sin(2 * np.pi * vibrato_hz * now)
                synth.pitchbend(channel, int(8192 + depth / 200 * 8191 * swing))  # the bend range is 2 semitones
            chunks.append(np.frombuffer(synth.generate(size), dtype=np.float32).copy())
            cursor += size

    for time, is_on, channel, pitch, velocity in events:
        advance(int(time * SR))
        if is_on:
            synth.noteon(channel, pitch, velocity)
            if channel in last_onset:
                last_onset[channel] = time
        else:
            synth.noteoff(channel, pitch)
    advance(cursor + int(tail * SR))

    audio = np.concatenate(chunks).reshape(-1, 2)
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio * (0.8 / peak)
    sf.write(str(out), audio, SR)
