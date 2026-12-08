"""A tiny additive synthesizer, so tests have audio whose notes are known exactly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from video2sheet.notes import Note

SR = 22050


def render(notes: list[Note], path: Path, tail: float = 1.0) -> None:
    """Render notes as decaying harmonic tones (roughly piano-like) to a WAV file."""
    total = max(n.end for n in notes) + tail
    audio = np.zeros(int(total * SR), dtype=np.float64)
    for n in notes:
        freq = 440.0 * 2 ** ((n.pitch - 69) / 12)
        length = int((n.duration + 0.25) * SR)
        t = np.arange(length) / SR
        tone = np.zeros(length)
        for harmonic, gain in enumerate([1.0, 0.5, 0.3, 0.15, 0.08, 0.04], start=1):
            if freq * harmonic < SR / 2:
                tone += gain * np.sin(2 * np.pi * freq * harmonic * t) * np.exp(-t * (1.2 + 0.6 * harmonic))
        envelope = np.minimum(1.0, t / 0.005)
        release = np.clip((n.duration + 0.25 - t) / 0.25, 0.0, 1.0)
        tone *= envelope * release * (n.velocity / 127)
        start = int(n.start * SR)
        audio[start : start + length] += tone[: len(audio) - start]
    audio *= 0.7 / np.abs(audio).max()
    sf.write(str(path), audio.astype(np.float32), SR)


def piece(
    bpm: float,
    right: list[tuple[float, float, int | list[int]]],
    left: list[tuple[float, float, int | list[int]]] = (),
    start: float = 0.5,
) -> list[Note]:
    """Build notes from (beat, length_in_beats, pitch or chord) tuples for each hand."""
    beat = 60.0 / bpm
    notes = []
    for hand in (right, left):
        for at, length, pitches in hand:
            for pitch in [pitches] if isinstance(pitches, int) else pitches:
                notes.append(
                    Note(
                        start=start + at * beat,
                        end=start + (at + length) * beat - 0.03,
                        pitch=pitch,
                        velocity=90,
                    )
                )
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def twinkle(bpm: float = 100.0, key_shift: int = 0, start: float = 0.5) -> list[Note]:
    """Twinkle Twinkle Little Star, C major, 4/4, 12 bars: melody plus a simple left hand."""
    c, d, e, f, g, a = (60 + key_shift + x for x in (0, 2, 4, 5, 7, 9))
    phrase_a = [c, c, g, g, a, a, g, None, f, f, e, e, d, d, c, None]
    phrase_b = [g, g, f, f, e, e, d, None] * 2
    melody = phrase_a + phrase_b + phrase_a
    right = []
    beat = 0.0
    for i, pitch in enumerate(melody):
        if pitch is None:
            continue
        length = 2.0 if i + 1 < len(melody) and melody[i + 1] is None else 1.0
        right.append((float(i), length, pitch))
    low = key_shift + 36
    bass_by_bar = {
        "C": [low + 12, low + 19], "F": [low + 5, low + 12], "G": [low + 7, low + 14],
    }
    bars_a = ["C", "C", "F", "C", "F", "C", "G", "C"]
    bars_b = ["C", "F", "C", "G"] * 2
    half_bar_chords = bars_a + bars_b + bars_a
    left = [(i * 2.0, 2.0, bass_by_bar[chord]) for i, chord in enumerate(half_bar_chords)]
    return piece(bpm, right, left, start)
