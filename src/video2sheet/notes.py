"""Note events as they come out of transcription: real time in seconds, not yet notation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass(frozen=True, slots=True)
class Note:
    start: float  # seconds
    end: float  # seconds
    pitch: int  # MIDI number, 60 = middle C
    velocity: int  # 1-127
    # Times (seconds) inside the note where the bow may have changed on the same pitch: too
    # faint to be sure, so the score plays the note anew there only where it falls on a beat.
    changes: tuple[float, ...] = ()

    @property
    def duration(self) -> float:
        return self.end - self.start


def pitch_name(pitch: int) -> str:
    """MIDI number to a name like C4 (middle C = 60 = C4)."""
    return f"{PITCH_NAMES[pitch % 12]}{pitch // 12 - 1}"


def save_notes(notes: list[Note], path: Path) -> None:
    rows = [asdict(n) for n in notes]
    for row in rows:
        if not row["changes"]:
            del row["changes"]
    path.write_text(json.dumps(rows))


def load_notes(path: Path) -> list[Note]:
    return [Note(**{**d, "changes": tuple(d.get("changes", ()))}) for d in json.loads(path.read_text())]


def write_midi(notes: list[Note], path: Path, bpm: float = 120.0) -> None:
    """Write the performance (unquantized) as a single-track piano MIDI file."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=0, name="Transcription")
    for n in notes:
        instrument.notes.append(
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end)
        )
    midi.instruments.append(instrument)
    midi.write(str(path))


def read_midi(path: Path) -> list[Note]:
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [
        Note(start=float(n.start), end=float(n.end), pitch=int(n.pitch), velocity=int(n.velocity))
        for inst in midi.instruments
        if not inst.is_drum
        for n in inst.notes
    ]
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def max_polyphony(notes: list[Note]) -> int:
    events = sorted([(n.start, 1) for n in notes] + [(n.end, -1) for n in notes])
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def summarize_notes(notes: list[Note]) -> dict:
    """Compact description of a transcription, sized for a model to read."""
    if not notes:
        return {"note_count": 0}
    pitches = np.array([n.pitch for n in notes])
    durations = np.array([n.duration for n in notes])
    starts = np.array([n.start for n in notes])
    span = float(max(n.end for n in notes) - starts.min())
    sounding = float(durations.sum())
    registers = {
        "below_C3": int((pitches < 48).sum()),
        "C3_to_B3": int(((pitches >= 48) & (pitches < 60)).sum()),
        "C4_to_B4": int(((pitches >= 60) & (pitches < 72)).sum()),
        "C5_to_B5": int(((pitches >= 72) & (pitches < 84)).sum()),
        "C6_and_up": int((pitches >= 84).sum()),
    }
    return {
        "note_count": len(notes),
        "first_note_s": round(float(starts.min()), 2),
        "last_note_end_s": round(float(max(n.end for n in notes)), 2),
        "pitch_range": [pitch_name(int(pitches.min())), pitch_name(int(pitches.max()))],
        "median_pitch": pitch_name(int(np.median(pitches))),
        "notes_per_register": registers,
        "notes_per_second": round(len(notes) / span, 2) if span > 0 else None,
        "mean_polyphony": round(sounding / span, 2) if span > 0 else None,
        "max_polyphony": max_polyphony(notes),
        "median_note_duration_s": round(float(np.median(durations)), 3),
        "share_of_notes_shorter_than_150ms": round(float((durations < 0.15).mean()), 3),
    }
