"""Guess the key of a piece from its notes, and spell pitches the way that key writes them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .notes import Note

# How often each scale degree is heard in major and minor keys (Temperley's
# Kostka-Payne profiles), starting from the tonic.
_MAJOR = np.array([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400])
_MINOR = np.array([0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330])

# Sharps (+) or flats (-) in the signature of the major key on each pitch class.
_MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
_LETTERS = "FCGDAEB"
_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _name(position: int) -> tuple[str, int]:
    """Letter and accidental (-1 flat, +1 sharp) at a place on the line of fifths (C = 0, G = 1, F = -1)."""
    return _LETTERS[(position + 1) % 7], (position + 1) // 7


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class, C = 0
    mode: str  # "major" or "minor"

    @property
    def fifths(self) -> int:
        """Sharps (positive) or flats (negative) in the key signature."""
        major_tonic = self.tonic if self.mode == "major" else (self.tonic + 3) % 12
        return _MAJOR_FIFTHS[major_tonic]

    @property
    def _tonic_position(self) -> int:
        return self.fifths + (0 if self.mode == "major" else 3)

    @property
    def name(self) -> str:
        letter, alter = _name(self._tonic_position)
        return f"{letter}{'#' * alter}{'b' * -alter} {self.mode}"

    def spell(self, midi_pitch: int) -> tuple[str, int, int]:
        """(letter, accidental, octave) for a MIDI pitch, e.g. 61 in D major -> ("C", 1, 4)."""
        tonic = self._tonic_position
        for position in range(tonic - 5, tonic + 7):
            if (7 * position) % 12 == midi_pitch % 12:
                letter, alter = _name(position)
                return letter, alter, (midi_pitch - alter) // 12 - 1
        raise AssertionError("every pitch class has a place within twelve fifths")

    def in_scale(self, midi_pitch: int) -> bool:
        degrees = (0, 2, 4, 5, 7, 9, 11) if self.mode == "major" else (0, 2, 3, 5, 7, 8, 10)
        return (midi_pitch - self.tonic) % 12 in degrees


def parse_key(text: str) -> Key:
    """Read a key such as "G major", "F# minor", "Bb" or "Am"."""
    cleaned = text.strip().replace("♯", "#").replace("♭", "b")
    lowered = cleaned.lower()
    mode = "major"
    for suffix, suffix_mode in ((" minor", "minor"), (" major", "major"), (" min", "minor"), (" maj", "major")):
        if lowered.endswith(suffix):
            cleaned, mode = cleaned[: -len(suffix)], suffix_mode
            break
    else:
        if len(cleaned) > 1 and cleaned.endswith("m"):
            cleaned, mode = cleaned[:-1], "minor"
    cleaned = cleaned.strip()
    if not cleaned or cleaned[0].upper() not in _STEP or any(c not in "#b" for c in cleaned[1:]):
        raise ValueError(f'Cannot read the key {text!r}. Write it like "G major", "F# minor" or "Bb".')
    tonic = (_STEP[cleaned[0].upper()] + cleaned.count("#") - cleaned.count("b")) % 12
    return Key(tonic, mode)


def estimate_keys(notes: list[Note], top: int = 4) -> list[tuple[Key, float]]:
    """Rank keys by how well the notes fit them, best first. Scores are correlations (-1..1)."""
    if not notes:
        raise ValueError("No notes to find a key from.")
    histogram = np.zeros(12)
    for n in notes:
        histogram[n.pitch % 12] += min(n.duration, 2.0)
    scored = []
    for tonic in range(12):
        rotated = np.roll(histogram, -tonic)
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
            scored.append((Key(tonic, mode), float(np.corrcoef(rotated, profile)[0, 1])))
    # The final bass note is very often the tonic: a nudge that separates a key from its relative.
    ending = max(n.end for n in notes)
    last = [n for n in notes if n.end >= ending - 1.5]
    final_bass = min(last, key=lambda n: n.pitch).pitch % 12
    scored = [(key, score + (0.05 if key.tonic == final_bass else 0.0)) for key, score in scored]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top]
