"""Short public-domain pieces with exactly known notes, key, meter and tempo.

Each voice is a string of `pitches:length` tokens played one after another.
Lengths are in quarter notes; `r` is a rest; `C4+E4+G4` is a chord; `|` is ignored
(it only marks bar lines for the reader). A note may be longer than the rest of
its bar, which is how ties across bar lines are written.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from fractions import Fraction

from video2sheet.notes import Note

_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi(name: str) -> int:
    step, rest = _STEP[name[0]], name[1:]
    alter = 0
    while rest[0] in "#b":
        alter += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + step + alter


@dataclass(frozen=True)
class TruthNote:
    onset: Fraction  # quarter notes from the start of the piece (pickup included)
    length: Fraction
    pitch: int
    voice: int


@dataclass
class Piece:
    name: str
    key: str  # e.g. "G major", "A minor"
    time_signature: str
    qpm: float  # quarter notes per minute
    voices: list[str]
    pickup: Fraction = Fraction(0)  # quarter notes before the first full bar
    programs: list[int] = field(default_factory=list)  # General MIDI program per voice

    @property
    def bar_length(self) -> Fraction:
        beats, unit = self.time_signature.split("/")
        return Fraction(int(beats) * 4, int(unit))

    def truth(self) -> list[TruthNote]:
        notes = []
        for voice_index, voice in enumerate(self.voices):
            at = Fraction(0)
            for token in voice.replace("|", " ").split():
                pitches, length = token.split(":")
                length = Fraction(length)
                if pitches != "r":
                    for name in pitches.split("+"):
                        notes.append(TruthNote(at, length, midi(name), voice_index))
                at += length
        return sorted(notes, key=lambda n: (n.onset, n.pitch))

    def position(self, note: TruthNote) -> tuple[int, Fraction]:
        """(bar number, offset in the bar). The pickup bar is 0, the first full bar is 1."""
        if self.pickup and note.onset < self.pickup:
            return 0, note.onset + self.bar_length - self.pickup
        since = note.onset - self.pickup
        return 1 + int(since // self.bar_length), since % self.bar_length

    def perform(self, humanize: float = 0.0, seed: int = 0, lead_in: float = 0.6) -> list[Note]:
        """Real-time notes. `humanize` in 0..1 adds timing, length and loudness variation."""
        return [note for note, _ in self.perform_parts(humanize, seed, lead_in)]

    def perform_parts(self, humanize: float = 0.0, seed: int = 0, lead_in: float = 0.6) -> list[tuple[Note, int]]:
        """The same performance as `perform`, each note with the voice it belongs to."""
        rng = random.Random(seed)
        seconds_per_quarter = 60.0 / self.qpm
        top_voice = 0
        out = []
        for n in self.truth():
            start = lead_in + float(n.onset) * seconds_per_quarter
            length = float(n.length) * seconds_per_quarter
            if humanize:
                start += rng.gauss(0, 0.012 * humanize)
                length *= 1 - rng.uniform(0.03, 0.2) * humanize
            else:
                length *= 0.95
            base = 92 if n.voice == top_voice else 72
            velocity = int(max(30, min(120, base + rng.gauss(0, 8 * humanize))))
            note = Note(start=max(0.0, start), end=start + max(0.06, length), pitch=n.pitch, velocity=velocity)
            out.append((note, n.voice))
        return sorted(out, key=lambda pair: (pair[0].start, pair[0].pitch))


def _repeat(pattern: str, times: int) -> str:
    return " ".join([pattern] * times)


PIECES: list[Piece] = [
    Piece(
        name="twinkle",
        key="C major",
        time_signature="4/4",
        qpm=100,
        voices=[
            "C4:1 C4:1 G4:1 G4:1 | A4:1 A4:1 G4:2 | F4:1 F4:1 E4:1 E4:1 | D4:1 D4:1 C4:2 |"
            "G4:1 G4:1 F4:1 F4:1 | E4:1 E4:1 D4:2 | G4:1 G4:1 F4:1 F4:1 | E4:1 E4:1 D4:2",
            "C3+G3:2 C3+G3:2 | F3+A3:2 C3+G3:2 | F3+A3:2 C3+G3:2 | G2+G3:2 C3+G3:2 |"
            "C3+G3:2 F3+A3:2 | C3+G3:2 G2+G3:2 | C3+G3:2 F3+A3:2 | C3+G3:2 G2+G3:2",
        ],
    ),
    Piece(
        name="ode_to_joy",
        key="D major",
        time_signature="4/4",
        qpm=120,
        voices=[
            "F#4:1 F#4:1 G4:1 A4:1 | A4:1 G4:1 F#4:1 E4:1 | D4:1 D4:1 E4:1 F#4:1 | F#4:3/2 E4:1/2 E4:2 |"
            "F#4:1 F#4:1 G4:1 A4:1 | A4:1 G4:1 F#4:1 E4:1 | D4:1 D4:1 E4:1 F#4:1 | E4:3/2 D4:1/2 D4:2",
            "D3+A3:4 | A2+E3:4 | D3+A3:4 | A2+E3:4 | D3+A3:4 | A2+E3:4 | D3+A3:2 G2+D3:2 | A2+E3:2 D3+A3:2",
        ],
    ),
    Piece(
        name="minuet_in_g",
        key="G major",
        time_signature="3/4",
        qpm=120,
        voices=[
            "D5:1 G4:1/2 A4:1/2 B4:1/2 C5:1/2 | D5:1 G4:1 G4:1 | E5:1 C5:1/2 D5:1/2 E5:1/2 F#5:1/2 |"
            "G5:1 G4:1 G4:1 | C5:1 D5:1/2 C5:1/2 B4:1/2 A4:1/2 | B4:1 C5:1/2 B4:1/2 A4:1/2 G4:1/2 |"
            "F#4:1 G4:1/2 A4:1/2 B4:1/2 G4:1/2 | A4:3",
            "G3+B3:2 A3:1 | B3:3 | C4:3 | B3:3 | A3:3 | G3:3 | D4:1 B3:1 G3:1 | D4:1 D3:1/2 C4:1/2 B3:1/2 A3:1/2",
        ],
    ),
    Piece(
        name="greensleeves",
        key="A minor",
        time_signature="6/8",
        qpm=90,  # dotted quarter = 60
        pickup=Fraction(1, 2),
        voices=[
            "A4:1/2 | C5:1 D5:1/2 E5:3/4 F5:1/4 E5:1/2 | D5:1 B4:1/2 G4:3/4 A4:1/4 B4:1/2 |"
            "C5:1 A4:1/2 A4:3/4 G#4:1/4 A4:1/2 | B4:1 G#4:1/2 E4:1 A4:1/2 |"
            "C5:1 D5:1/2 E5:3/4 F5:1/4 E5:1/2 | D5:1 B4:1/2 G4:3/4 A4:1/4 B4:1/2 |"
            "C5:3/4 B4:1/4 A4:1/2 G#4:3/4 F#4:1/4 G#4:1/2 | A4:3/2 A4:1",
            "r:1/2 | A2+E3:3 | G2+D3:3 | A2+E3:3 | E2+B2:3 | A2+E3:3 | G2+D3:3 | A2+E3:3/2 E2+B2:3/2 | A2+E3:5/2",
        ],
    ),
    Piece(
        name="amazing_grace",
        key="G major",
        time_signature="3/4",
        qpm=90,
        pickup=Fraction(1),
        voices=[
            "D4:1 | G4:2 B4:1/2 G4:1/2 | B4:2 A4:1 | G4:2 E4:1 | D4:2 D4:1 |"
            "G4:2 B4:1/2 G4:1/2 | B4:2 A4:1 | D5:3 | D5:2",
            "r:1 | G2+D3:3 | G2+D3:3 | C3+G3:3 | G2+D3:3 | G2+D3:3 | E3+B3:3 | D3+A3:3 | D3+A3:2",
        ],
    ),
    Piece(
        name="fur_elise",
        key="A minor",
        time_signature="3/8",
        qpm=60,  # eighth = 120
        pickup=Fraction(1, 2),
        voices=[
            "E5:1/4 D#5:1/4 | E5:1/4 D#5:1/4 E5:1/4 B4:1/4 D5:1/4 C5:1/4 | A4:1/2 r:1/4 C4:1/4 E4:1/4 A4:1/4 |"
            "B4:1/2 r:1/4 E4:1/4 G#4:1/4 B4:1/4 | C5:1/2 r:1/4 E4:1/4 E5:1/4 D#5:1/4 |"
            "E5:1/4 D#5:1/4 E5:1/4 B4:1/4 D5:1/4 C5:1/4 | A4:1/2 r:1/4 C4:1/4 E4:1/4 A4:1/4 |"
            "B4:1/2 r:1/4 E4:1/4 C5:1/4 B4:1/4 | A4:1",
            "r:1/2 | r:3/2 | A2:1/4 E3:1/4 A3:1/4 r:3/4 | E2:1/4 E3:1/4 G#3:1/4 r:3/4 | A2:1/4 E3:1/4 A3:1/4 r:3/4 |"
            "r:3/2 | A2:1/4 E3:1/4 A3:1/4 r:3/4 | E2:1/4 E3:1/4 G#3:1/4 r:3/4 | A2:1/4 E3:1/4 A3:1/2",
        ],
    ),
    Piece(
        name="entertainer",
        key="C major",
        time_signature="2/4",
        qpm=84,
        pickup=Fraction(1, 2),
        voices=[
            "D4:1/4 D#4:1/4 | E4:1/4 C5:1/2 E4:1/4 C5:1/2 E4:1/4 C5:5/4 r:1/4 C5:1/4 D5:1/4 D#5:1/4 |"
            "E5:1/4 C5:1/4 D5:1/4 E5:1/2 B4:1/4 D5:1/2 | C5:3/2",
            "r:1/2 | C3:1/2 E3+G3+C4:1/2 G2:1/2 E3+G3+C4:1/2 | C3:1/2 E3+G3+C4:1/2 G2:1/2 E3+G3+C4:1/2 |"
            "G2:1/2 F3+G3+B3:1/2 D3:1/2 F3+G3+B3:1/2 | C3:1/2 E3+G3+C4:1/2 C3:1/2",
        ],
    ),
    Piece(
        name="jesu_joy",
        key="G major",
        time_signature="3/4",
        qpm=72,
        voices=[
            "r:1/3 G4:1/3 A4:1/3 B4:1/3 D5:1/3 C5:1/3 C5:1/3 E5:1/3 D5:1/3 |"
            "D5:1/3 G5:1/3 F#5:1/3 G5:1/3 D5:1/3 B4:1/3 G4:1/3 A4:1/3 B4:1/3 |"
            "C5:1/3 D5:1/3 E5:1/3 D5:1/3 C5:1/3 B4:1/3 A4:1/3 B4:1/3 G4:1/3 |"
            "F#4:1/3 G4:1/3 A4:1/3 D4:1/3 F#4:1/3 A4:1/3 C5:1/3 B4:1/3 A4:1/3",
            "G3:1 F#3:1 E3:1 | B2:1 D3:1 G3:1 | E3:1 C3:1 D3:1 | D3:1 D2:1 D3:1",
        ],
    ),
    Piece(
        name="bach_prelude_c",
        key="C major",
        time_signature="4/4",
        qpm=72,
        voices=[
            _repeat("r:1/2 G4:1/4 C5:1/4 E5:1/4 G4:1/4 C5:1/4 E5:1/4", 2) + " "
            + _repeat("r:1/2 A4:1/4 D5:1/4 F5:1/4 A4:1/4 D5:1/4 F5:1/4", 2) + " "
            + _repeat("r:1/2 G4:1/4 D5:1/4 F5:1/4 G4:1/4 D5:1/4 F5:1/4", 2) + " "
            + _repeat("r:1/2 G4:1/4 C5:1/4 E5:1/4 G4:1/4 C5:1/4 E5:1/4", 2),
            _repeat("r:1/4 E4:7/4", 2) + " " + _repeat("r:1/4 D4:7/4", 4) + " " + _repeat("r:1/4 E4:7/4", 2),
            _repeat("C4:2", 4) + " " + _repeat("B3:2", 2) + " " + _repeat("C4:2", 2),
        ],
    ),
]

BY_NAME = {p.name: p for p in PIECES}

# For benchmarks/violin.py: the melody (voice 0) is played on a violin, the rest on a piano.
# The pieces above whose top voice is a tune, and three written for this benchmark in the
# textures a violin with piano often has: a held melody over moving accompaniment, a waltz
# whose chords sound under long notes, and a tune that goes down to the open G string.
VIOLIN_PIECES: list[Piece] = [
    *(BY_NAME[name] for name in (
        "twinkle", "ode_to_joy", "minuet_in_g", "greensleeves", "amazing_grace", "fur_elise", "entertainer",
        "jesu_joy",
    )),
    Piece(
        name="held_over_arpeggios",
        key="C major",
        time_signature="4/4",
        qpm=76,
        voices=[
            "E5:4 | D5:2 C5:2 | B4:3 G4:1 | C5:4 | A4:2 B4:1 C5:1 | D5:3 E5:1 | C5:2 B4:2 | C5:4",
            "C3:1/2 G3:1/2 C4:1/2 E4:1/2 G4:1/2 E4:1/2 C4:1/2 G3:1/2 |"
            "G2:1/2 D3:1/2 G3:1/2 B3:1/2 D4:1/2 B3:1/2 G3:1/2 D3:1/2 |"
            "E2:1/2 B2:1/2 E3:1/2 G3:1/2 B3:1/2 G3:1/2 E3:1/2 B2:1/2 |"
            "C3:1/2 G3:1/2 C4:1/2 E4:1/2 G4:1/2 E4:1/2 C4:1/2 G3:1/2 |"
            "F2:1/2 C3:1/2 F3:1/2 A3:1/2 C4:1/2 A3:1/2 F3:1/2 C3:1/2 |"
            "G2:1/2 D3:1/2 G3:1/2 B3:1/2 D4:1/2 B3:1/2 G3:1/2 D3:1/2 |"
            "A2:1/2 E3:1/2 A3:1/2 C4:1/2 G2:1/2 D3:1/2 G3:1/2 B3:1/2 |"
            "C3:1/2 G3:1/2 C4:1/2 E4:1/2 G4:2",
        ],
    ),
    Piece(
        name="waltz_over_chords",
        key="G major",
        time_signature="3/4",
        qpm=132,
        voices=[
            "D5:3 | B4:2 G4:1 | A4:3 | F#4:2 A4:1 | G4:2 A4:1 | B4:2 C5:1 | D5:3 | G4:3",
            "G2:1 G3+B3+D4:1 G3+B3+D4:1 | G2:1 G3+B3+D4:1 G3+B3+D4:1 | D2:1 F#3+A3+C4:1 F#3+A3+C4:1 |"
            "D2:1 F#3+A3+C4:1 F#3+A3+C4:1 | G2:1 G3+B3+D4:1 G3+B3+D4:1 | C3:1 G3+C4+E4:1 G3+C4+E4:1 |"
            "D2:1 F#3+A3+C4:1 F#3+A3+C4:1 | G2:1 G3+B3+D4:2",
        ],
    ),
    Piece(
        name="down_to_open_g",
        key="D minor",
        time_signature="4/4",
        qpm=88,
        voices=[
            "D4:1 A3:1 F4:1 D4:1 | G3:2 A3:2 | Bb3:1 A3:1 G3:1 F4:1 | E4:2 A3:2 |"
            "D4:1 F4:1 A4:1 D5:1 | C5:1 A4:1 F4:1 D4:1 | E4:1 C#4:1 A3:1 B3:1/2 C#4:1/2 | D4:4",
            "D2+A2:4 | G2+D3:2 F2+C3:2 | G2+D3:4 | A2+E3:4 | D2+A2:4 | F2+C3:4 | A2+E3:4 | D2+A2:4",
        ],
    ),
]
VIOLIN_BY_NAME = {p.name: p for p in VIOLIN_PIECES}
