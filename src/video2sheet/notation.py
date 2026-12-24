"""Turn timed notes into written music: bars, note values, ties, rests and two piano staves.

A performance is a list of notes with start and end times in seconds. Written music
needs every note snapped to a position in a bar, given a note value, assigned to a
hand, spelled (F sharp or G flat) and split with ties wherever it would hide the
beat. This module does that and builds a music21 score ready for export.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np

from .harmony import _LETTERS, _STEP, Key
from .notes import Note
from .pulse import single_line
from .rhythm import METERS, Meter

_SLOTS_PER_QUARTER = {"8th": 2, "16th": 4, "32nd": 8}
_NOTE_VALUES = [Fraction(4), Fraction(2), Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
_SCALE = "CDEFGAB"
_FINEST = Fraction(1, 8)  # a 32nd note, in quarter notes
_HALFWAY_ROUNDS = 25  # rounds of fitting how often attacks sit halfway between two grid points, and how they waver
_HALFWAY_FLOOR = 0.02  # least spread of an attack about its grid point, as a share of the coarser grid's step
_HALFWAY_FEWEST = 8  # attacks needed to fit them; with fewer, each goes to its nearest grid point
VIOLIN_RANGE = (55, 100)  # G3, the open G string, to E7
_VIOLIN_PROGRAM = 40  # General MIDI


@dataclass
class ScoreOptions:
    title: str = "Untitled"
    composer: str = ""
    finest: str = "16th"  # shortest note value to write: "8th", "16th" or "32nd"
    triplets: bool = True  # allow triplets where the playing calls for them
    arrangement: str = "piano"  # "piano" (two staves), "melody" (top line only) or "violin" (top line, violin range)
    split_pitch: int | None = None  # notes below this MIDI pitch go to the left hand; None = follow the music
    max_notes_per_hand: int = 4
    voices: int = 2  # 2 = give a note that is held under (or over) moving notes its own voice; 1 = never
    min_velocity: int = 0  # drop notes quieter than this (1-127)
    transpose: int = 0  # semitones
    pickup: bool | None = None  # write the opening as a pickup bar; None = decide from the music


@dataclass(frozen=True)
class Event:
    """A chord (or single note) in one staff. Times are quarter notes from the first bar line."""

    start: Fraction
    end: Fraction
    pitches: tuple[int, ...]
    voice: int = 0  # 1 = the lower of two voices on the staff


@dataclass(frozen=True)
class Segment:
    """One written symbol: a note, chord or rest that fits in a bar without hiding the beat."""

    start: Fraction  # quarter notes from the start of its bar
    end: Fraction
    pitches: tuple[int, ...]  # empty for a rest
    tie_from_previous: bool = False
    tie_to_next: bool = False


@dataclass
class WrittenScore:
    stream: object  # music21.stream.Score
    staves: list[list[Event]]
    bars: list[list[list[Segment]]]  # staff -> bar -> segments (the only voice, or the upper of two)
    meter: Meter
    key: Key
    pickup: Fraction  # length of the pickup bar in quarter notes, 0 if none
    stats: dict = field(default_factory=dict)
    second: list[list[list[Segment] | None]] = field(default_factory=list)  # staff -> bar -> lower voice, if any
    instrument: str = "piano"  # "piano" or "violin": the sound of the score's MIDI file

    @property
    def quarter_bpm(self) -> float:
        return self.meter.bpm * float(self.meter.beat_quarters)

    @property
    def voices(self) -> list[list[list[list[Segment] | None]]]:
        """staff -> voice -> bar -> segments. A second voice has None in the bars where it is not used."""
        return [
            [staff_bars, self.second[index]] if index < len(self.second) else [staff_bars]
            for index, staff_bars in enumerate(self.bars)
        ]

    def write_musicxml(self, path: Path) -> Path:
        self.stream.write("musicxml", fp=str(path))
        return path

    def played(self) -> list[list[tuple[float, float, int]]]:
        """Each staff's notes as written (quantized), at a steady tempo: (start s, end s, pitch)."""
        seconds_per_quarter = 60.0 / self.quarter_bpm
        return [
            [(float(e.start - self._origin) * seconds_per_quarter, float(e.end - self._origin) * seconds_per_quarter,
              pitch) for e in events for pitch in e.pitches]
            for events in self.staves
        ]

    def write_midi(self, path: Path) -> Path:
        """The score as written (quantized), played back at a steady tempo."""
        import pretty_midi

        midi = pretty_midi.PrettyMIDI(initial_tempo=self.quarter_bpm)
        for index, notes in enumerate(self.played()):
            if self.instrument == "violin":
                hand = pretty_midi.Instrument(program=_VIOLIN_PROGRAM, name="Violin")
            else:
                hand = pretty_midi.Instrument(program=0, name="Right hand" if index == 0 else "Left hand")
            hand.notes.extend(pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end)
                              for start, end, pitch in notes)
            midi.instruments.append(hand)
        # The file starts with the first note: where that is inside a bar, its first bar is what is left.
        times = self.bar_times()
        count, unit = map(int, self.meter.time_signature.split("/"))
        if len(times) > 1:
            opening = Fraction(times[1] * self.quarter_bpm / 60).limit_denominator(16)
            if 0 < opening < Fraction(4 * count, unit) and (16 % opening.denominator == 0):
                below = max(4, 4 * opening.denominator)
                midi.time_signature_changes.append(pretty_midi.TimeSignature(int(opening * below / 4), below, 0.0))
            else:
                times = []
        start = times[1] if len(times) > 1 else 0.0
        midi.time_signature_changes.append(pretty_midi.TimeSignature(count, unit, start))
        minor = 12 if self.key.mode == "minor" else 0
        midi.key_signature_changes.append(pretty_midi.KeySignature(self.key.tonic + minor, 0.0))
        midi.write(str(path))
        return path

    def write_audio(self, path: Path) -> Path:
        """The score as written, played back as sound to check it by ear: MP3 (WAV without
        ffmpeg) next to `path`, whose suffix is replaced. Returns the file written."""
        from . import sound

        notes = [note for staff in self.played() for note in staff]
        samples, rate = sound.play(notes, self.instrument)
        return sound.write(samples, path, rate)

    def bar_times(self) -> list[float]:
        """When each written bar starts in the score played back (`played`, `write_audio`), in
        seconds. The sound starts with the first note, so a bar that begins before it starts at 0."""
        if not self.bars or not any(self.staves):
            return []
        origin = _first_bar(self.staves, self.meter)
        bar = self.meter.beats_per_bar * self.meter.beat_quarters
        seconds_per_quarter = 60.0 / self.quarter_bpm
        return [max(0.0, float(origin + index * bar - self._origin) * seconds_per_quarter)
                for index in range(len(self.bars[0]))]

    def bar_starts(self) -> list[tuple[int, float]]:
        """Each written bar's number and the time in the recording (seconds) of its bar line."""
        origin = _first_bar(self.staves, self.meter) if any(self.staves) else Fraction(0)
        bar = self.meter.beats_per_bar * self.meter.beat_quarters
        beats = np.asarray(self.meter.beats, dtype=float)
        first = 0 if self.pickup else 1
        out = []
        for index in range(len(self.bars[0]) if self.bars else 0):
            position = float((origin + index * bar) / self.meter.beat_quarters)
            out.append((first + index, float(np.interp(position, np.arange(len(beats)), beats))))
        return out

    @property
    def _origin(self) -> Fraction:
        starts = [e.start for events in self.staves for e in events]
        return min(starts) if starts else Fraction(0)


# ---------------------------------------------------------------------------
# Metric structure and the rules for splitting notes across it
# ---------------------------------------------------------------------------


@cache
def metric_units(time_signature: str) -> tuple[Fraction, ...]:
    """Lengths, in quarter notes, of the nested units of a bar, largest first.

    4/4 gives bar (4), half bar (2), beat (1), then 1/2, 1/4, 1/8.
    6/8 gives bar (3), beat (3/2), eighth (1/2), then 1/4, 1/8.
    """
    per_bar, beat, compound = METERS[time_signature]
    units = [per_bar * beat]
    if per_bar in (4, 6):
        units.append(units[0] / 2)
    units.append(beat)
    unit = beat / 3 if compound else beat / 2
    while unit >= _FINEST:
        units.append(unit)
        unit /= 2
    return tuple(units)


def _level(position: Fraction, units: tuple[Fraction, ...]) -> int:
    """Index of the largest unit that starts at this position (len(units) if none does)."""
    for index, unit in enumerate(units):
        if position % unit == 0:
            return index
    return len(units)


def _simple(length: Fraction, dotted: bool = True) -> bool:
    """Can one note value (optionally dotted) show this length?"""
    return any(length == value or (dotted and length == value * Fraction(3, 2)) for value in _NOTE_VALUES)


def _strongest_inside(start: Fraction, end: Fraction, units: tuple[Fraction, ...]) -> tuple[int, list[Fraction]]:
    """Level and positions of the strongest unit boundaries strictly inside (start, end)."""
    for index, unit in enumerate(units):
        first = (start // unit + 1) * unit
        if first < end:
            points = []
            while first < end:
                points.append(first)
                first += unit
            return index, points
    return len(units), []


def _writable(start: Fraction, end: Fraction, is_rest: bool, units: tuple[Fraction, ...], beat: Fraction) -> bool:
    length = end - start
    start_level = _level(start, units)
    crossed, _ = _strongest_inside(start, end, units)

    # A unit that divides in three (the beat in 6/8) is only crossed by notes that fill whole units.
    for index in range(len(units) - 1):
        if units[index] == 3 * units[index + 1]:
            unit = units[index]
            if (start // unit + 1) * unit < end and (start % unit or end % unit):
                return False

    if is_rest:
        on_ternary_unit = any(
            length == units[i] and units[i] == 3 * units[i + 1] for i in range(len(units) - 1)
        )
        if not (_simple(length, dotted=False) or on_ternary_unit):
            return False
        return crossed > start_level or crossed == len(units)

    if not _simple(length):
        return False
    if crossed >= start_level:
        return True
    if start_level == len(units):
        return False
    here = units[start_level]
    # Syncopation that readers know at sight: a note twice the length of the position it starts
    # on, straddling the next stronger pulse (eighth-quarter-eighth, quarter-half-quarter).
    if crossed == start_level - 1 and length == 2 * here and units[crossed] == 2 * here:
        return True
    # A dotted rhythm turned round, inside one beat: a short note or rest, then a dotted
    # note that runs to the end of the beat (sixteenth, dotted eighth).
    return length == 3 * here and 4 * here in units and 4 * here <= beat and end % (4 * here) == 0


@cache
def split_span(
    start: Fraction, end: Fraction, is_rest: bool, time_signature: str
) -> tuple[tuple[Fraction, Fraction], ...]:
    """Cut a span inside one bar into pieces that can each be written as a single symbol."""
    units = metric_units(time_signature)
    if _writable(start, end, is_rest, units, METERS[time_signature][1]):
        return ((start, end),)
    _, points = _strongest_inside(start, end, units)
    if not points:
        return ((start, end),)
    best = None
    for point in reversed(points):  # try the latest cut first: it keeps the longest value in front
        pieces = split_span(start, point, is_rest, time_signature) + split_span(point, end, is_rest, time_signature)
        if best is None or len(pieces) < len(best):
            best = pieces
    return best


def _triplet_groups(boundaries: set[Fraction], beat: Fraction) -> list[tuple[Fraction, Fraction]]:
    """Where in a bar triplets are written, in order: over a beat, or over half of one where the
    beat is a half note (three eighths in the time of a quarter)."""
    groups = set()
    for p in boundaries:
        if (p / beat).denominator % 3:
            continue
        first, length = p // beat * beat, beat
        if beat == 2 and (first + 1 in boundaries or (p / beat).denominator == 6):
            first, length = Fraction(p // 1), Fraction(1)
        groups.add((first, first + length))
    return sorted(groups)


def _cut_bar(
    spans: list[tuple[Fraction, Fraction, tuple[int, ...], bool, bool]], meter: Meter
) -> list[Segment]:
    """Split one bar's spans (start, end, pitches, tied in, tied out) into written segments."""
    beat = meter.beat_quarters
    boundaries = {p for start, end, *_ in spans for p in (start, end)}
    triplets = _triplet_groups(boundaries, beat)

    segments: list[Segment] = []
    for start, end, pitches, tied_in, tied_out in spans:
        pieces: list[tuple[Fraction, Fraction]] = []
        cursor = start
        while cursor < end:
            inside = next((stop for first, stop in triplets if first <= cursor < stop), None)
            if inside is not None:
                stop = min(end, inside)  # inside a triplet every span is one symbol
                pieces.append((cursor, stop))
                cursor = stop
            else:
                stop = min([end, *(first for first, _ in triplets if first > cursor)])
                pieces.extend(split_span(cursor, stop, not pitches, meter.time_signature))
                cursor = stop
        for i, (a, b) in enumerate(pieces):
            segments.append(
                Segment(
                    start=a,
                    end=b,
                    pitches=pitches,
                    tie_from_previous=bool(pitches) and (tied_in or i > 0),
                    tie_to_next=bool(pitches) and (tied_out or i < len(pieces) - 1),
                )
            )
    return segments


# ---------------------------------------------------------------------------
# Quantizing and arranging
# ---------------------------------------------------------------------------


def _halfway_odds(places: np.ndarray) -> tuple[float, float] | None:
    """How often attacks sit halfway between two points of the coarser grid (an odd sixteenth
    between two eighths), and how far they waver about where they sit, in steps of that grid:
    each attack is taken to be on a point or halfway, with the same spread, and the two are
    fitted to the attacks. A player's timing wavers, so an eighth played a little late lands
    near a sixteenth; where the music has few sixteenths and the timing wavers widely, an
    attack is written halfway only close to it. None when there are too few attacks."""
    places = places - np.floor(places)
    if len(places) < _HALFWAY_FEWEST:
        return None
    on, half = np.minimum(places, 1 - places), np.abs(places - 0.5)
    share, spread = 0.25, 0.1
    for _ in range(_HALFWAY_ROUNDS):
        odds = np.log(share / (1 - share)) + (on**2 - half**2) / (2 * spread**2)
        weight = 1 / (1 + np.exp(-np.clip(odds, -50, 50)))
        share = float(np.clip(weight.mean(), 1e-3, 1 - 1e-3))
        spread = max(_HALFWAY_FLOOR, float(np.sqrt(np.mean(weight * half**2 + (1 - weight) * on**2))))
    return share, spread


def _sits_halfway(place: float, share: float, spread: float) -> bool:
    """Whether an attack at `place` (0 to 1 between two points of the coarser grid) is more
    likely halfway than on a point, given how often attacks sit halfway and how they waver."""
    on, half = min(place, 1 - place), abs(place - 0.5)
    return float(np.log(share / (1 - share))) + (on**2 - half**2) / (2 * spread**2) > 0


_SWING_SHARE = 0.18  # of the beats with an attack, in thirds, from which two attacks alone make a triplet


def _quantize(
    notes: list[Note], meter: Meter, options: ScoreOptions
) -> tuple[list[tuple[Fraction, Fraction, Note]], dict]:
    """Snap note starts and ends to the grid. Returns (start, end, note) in quarter notes."""
    beat = meter.beat_quarters
    slots = _SLOTS_PER_QUARTER[options.finest] * beat
    if slots.denominator != 1 or slots < 1:
        slots = Fraction(max(1, round(slots)))
    slots = int(slots)

    starts = meter.position(np.array([n.start for n in notes]))
    ends = meter.position(np.array([n.end for n in notes]))
    beat_of = np.floor(starts + 0.5 / slots).astype(int)
    offset = starts - beat_of

    def in_threes(local: np.ndarray, steps: int, fewest: int = 2) -> bool:
        """Whether attacks (at least `fewest`) sit on thirds of the beat and badly on the even grid."""
        triple_slot = np.round(local * 3)
        duple_rms = float(np.sqrt(np.mean((local - np.round(local * steps) / steps) ** 2)))
        triple_rms = float(np.sqrt(np.mean((local - triple_slot / 3) ** 2)))
        return len(np.unique(triple_slot)) >= fewest and duple_rms > 0.035 and triple_rms < 0.6 * duple_rms

    triplet_beats: set[int] = set()
    triplet_halves: set[int] = set()  # where the beat is a half note, its quarters with three eighths struck in one
    half_of = np.floor(2 * starts + 1 / slots).astype(int)
    if options.triplets and not meter.compound:
        threes = {int(i) for i in np.unique(beat_of) if in_threes(offset[beat_of == i], slots)}
        # Two attacks may only be uneven: they are a triplet near one struck in full, or where the
        # piece has many (a swing).
        full = {i for i in threes if len(np.unique(np.round(offset[beat_of == i] * 3))) >= 3}
        many = len(threes) >= _SWING_SHARE * len(np.unique(beat_of))
        triplet_beats = threes if many else {i for i in threes if full & set(range(i - 4, i + 5))}
        if beat == 2:
            triplet_halves = {
                int(i) for i in np.unique(half_of)
                if i // 2 not in triplet_beats and in_threes(2 * starts[half_of == i] - i, slots // 2, 3)
            }

    even = np.array(
        [i not in triplet_beats and h not in triplet_halves for i, h in zip(beat_of, half_of, strict=True)], dtype=bool
    )
    halfway = _halfway_odds(offset[even] * (slots // 2)) if slots % 2 == 0 else None

    def snap(position: float, index: int, half: int) -> Fraction:
        if half in triplet_halves:
            return Fraction(half, 2) + Fraction(int(round((2 * position - half) * 3)), 6)
        divisions = 3 if index in triplet_beats else slots
        step = int(round((position - index) * divisions))
        if halfway is not None and divisions == slots and step % 2:
            coarse = (position - index) * (slots // 2)
            if not _sits_halfway(coarse - np.floor(coarse), *halfway):
                step = 2 * int(round(coarse))
        return Fraction(index) + Fraction(step, divisions)

    quantized = []
    errors = []
    periods = np.diff(meter.beats)
    for note, start, end, index, half in zip(notes, starts, ends, beat_of, half_of, strict=True):
        q_start = snap(float(start), int(index), int(half))
        end_index = int(np.floor(end + 1e-9))
        q_end = snap(float(end), end_index, int(np.floor(2 * end + 1e-9)))
        smallest = Fraction(1, 3 if int(index) in triplet_beats else 6 if int(half) in triplet_halves else slots)
        if q_end <= q_start:
            q_end = q_start + smallest
        period = float(periods[int(np.clip(index, 0, len(periods) - 1))])
        errors.append(abs(float(start) - float(q_start)) * period)
        quantized.append((q_start * beat, q_end * beat, note))
    stats = {
        "triplet_beats": len(triplet_beats) + len(triplet_halves),
        "mean_timing_shift_ms": round(1000 * float(np.mean(errors)), 1) if errors else 0.0,
        "notes_moved_over_40ms": int(np.sum(np.array(errors) > 0.04)) if errors else 0,
    }
    return quantized, stats


def _split_thresholds(attack_pitches: list[list[int]], held_pitches: list[list[int]], fixed: int | None) -> list[int]:
    """For each attack, the pitch below which notes belong to the left hand.

    Chosen so that what each hand strikes, together with what it is still holding
    (`held_pitches`), fits under a hand; the split sits in gaps between notes, stays
    near middle C and does not jump about.
    """
    if fixed is not None:
        return [fixed] * len(attack_pitches)
    candidates = np.arange(43, 79)
    costs = np.zeros((len(attack_pitches), len(candidates)))
    for i, pitches in enumerate(attack_pitches):
        array = np.array(pitches)
        under_hands = np.array(pitches + held_pitches[i])
        for j, threshold in enumerate(candidates):
            cost = 0.04 * abs(threshold - 60)
            for hand in (under_hands[under_hands < threshold], under_hands[under_hands >= threshold]):
                if len(hand):
                    cost += 3.0 * max(0, int(hand.max() - hand.min()) - 12)
            cost += 0.15 * float(np.clip(3 - np.abs(array - (threshold - 0.5)), 0, None).sum())
            costs[i, j] = cost
    move = 0.25 * np.abs(candidates[:, None] - candidates[None, :])
    total = costs[0].copy()
    back = np.zeros(costs.shape, dtype=int)
    for i in range(1, len(costs)):
        via = total[:, None] + move
        back[i] = via.argmin(axis=0)
        total = via.min(axis=0) + costs[i]
    path = [int(total.argmin())]
    for i in range(len(costs) - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    return [int(candidates[j]) for j in reversed(path)]


_HOLD_SECONDS = 0.25  # a note must outlast the next attack by this much to count as held, not just legato
_EARLY_SECONDS = 0.15  # how far ahead of a violin's soft attack the accompaniment's attack may come
_JOIN_OVERLAP = 0.05  # seconds a note must sound under each of two joined line notes to be taken as under the join
_JOIN_GAP = 0.1  # seconds two line notes may lie apart and still be joined (a bow change, a legato move)
_JOIN_BELOW = 3  # semitones (a minor third) a note under a join lies below both line notes
_LATE_SLOTS = 0.85  # sixteenths from a beat within which a note standing alone is taken to be on it
_CHANGE_ON_BEAT = 0.1  # beats from a beat within which a faint bow change (Note.changes) starts a new note


def _staff_events(
    attacks: list[tuple[Fraction, list[tuple[Fraction, Note]]]],
    keep: int,
    keep_top: bool,
    meter: Meter,
    two_voices: bool = False,
) -> list[Event]:
    """The chords of one staff, in one voice or two.

    Where a recording's notes end is too vague to write short rests inside a phrase, so a
    chord normally lasts until the next attack unless a real silence (a beat or more)
    follows it. The exception is a note that plainly keeps sounding while others move:
    with `two_voices` it keeps its length and the staff gets a second voice for as long
    as that lasts.
    """
    beat = meter.beat_quarters
    part = beat / 3 if meter.compound else beat / 2  # the eighth note in 4/4 and in 6/8

    def round_up(value: Fraction) -> Fraction:
        return -(-value // part) * part

    chords: list[tuple[Fraction, dict[int, tuple[Fraction, Note]]]] = []
    for start, members in attacks:
        unique: dict[int, tuple[Fraction, Note]] = {}
        for end, note in members:
            if note.pitch not in unique or end > unique[note.pitch][0]:
                unique[note.pitch] = (end, note)
        pitches = sorted(unique)
        if len(pitches) > keep:
            anchor = pitches[-1] if keep_top else pitches[0]
            others = sorted((p for p in pitches if p != anchor), key=lambda p: unique[p][1].velocity, reverse=True)
            pitches = sorted([anchor, *others[:keep - 1]])
        chords.append((start, {p: unique[p] for p in pitches}))

    # Each attack becomes one span, or two when some of its notes are held past the next attack.
    spans: list[tuple[Fraction, Fraction, tuple[int, ...]]] = []
    for i, (start, chord) in enumerate(chords):
        following = following_seconds = None
        if i + 1 < len(chords):
            following = chords[i + 1][0]
            following_seconds = min(note.start for _, note in chords[i + 1][1].values())
        held = [
            p
            for p, (end, note) in chord.items()
            if two_voices
            and following is not None
            and end - following >= part
            and note.end - following_seconds >= _HOLD_SECONDS
        ]
        short = [p for p in chord if p not in held]
        if short:
            end = round_up(max(chord[p][0] for p in short))
            if following is not None and following - end < beat:
                # Fill the gap to the next attack, but do not carry a note that had stopped
                # over a beat it never reached: that would write a tie where there was a rest.
                boundary = -(-end // beat) * beat
                end = following if following <= boundary else boundary
            spans.append((start, end, tuple(short)))
        if held:
            spans.append((start, round_up(max(chord[p][0] for p in held)), tuple(held)))
    if not two_voices:
        return [Event(start, end, pitches) for start, end, pitches in spans]
    return _two_voices(spans)


def _two_voices(spans: list[tuple[Fraction, Fraction, tuple[int, ...]]]) -> list[Event]:
    """Share spans between two voices so that no voice sounds two things at once.

    A span goes to a voice that is silent when it starts. When both are busy, the one
    that would have ended sooner is cut short. Within each stretch where the two voices
    overlap, the higher one becomes the upper voice; everything else is one voice.
    """
    placed: list[list] = []  # [start, end, pitches, voice]
    current: list[int | None] = [None, None]  # index in `placed` of each voice's latest span

    def busy_until(voice: int) -> Fraction | None:
        return None if current[voice] is None else placed[current[voice]][1]

    def put(span: tuple, voice: int) -> None:
        start = span[0]
        if current[voice] is not None and placed[current[voice]][1] > start:
            placed[current[voice]][1] = start  # cut what was sounding there
        placed.append([span[0], span[1], span[2], voice])
        current[voice] = len(placed) - 1

    def height(pitches: tuple[int, ...]) -> float:
        return sum(pitches) / len(pitches)

    index = 0
    while index < len(spans):
        together = [spans[index]]
        if index + 1 < len(spans) and spans[index + 1][0] == spans[index][0]:
            together.append(spans[index + 1])
        index += len(together)
        start = together[0][0]
        if len(together) == 2:
            # Short and held notes struck together: one voice each, keeping each voice near where it was.
            def distance(span: tuple, voice: int) -> float:
                latest = current[voice]
                return 0.0 if latest is None else abs(height(span[2]) - height(placed[latest][2]))

            straight = distance(together[0], 0) + distance(together[1], 1)
            crossed = distance(together[0], 1) + distance(together[1], 0)
            first = 0 if straight <= crossed else 1
            put(together[0], first)
            put(together[1], 1 - first)
            continue
        free = [v for v in (0, 1) if busy_until(v) is None or busy_until(v) <= start]
        if free:
            voice = free[0]
        else:
            voice = 0 if busy_until(0) <= busy_until(1) else 1
        put(together[0], voice)

    placed = [span for span in placed if span[1] > span[0]]
    placed.sort(key=lambda span: (span[0], span[3]))
    events: list[Event] = []
    stretch: list[list] = []
    stretch_end: Fraction | None = None

    def close() -> None:
        voices = {span[3] for span in stretch}
        upper = 0
        if len(voices) == 2:
            mean = {
                v: sum(height(span[2]) for span in stretch if span[3] == v)
                / sum(1 for span in stretch if span[3] == v)
                for v in voices
            }
            upper = 0 if mean[0] >= mean[1] else 1
        for start, end, pitches, voice in stretch:
            events.append(Event(start, end, tuple(sorted(pitches)), 0 if (len(voices) == 1 or voice == upper) else 1))

    for span in placed:
        if stretch and span[0] >= stretch_end:
            close()
            stretch = []
        stretch.append(span)
        stretch_end = span[1] if len(stretch) == 1 else max(stretch_end, span[1])
    if stretch:
        close()
    return sorted(events, key=lambda e: (e.start, e.voice))


def _split_at_bow_changes(notes: list[Note], meter: Meter) -> list[Note]:
    """Play a note anew at each faint bow change it holds that falls on a beat. A repeated note
    is bowed on a beat; a held note's sound wavers in a room, and a long note's swell may look
    like a change, anywhere, so a change off the beat stays part of the held note."""
    split = []
    for n in notes:
        cuts = [
            t for t in n.changes
            if meter.beats[0] <= t <= meter.beats[-1]
            and abs((p := float(meter.position(t))) - round(p)) <= _CHANGE_ON_BEAT
        ]
        edges = [n.start, *cuts, n.end]
        split.extend(Note(a, b, n.pitch, n.velocity) for a, b in pairwise(edges) if b > a)
    return split


def arrange(notes: list[Note], meter: Meter, options: ScoreOptions) -> tuple[list[list[Event]], dict]:
    """Quantize the notes and lay them out on the staves."""
    notes = [n for n in _split_at_bow_changes(notes, meter) if n.velocity >= options.min_velocity]
    if options.transpose:
        notes = [Note(n.start, n.end, n.pitch + options.transpose, n.velocity) for n in notes]
        notes = [n for n in notes if 21 <= n.pitch <= 108]
    if not notes:
        raise ValueError("No notes left to write. Lower min_velocity or check the transcription.")
    quantized, stats = _quantize(notes, meter, options)

    by_start: dict[Fraction, list[tuple[Fraction, Note]]] = {}
    for start, end, note in quantized:
        by_start.setdefault(start, []).append((end, note))
    ordered = sorted(by_start.items())
    # What is still plainly held when each attack arrives: a hand has to reach those notes too.
    part = meter.beat_quarters / (3 if meter.compound else 2)
    held: list[list[int]] = []
    sounding: list[tuple[Fraction, Note]] = []
    for start, members in ordered:
        now = min(n.start for _, n in members)
        sounding = [(end, n) for end, n in sounding if end - start >= part and n.end - now >= _HOLD_SECONDS]
        held.append([n.pitch for _, n in sounding])
        sounding.extend(members)
    thresholds = _split_thresholds([[n.pitch for _, n in members] for _, members in ordered], held, options.split_pitch)

    right: list[tuple[Fraction, list]] = []
    left: list[tuple[Fraction, list]] = []
    for (start, members), threshold in zip(ordered, thresholds, strict=True):
        high = [m for m in members if m[1].pitch >= threshold]
        low = [m for m in members if m[1].pitch < threshold]
        if high:
            right.append((start, high))
        if low:
            left.append((start, low))

    if options.arrangement in ("melody", "violin"):
        source = right or left
        if options.arrangement == "violin":
            # The violin reaches down to G3, below where the hands are usually split.
            # Alone, a line has no other part under it: its low notes are its own.
            alone = single_line([[n.pitch for _, n in members] for _, members in ordered], notes)
            reach = [
                (start, [m for m in members if alone or m[1].pitch >= min(threshold, VIOLIN_RANGE[0])])
                for (start, members), threshold in zip(ordered, thresholds, strict=True)
            ]
            source = [(start, members) for start, members in reach if members] or source
            top = _without_dips(_skyline(source, part, alone), ordered, meter.beat_quarters)
            top = _without_early_entries(top, ordered)
            top = _without_notes_under_joins(top, ordered)
        else:
            top = [(start, [max(members, key=lambda m: m[1].pitch)]) for start, members in source]
        if options.arrangement == "violin":
            top = _on_plain_places(top, meter, options)
            top, shift, raised = _into_violin_range(top)
            stats.update({"octave_shift": shift, "low_notes_raised": raised})
        staves = [_staff_events(top, 1, True, meter)]
    else:
        two = options.voices >= 2
        staves = [
            _staff_events(right, options.max_notes_per_hand, True, meter, two),
            _staff_events(left, options.max_notes_per_hand, False, meter, two),
        ]
    written = sum(len(e.pitches) for events in staves for e in events)
    stats.update({"notes_in": len(notes), "notes_written": written, "split_range": [min(thresholds), max(thresholds)]})
    return staves, stats


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------


def _first_bar(staves: list[list[Event]], meter: Meter) -> Fraction:
    """Position (quarter notes) of the bar line at or before the first note."""
    first = min(e.start for events in staves for e in events)
    bar = meter.beats_per_bar * meter.beat_quarters
    downbeat = (meter.downbeat % meter.beats_per_bar) * meter.beat_quarters
    return downbeat + ((first - downbeat) // bar) * bar


def _fermatas(staff_bars: list[list[Segment]], origin: Fraction, meter: Meter) -> set[tuple[int, int]]:
    """(bar, segment) of each note held through beats left out of the count (`Meter.held`):
    the note sounding there, or else the last one struck before it, at the end of its ties."""
    if not meter.held:
        return set()
    bar = meter.beats_per_bar * meter.beat_quarters
    laid = [
        (index, place, float(origin + index * bar + segment.start), segment)
        for index, segments in enumerate(staff_bars)
        for place, segment in enumerate(segments)
    ]
    marks = set()
    for time in meter.held:
        where = float(meter.position(time)) * float(meter.beat_quarters)
        chosen = None
        for number, (_, _, start, segment) in enumerate(laid):
            if start > where:
                break
            if segment.pitches:
                chosen = number
        while chosen is not None and laid[chosen][3].tie_to_next and chosen + 1 < len(laid):
            chosen += 1
        if chosen is not None:
            marks.add(laid[chosen][:2])
    return marks


def _bars(events: list[Event], origin: Fraction, pickup: Fraction, count: int, meter: Meter) -> list[list[Segment]]:
    """Lay one staff's events into bars, filling silences with rests."""
    bar = meter.beats_per_bar * meter.beat_quarters
    out = []
    for index in range(count):
        bar_start = origin + index * bar
        visible_from = bar - pickup if (index == 0 and pickup) else Fraction(0)
        spans = []
        cursor = visible_from
        for e in events:
            if e.end <= bar_start or e.start >= bar_start + bar:
                continue
            start = max(e.start - bar_start, Fraction(0))
            end = min(e.end - bar_start, bar)
            if start < cursor:
                start = cursor
            if end <= start:
                continue
            if start > cursor:
                spans.append((cursor, start, (), False, False))
            spans.append((start, end, e.pitches, e.start < bar_start, e.end > bar_start + bar))
            cursor = end
        if cursor < bar:
            spans.append((cursor, bar, (), False, False))
        if len(spans) == 1 and not spans[0][2] and not visible_from:
            out.append([Segment(Fraction(0), bar, ())])  # a whole-bar rest
        else:
            out.append(_cut_bar(spans, meter))
    return out


def _skyline(onsets: list[tuple[Fraction, list]], part: Fraction, alone: bool = False) -> list[tuple[Fraction, list]]:
    """One line through the onsets: the highest note of each, except where the line's note
    is still plainly held and everything new is lower (the accompaniment moving under it). Where
    the line is `alone` nothing moves under it: its last note only rings on, in the room or on
    its string, and a lower note is the line's next one."""
    line: list[tuple[Fraction, list]] = []
    for start, members in onsets:
        top = max(members, key=lambda m: m[1].pitch)
        if line and not alone:
            end, note = line[-1][1][0]
            now = min(m[1].start for m in members)
            if top[1].pitch < note.pitch and end - start >= part and note.end - now >= _HOLD_SECONDS:
                continue
        line.append((start, [top]))
    return line


def _without_dips(
    line: list[tuple[Fraction, list]], onsets: list[tuple[Fraction, list]], beat: Fraction
) -> list[tuple[Fraction, list]]:
    """Leave out the accompaniment's notes that the line picked up while the violin rested: a
    short note (half a beat at most) an octave or more below the note before it, and below the
    one after, where notes outside the line are played within a beat of it. A solo line's
    string crossings have nothing played around them, so they stay."""
    chosen = {id(members[0][1]) for _, members in line}
    others = [start for start, members in onsets if any(id(n) not in chosen for _, n in members)]
    kept = []
    for index, (start, members) in enumerate(line):
        end, note = members[0]
        if 0 < index < len(line) - 1 and end - start <= beat / 2:
            before, after = line[index - 1][1][0][1].pitch, line[index + 1][1][0][1].pitch
            if before - note.pitch >= 12 and after - note.pitch >= 3 and any(abs(o - start) <= beat for o in others):
                continue
        kept.append((start, members))
    return kept


def _without_early_entries(
    line: list[tuple[Fraction, list]], onsets: list[tuple[Fraction, list]]
) -> list[tuple[Fraction, list]]:
    """Leave out an accompaniment's note that the line took because its chord was attacked a
    moment before the violin's note: the line's next note is higher, starts within a moment,
    and this one keeps sounding under it (a violin moves on from its note). The violin's note
    takes its place in the bar."""
    chords = {start: len(members) for start, members in onsets}
    kept: list[tuple[Fraction, list]] = []
    index = 0
    while index < len(line):
        start, members = line[index]
        note = members[0][1]
        if index + 1 < len(line) and chords.get(start, 1) >= 2:
            following = line[index + 1][1][0][1]
            if (
                following.pitch > note.pitch
                and 0 < following.start - note.start <= _EARLY_SECONDS
                and note.end - following.start >= _HOLD_SECONDS
            ):
                kept.append((start, line[index + 1][1]))
                index += 2
                continue
        kept.append((start, members))
        index += 1
    return kept


def _without_notes_under_joins(
    line: list[tuple[Fraction, list]], onsets: list[tuple[Fraction, list]]
) -> list[tuple[Fraction, list]]:
    """Leave out an accompaniment's note that the line took where it sounds under the join of
    two of the violin's notes: it starts while the note before is still sounding and goes on
    after the next one starts, the two follow each other without a gap, it lies a minor third
    or more below both, and another part sounds through its start. Winds or strings in the
    violin's register move under its notes like this; a violin playing one line cannot."""
    in_line = {id(members[0][1]) for _, members in line}
    others = [n for _, members in onsets for _, n in members if id(n) not in in_line]
    kept: list[tuple[Fraction, list]] = []
    for index, (start, members) in enumerate(line):
        if kept and index + 1 < len(line):
            note, before, after = members[0][1], kept[-1][1][0][1], line[index + 1][1][0][1]
            if (
                min(before.pitch, after.pitch) - note.pitch >= _JOIN_BELOW
                and before.end - note.start >= _JOIN_OVERLAP
                and note.end - after.start >= _JOIN_OVERLAP
                and after.start - before.end <= _JOIN_GAP
                and any(o.start <= note.start - _JOIN_OVERLAP and o.end >= note.start + _JOIN_OVERLAP for o in others)
            ):
                continue
        kept.append((start, members))
    return kept


def _on_plain_places(
    line: list[tuple[Fraction, list]], meter: Meter, options: ScoreOptions
) -> list[tuple[Fraction, list]]:
    """Move an attack that stands alone a sixteenth before or after a beat onto the beat. Written
    sixteenths come next to one another or complete a dotted note, so another attack is a
    sixteenth away; an attack with none on either side is a note that entered a little late
    (after a breath, or a soft bow in a room), and would be written with a sixteenth rest or tie
    before a dotted note. Of 355,781 attacks in 6,390 folk tunes, 45 are written there."""
    slots = _SLOTS_PER_QUARTER[options.finest] * meter.beat_quarters
    if slots.denominator != 1 or slots % 2:
        return line
    step = meter.beat_quarters / slots
    starts = [start for start, _ in line]
    out = []
    for index, (start, members) in enumerate(line):
        place = start / step
        before = out[-1][0] if out else None
        after = starts[index + 1] if index + 1 < len(line) else None
        alone = (before is None or start - before > step) and (after is None or after - start > step)
        if place.denominator == 1 and place % 2 and alone:
            end, note = members[0]
            beats = [p for p in (start - step, start + step) if p % meter.beat_quarters == 0]
            if beats:
                played = float(meter.position(note.start)) * float(meter.beat_quarters)
                near = min(beats, key=lambda p: abs(float(p) - played))
                # One played squarely on the sixteenth is meant there: a syncopation, as in a song.
                if abs(float(near) - played) <= _LATE_SLOTS * float(step):
                    start = near
                    members = [(max(end, start + step), note)]
        out.append((start, members))
    return out


def _into_violin_range(line: list[tuple[Fraction, list]]) -> tuple[list[tuple[Fraction, list]], int, int]:
    """Move a single line into the violin's range.

    If more than a tenth of the notes do not fit, the whole line moves by the octave that
    leaves the fewest outside the range (the smaller move on a tie); a few stray notes do not
    move it. Then any note still below the open G string goes up an octave on its own.
    Returns the line, the move in semitones, and how many low notes were raised.
    """
    low, high = VIOLIN_RANGE
    pitches = [m[1].pitch for _, members in line for m in members]

    def outside(shift: int) -> int:
        return sum(not low <= p + shift <= high for p in pitches)

    shift = 0
    if outside(0) > len(pitches) / 10:
        shift = min((0, 12, -12, 24), key=outside)  # min keeps the first of equals
    raised = 0
    moved = []
    for start, members in line:
        placed = []
        for end, n in members:
            pitch = n.pitch + shift
            while pitch < low:
                pitch += 12
                raised += 1
            placed.append((end, Note(n.start, n.end, pitch, n.velocity)))
        moved.append((start, placed))
    return moved, shift, raised


def _plain_ending(events: list[Event], origin: Fraction, meter: Meter, final: Fraction | None) -> list[Event]:
    """End a staff's last note at its first written symbol where it would be tied to a shorter
    one inside the bar: how long it rang is no part of the rhythm."""
    if not events or events[-1].voice or (len(events) > 1 and events[-2].voice):
        return events
    last = events[-1]
    bar = meter.beats_per_bar * meter.beat_quarters
    line = origin + ((last.start - origin) // bar) * bar
    start, end = last.start - line, last.end - line
    if end >= bar or last.end == final or (start * 8).denominator != 1:
        return events
    pieces = split_span(start, end, False, meter.time_signature)
    if len(pieces) < 2 or pieces[0][1] - pieces[0][0] <= end - pieces[0][1]:
        return events
    return [*events[:-1], replace(last, end=line + pieces[0][1])]


def _spellings(segments: list[Segment], key: Key) -> list[tuple[str, int, int] | None]:
    """How to spell the single notes the key alone would spell wrong: a note outside the scale that
    rises a semitone is the raised note below (D, D sharp, E), not the lowered one it rises to."""
    found: list[tuple[str, int, int] | None] = [None] * len(segments)
    following: tuple[int, ...] = ()
    spelling: tuple[str, int, int] | None = None
    for index in range(len(segments) - 1, -1, -1):
        segment = segments[index]
        if not segment.tie_to_next:
            if segment.pitches != following:  # a repeated note keeps its name
                spelling = None
            if len(segment.pitches) == 1 and following == (segment.pitches[0] + 1,):
                pitch = segment.pitches[0]
                if not key.in_scale(pitch) and key.in_scale(pitch + 1):
                    letter, _, octave = key.spell(pitch + 1)
                    below = _SCALE[_SCALE.index(letter) - 1]
                    octave -= letter == "C"
                    alter = pitch - (12 * (octave + 1) + _STEP[below])
                    spelling = (below, alter, octave) if abs(alter) <= 1 else None
        found[index] = spelling
        if not segment.tie_from_previous:
            following = segment.pitches
    return found


def _show_accidentals(part, key: Key) -> None:
    """Print an accidental where the reader needs one: where a note differs from the key or from
    the last note on its line in the bar, and once more, as a reminder, in the bar after one that
    changed it. (music21 would repeat it on every return to the note within the bar.)"""
    from music21 import pitch as m21pitch

    in_key = {}
    for place in range(-1, 6):
        letter = _LETTERS[place + 1]
        in_key[letter] = 1 if key.fifths > place + 1 else (-1 if key.fifths < place - 5 else 0)
    changed_before: dict[tuple[str, int], int] = {}
    for measure in part.getElementsByClass("Measure"):
        now: dict[tuple[str, int], int] = {}
        for element in sorted(measure.recurse().notes, key=lambda e: e.getOffsetInHierarchy(measure)):
            tied_in = element.tie is not None and element.tie.type in ("stop", "continue")
            for p in element.pitches:
                line = (p.step, p.octave)
                alter = int(p.alter)
                usual = in_key[p.step]
                show = alter != now.get(line, usual) or (
                    line not in now and changed_before.get(line, usual) != usual
                )
                if tied_in:
                    show = False
                else:
                    now[line] = alter
                if p.accidental is None:
                    if not show:
                        continue
                    p.accidental = m21pitch.Accidental(alter)
                p.accidental.displayStatus = show
        changed_before = {line: alter for line, alter in now.items() if alter != in_key[line[0]]}


def _clef_for(events: list[Event], default_treble: bool) -> str:
    pitches = [p for e in events for p in e.pitches]
    if not pitches:
        return "treble" if default_treble else "bass"
    median = float(np.median(pitches))
    if default_treble:
        return "bass" if median < 52 else "treble"
    return "treble" if median > 64 else "bass"


def build_score(notes: list[Note], meter: Meter, key: Key, options: ScoreOptions | None = None) -> WrittenScore:
    """Write the notes out as sheet music under the given meter and key."""
    options = options if options is not None else ScoreOptions()
    from music21 import bar as barline
    from music21 import chord, clef, duration, expressions, layout, metadata, note, pitch, stream, tempo, tie
    from music21 import key as m21key
    from music21 import meter as m21meter

    if options.finest not in _SLOTS_PER_QUARTER:
        raise ValueError(f'finest must be one of {sorted(_SLOTS_PER_QUARTER)}, not {options.finest!r}.')
    if options.arrangement not in ("piano", "melody", "violin"):
        raise ValueError(f'arrangement must be "piano", "melody" or "violin", not {options.arrangement!r}.')

    staves, stats = arrange(notes, meter, options)
    bar = meter.beats_per_bar * meter.beat_quarters
    origin = _first_bar(staves, meter)
    # How long the last notes ring says more about the room and the pedal than about the
    # music, so nothing is written past the end of the bar in which the last note is struck.
    final = origin + ((max(e.start for events in staves for e in events) - origin) // bar + 1) * bar
    rung = [e.end for events in staves for e in events]
    staves = [[Event(e.start, min(e.end, final), e.pitches, e.voice) for e in events] for events in staves]
    first = min(e.start for events in staves for e in events) - origin
    use_pickup = options.pickup if options.pickup is not None else (first >= bar / 2)
    pickup = bar - first if (use_pickup and first > 0) else Fraction(0)
    rang = max(rung)
    struck = max(e.start for events in staves for e in events)
    if pickup and struck < final - pickup and rang <= final + meter.beat_quarters:
        final -= pickup  # the last bar and the pickup make one whole bar between them
        staves = [[Event(e.start, min(e.end, final), e.pitches, e.voice) for e in events] for events in staves]
    else:
        final = None
    staves = [_plain_ending(events, origin, meter, final) for events in staves]
    last = max(e.end for events in staves for e in events) - origin
    count = max(1, int(-(-last // bar)))
    bars = [_bars([e for e in events if e.voice == 0], origin, pickup, count, meter) for events in staves]
    second: list[list[list[Segment] | None]] = []
    for events in staves:
        lower = [e for e in events if e.voice == 1]
        laid = _bars(lower, origin, pickup, count, meter) if lower else [[] for _ in range(count)]
        second.append([segments if any(s.pitches for s in segments) else None for segments in laid])
    if final is not None and count > 1:
        short = final - origin - (count - 1) * bar
        for staff in bars + second:
            if staff[-1] is not None:
                staff[-1] = [s if s.end <= short else replace(s, end=short) for s in staff[-1] if s.start < short]

    def make_pitch(midi_pitch: int, spelling: tuple[str, int, int] | None = None):
        letter, alter, octave = spelling or key.spell(midi_pitch)
        return pitch.Pitch(f"{letter}{'#' * alter}{'-' * -alter}{octave}")

    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = options.title
    score.metadata.composer = options.composer or " "
    parts = []
    ties = 0
    fermatas = 0
    for staff_index, staff_bars in enumerate(bars):
        held = _fermatas(staff_bars, origin, meter)
        fermatas += len(held)
        part = stream.PartStaff() if len(bars) > 1 else stream.Part()
        part.partName = "Piano" if len(bars) > 1 else ("Violin" if options.arrangement == "violin" else "Melody")
        spelled = iter(_spellings([s for segments in staff_bars for s in segments], key))
        for index, segments in enumerate(staff_bars):
            measure = stream.Measure(number=index if pickup else index + 1)
            if index == 0:
                clef_name = (
                    "treble" if options.arrangement == "violin"
                    else _clef_for(staves[staff_index], default_treble=staff_index == 0)
                )
                measure.insert(0, clef.TrebleClef() if clef_name == "treble" else clef.BassClef())
                measure.insert(0, m21key.KeySignature(key.fifths))
                measure.insert(0, m21meter.TimeSignature(meter.time_signature))
                if staff_index == 0:
                    mark = tempo.MetronomeMark(
                        number=int(round(meter.bpm)), referent=duration.Duration(float(meter.beat_quarters))
                    )
                    measure.insert(0, mark)
            shift = segments[0].start if (index == 0 and pickup) else Fraction(0)
            if shift:
                measure.paddingLeft = float(shift)
            lower = second[staff_index][index]
            layers = [(segments, measure, None)]
            if lower is not None:
                # Two voices share the bar: stems up for the upper one, down for the lower.
                layers = [(segments, stream.Voice(id="1"), "up"), (lower, stream.Voice(id="2"), "down")]
            for voice_segments, container, stem in layers:
                for place, segment in enumerate(voice_segments):
                    spelling = next(spelled) if voice_segments is segments else None
                    if not segment.pitches:
                        element = note.Rest()
                    elif len(segment.pitches) == 1:
                        element = note.Note(make_pitch(segment.pitches[0], spelling))
                    else:
                        element = chord.Chord([make_pitch(p) for p in segment.pitches])
                    element.duration = duration.Duration(segment.end - segment.start)
                    if segment.pitches:
                        if stem:
                            element.stemDirection = stem
                        if segment.tie_from_previous and segment.tie_to_next:
                            element.tie = tie.Tie("continue")
                        elif segment.tie_to_next:
                            element.tie = tie.Tie("start")
                            ties += 1
                        elif segment.tie_from_previous:
                            element.tie = tie.Tie("stop")
                        if voice_segments is segments and (index, place) in held:
                            mark = expressions.Fermata()
                            mark.type, mark.placement = "upright", "above"  # over the staff, as parts print it
                            element.expressions.append(mark)
                    container.insert(float(segment.start - shift), element)
                if container is not measure:
                    measure.insert(0, container)
            part.append(measure)
        part.getElementsByClass(stream.Measure).last().rightBarline = barline.Barline("final")
        _show_accidentals(part, key)
        parts.append(part)
        score.insert(0, part)
    if len(parts) > 1:
        score.insert(0, layout.StaffGroup(parts, name="Piano", abbreviation="", symbol="brace", barTogether=True))

    written = [p for events in staves for e in events for p in e.pitches]
    starts = [e.start - origin for events in staves for e in events]
    beat = meter.beat_quarters
    lengths = [s.end - s.start for staff in bars + second for b in staff for s in b or [] if s.pitches]
    stats.update(
        {
            "measures": count,
            "pickup_quarters": float(pickup),
            "ties": ties,
            "fermatas": fermatas,
            "bars_with_two_voices": sum(1 for staff in second for b in staff if b is not None),
            "attacks_on_the_beat": round(sum(1 for s in starts if s % beat == 0) / len(starts), 2),
            "attacks_on_bar_starts": round(sum(1 for s in starts if s % bar == 0) / len(starts), 2),
            "notes_outside_key": round(sum(1 for p in written if not key.in_scale(p)) / len(written), 2),
            "shortest_values_share": round(sum(1 for x in lengths if x <= beat / 4) / max(1, len(lengths)), 2),
            "range": [
                [min(p for e in events for p in e.pitches), max(p for e in events for p in e.pitches)]
                if events
                else None
                for events in staves
            ],
        }
    )
    return WrittenScore(
        stream=score, staves=staves, bars=bars, meter=meter, key=key, pickup=pickup, stats=stats, second=second,
        instrument="violin" if options.arrangement == "violin" else "piano",
    )
