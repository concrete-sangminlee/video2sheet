"""Turn timed notes into written music: bars, note values, ties, rests and two piano staves.

A performance is a list of notes with start and end times in seconds. Written music
needs every note snapped to a position in a bar, given a note value, assigned to a
hand, spelled (F sharp or G flat) and split with ties wherever it would hide the
beat. This module does that and builds a music21 score ready for export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from .harmony import Key
from .notes import Note
from .rhythm import METERS, Meter

_SLOTS_PER_QUARTER = {"8th": 2, "16th": 4, "32nd": 8}
_NOTE_VALUES = [Fraction(4), Fraction(2), Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
_FINEST = Fraction(1, 8)  # a 32nd note, in quarter notes


@dataclass
class ScoreOptions:
    title: str = "Untitled"
    composer: str = ""
    finest: str = "16th"  # shortest note value to write: "8th", "16th" or "32nd"
    triplets: bool = True  # allow triplets where the playing calls for them
    arrangement: str = "piano"  # "piano" (two staves) or "melody" (top line only)
    split_pitch: int | None = None  # notes below this MIDI pitch go to the left hand; None = follow the music
    max_notes_per_hand: int = 4
    min_velocity: int = 0  # drop notes quieter than this (1-127)
    transpose: int = 0  # semitones
    pickup: bool | None = None  # write the opening as a pickup bar; None = decide from the music


@dataclass(frozen=True)
class Event:
    """A chord (or single note) in one staff. Times are quarter notes from the first bar line."""

    start: Fraction
    end: Fraction
    pitches: tuple[int, ...]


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
    bars: list[list[list[Segment]]]  # staff -> bar -> segments
    meter: Meter
    key: Key
    pickup: Fraction  # length of the pickup bar in quarter notes, 0 if none
    stats: dict = field(default_factory=dict)

    @property
    def quarter_bpm(self) -> float:
        return self.meter.bpm * float(self.meter.beat_quarters)

    def write_musicxml(self, path: Path) -> Path:
        self.stream.write("musicxml", fp=str(path))
        return path

    def write_midi(self, path: Path) -> Path:
        """The score as written (quantized), played back at a steady tempo."""
        import pretty_midi

        seconds_per_quarter = 60.0 / self.quarter_bpm
        midi = pretty_midi.PrettyMIDI(initial_tempo=self.quarter_bpm)
        for index, events in enumerate(self.staves):
            hand = pretty_midi.Instrument(program=0, name="Right hand" if index == 0 else "Left hand")
            for e in events:
                for pitch in e.pitches:
                    start = float(e.start - self._origin) * seconds_per_quarter
                    end = float(e.end - self._origin) * seconds_per_quarter
                    hand.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end))
            midi.instruments.append(hand)
        midi.write(str(path))
        return path

    @property
    def _origin(self) -> Fraction:
        starts = [e.start for events in self.staves for e in events]
        return min(starts) if starts else Fraction(0)


# ---------------------------------------------------------------------------
# Metric structure and the rules for splitting notes across it
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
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


def _writable(start: Fraction, end: Fraction, is_rest: bool, units: tuple[Fraction, ...]) -> bool:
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
    # Syncopation that readers know at sight: a note twice the length of the position it starts
    # on, straddling the next stronger pulse (eighth-quarter-eighth, quarter-half-quarter).
    return (
        start_level < len(units)
        and crossed == start_level - 1
        and length == 2 * units[start_level]
        and units[crossed] == 2 * units[start_level]
    )


@lru_cache(maxsize=None)
def split_span(start: Fraction, end: Fraction, is_rest: bool, time_signature: str) -> tuple[tuple[Fraction, Fraction], ...]:
    """Cut a span inside one bar into pieces that can each be written as a single symbol."""
    units = metric_units(time_signature)
    if _writable(start, end, is_rest, units):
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


def _cut_bar(
    spans: list[tuple[Fraction, Fraction, tuple[int, ...], bool, bool]], meter: Meter
) -> list[Segment]:
    """Split one bar's spans (start, end, pitches, tied in, tied out) into written segments."""
    beat = meter.beat_quarters
    boundaries = {p for start, end, *_ in spans for p in (start, end)}
    triplet_beats = {int(p // beat) for p in boundaries if (p / beat * 3).denominator == 1 and (p / beat).denominator == 3}

    segments: list[Segment] = []
    for start, end, pitches, tied_in, tied_out in spans:
        pieces: list[tuple[Fraction, Fraction]] = []
        cursor = start
        while cursor < end:
            index = int(cursor // beat)
            beat_end = (index + 1) * beat
            if index in triplet_beats:
                stop = min(end, beat_end)  # inside a triplet every span is one symbol
                pieces.append((cursor, stop))
                cursor = stop
            else:
                stop = end
                for other in sorted(triplet_beats):
                    if other > index and other * beat < end:
                        stop = other * beat
                        break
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


def _quantize(notes: list[Note], meter: Meter, options: ScoreOptions) -> tuple[list[tuple[Fraction, Fraction, Note]], dict]:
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

    triplet_beats: set[int] = set()
    if options.triplets and not meter.compound:
        for index in np.unique(beat_of):
            local = offset[beat_of == index]
            duple_error = local - np.round(local * slots) / slots
            triple_slot = np.round(local * 3)
            triple_error = local - triple_slot / 3
            duple_rms = float(np.sqrt(np.mean(duple_error**2)))
            triple_rms = float(np.sqrt(np.mean(triple_error**2)))
            # Two or more attacks that sit on thirds of the beat and badly on the even grid.
            if len(np.unique(triple_slot)) >= 2 and duple_rms > 0.035 and triple_rms < 0.6 * duple_rms:
                triplet_beats.add(int(index))

    def snap(position: float, index: int) -> Fraction:
        divisions = 3 if index in triplet_beats else slots
        return Fraction(index) + Fraction(int(round((position - index) * divisions)), divisions)

    quantized = []
    errors = []
    periods = np.diff(meter.beats)
    for note, start, end, index in zip(notes, starts, ends, beat_of):
        q_start = snap(float(start), int(index))
        end_index = int(np.floor(end + 1e-9))
        q_end = snap(float(end), end_index)
        smallest = Fraction(1, 3 if int(index) in triplet_beats else slots)
        if q_end <= q_start:
            q_end = q_start + smallest
        period = float(periods[int(np.clip(index, 0, len(periods) - 1))])
        errors.append(abs(float(start) - float(q_start)) * period)
        quantized.append((q_start * beat, q_end * beat, note))
    stats = {
        "triplet_beats": len(triplet_beats),
        "mean_timing_shift_ms": round(1000 * float(np.mean(errors)), 1) if errors else 0.0,
        "notes_moved_over_40ms": int(np.sum(np.array(errors) > 0.04)) if errors else 0,
    }
    return quantized, stats


def _split_thresholds(attack_pitches: list[list[int]], fixed: int | None) -> list[int]:
    """For each attack, the pitch below which notes belong to the left hand.

    Chosen so that each hand's notes fit under a hand, the split sits in gaps
    between notes, stays near middle C and does not jump about.
    """
    if fixed is not None:
        return [fixed] * len(attack_pitches)
    candidates = np.arange(43, 79)
    costs = np.zeros((len(attack_pitches), len(candidates)))
    for i, pitches in enumerate(attack_pitches):
        array = np.array(pitches)
        for j, threshold in enumerate(candidates):
            left, right = array[array < threshold], array[array >= threshold]
            cost = 0.04 * abs(threshold - 60)
            for hand in (left, right):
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


def _staff_events(
    attacks: list[tuple[Fraction, list[tuple[Fraction, Note]]]], keep: int, keep_top: bool, meter: Meter
) -> list[Event]:
    """One voice of chords. A chord lasts until the next attack, unless a real silence
    (a beat or more) follows it: where a recording's notes end is too vague to justify
    writing short rests inside a phrase."""
    beat = meter.beat_quarters
    part = beat / 3 if meter.compound else beat / 2  # the eighth note in 4/4 and in 6/8
    events = []
    for i, (start, members) in enumerate(attacks):
        unique: dict[int, tuple[Fraction, Note]] = {}
        for end, note in members:
            if note.pitch not in unique or end > unique[note.pitch][0]:
                unique[note.pitch] = (end, note)
        pitches = sorted(unique)
        if len(pitches) > keep:
            anchor = pitches[-1] if keep_top else pitches[0]
            others = sorted((p for p in pitches if p != anchor), key=lambda p: unique[p][1].velocity, reverse=True)
            pitches = sorted([anchor] + others[: keep - 1])
        end = max(unique[p][0] for p in pitches)
        end = max(start + part, -(-end // part) * part)  # a note before a silence ends on a part of the beat
        if i + 1 < len(attacks):
            following = attacks[i + 1][0]
            end = following if following - end < beat else end
        events.append(Event(start, end, tuple(pitches)))
    return events


def arrange(notes: list[Note], meter: Meter, options: ScoreOptions) -> tuple[list[list[Event]], dict]:
    """Quantize the notes and lay them out as one voice per staff."""
    notes = [n for n in notes if n.velocity >= options.min_velocity]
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
    thresholds = _split_thresholds([[n.pitch for _, n in members] for _, members in ordered], options.split_pitch)

    right: list[tuple[Fraction, list]] = []
    left: list[tuple[Fraction, list]] = []
    for (start, members), threshold in zip(ordered, thresholds):
        high = [m for m in members if m[1].pitch >= threshold]
        low = [m for m in members if m[1].pitch < threshold]
        if high:
            right.append((start, high))
        if low:
            left.append((start, low))

    if options.arrangement == "melody":
        source = right or left
        top = [(start, [max(members, key=lambda m: m[1].pitch)]) for start, members in source]
        staves = [_staff_events(top, 1, True, meter)]
    else:
        staves = [
            _staff_events(right, options.max_notes_per_hand, True, meter),
            _staff_events(left, options.max_notes_per_hand, False, meter),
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


def _clef_for(events: list[Event], default_treble: bool) -> str:
    pitches = [p for e in events for p in e.pitches]
    if not pitches:
        return "treble" if default_treble else "bass"
    median = float(np.median(pitches))
    if default_treble:
        return "bass" if median < 52 else "treble"
    return "treble" if median > 64 else "bass"


def build_score(notes: list[Note], meter: Meter, key: Key, options: ScoreOptions = ScoreOptions()) -> WrittenScore:
    """Write the notes out as sheet music under the given meter and key."""
    from music21 import chord, clef, duration, layout, metadata, meter as m21meter, note, pitch, stream, tempo, tie
    from music21 import key as m21key

    if options.finest not in _SLOTS_PER_QUARTER:
        raise ValueError(f'finest must be one of {sorted(_SLOTS_PER_QUARTER)}, not {options.finest!r}.')
    if options.arrangement not in ("piano", "melody"):
        raise ValueError(f'arrangement must be "piano" or "melody", not {options.arrangement!r}.')

    staves, stats = arrange(notes, meter, options)
    bar = meter.beats_per_bar * meter.beat_quarters
    origin = _first_bar(staves, meter)
    first = min(e.start for events in staves for e in events) - origin
    use_pickup = options.pickup if options.pickup is not None else (first >= bar / 2)
    pickup = bar - first if (use_pickup and first > 0) else Fraction(0)
    last = max(e.end for events in staves for e in events) - origin
    count = max(1, int(-(-last // bar)))
    bars = [_bars(events, origin, pickup, count, meter) for events in staves]

    def make_pitch(midi_pitch: int):
        letter, alter, octave = key.spell(midi_pitch)
        return pitch.Pitch(f"{letter}{'#' * alter}{'-' * -alter}{octave}")

    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = options.title
    score.metadata.composer = options.composer or " "
    parts = []
    ties = 0
    for staff_index, staff_bars in enumerate(bars):
        part = stream.PartStaff() if len(bars) > 1 else stream.Part()
        part.partName = "Piano" if len(bars) > 1 else "Melody"
        for index, segments in enumerate(staff_bars):
            measure = stream.Measure(number=index if pickup else index + 1)
            if index == 0:
                clef_name = _clef_for(staves[staff_index], default_treble=staff_index == 0)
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
            for segment in segments:
                length = duration.Duration(segment.end - segment.start)
                if not segment.pitches:
                    element = note.Rest()
                elif len(segment.pitches) == 1:
                    element = note.Note(make_pitch(segment.pitches[0]))
                else:
                    element = chord.Chord([make_pitch(p) for p in segment.pitches])
                element.duration = length
                if segment.pitches:
                    if segment.tie_from_previous and segment.tie_to_next:
                        element.tie = tie.Tie("continue")
                    elif segment.tie_to_next:
                        element.tie = tie.Tie("start")
                        ties += 1
                    elif segment.tie_from_previous:
                        element.tie = tie.Tie("stop")
                measure.insert(float(segment.start - shift), element)
            part.append(measure)
        parts.append(part)
        score.insert(0, part)
    if len(parts) > 1:
        score.insert(0, layout.StaffGroup(parts, name="Piano", abbreviation="", symbol="brace", barTogether=True))

    written = [p for events in staves for e in events for p in e.pitches]
    starts = [e.start - origin for events in staves for e in events]
    beat = meter.beat_quarters
    lengths = [s.end - s.start for staff in bars for b in staff for s in b if s.pitches]
    stats.update(
        {
            "measures": count,
            "pickup_quarters": float(pickup),
            "ties": ties,
            "attacks_on_the_beat": round(sum(1 for s in starts if s % beat == 0) / len(starts), 2),
            "attacks_on_bar_starts": round(sum(1 for s in starts if s % bar == 0) / len(starts), 2),
            "notes_outside_key": round(sum(1 for p in written if not key.in_scale(p)) / len(written), 2),
            "shortest_values_share": round(sum(1 for x in lengths if x <= beat / 4) / max(1, len(lengths)), 2),
            "range": [
                [min(p for e in events for p in e.pitches), max(p for e in events for p in e.pitches)] if events else None
                for events in staves
            ],
        }
    )
    return WrittenScore(stream=score, staves=staves, bars=bars, meter=meter, key=key, pickup=pickup, stats=stats)
