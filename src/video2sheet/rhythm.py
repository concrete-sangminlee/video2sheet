"""Find the beat, the meter and the bar lines of a performance from its notes.

The beat is followed through the performance attack by attack, letting the tempo
drift as a pianist's does (see pulse.py), once for each bar length. Each path is
then read in every way that makes musical sense - beats dividing in two or three,
the same pulse at twice or half the speed, the bar starting on another beat, bars
of three beats regrouped as two and the other way round - and the readings are
ranked by how well the notes fit them (heavy moments such as long notes, bass notes
and harmony changes on strong positions; the rhythm repeating bar by bar), with a
preference for the pulse and bar lines the tracker followed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from . import pulse
from .notes import Note

GROUP_WINDOW = 0.035  # notes starting this close together count as one attack

# time signature -> (beats per bar, quarter notes per beat, beats divide in 3)
METERS: dict[str, tuple[int, Fraction, bool]] = {
    "2/4": (2, Fraction(1), False),
    "3/4": (3, Fraction(1), False),
    "4/4": (4, Fraction(1), False),
    "5/4": (5, Fraction(1), False),
    "6/4": (6, Fraction(1), False),
    "2/2": (2, Fraction(2), False),
    "3/2": (3, Fraction(2), False),
    "3/8": (3, Fraction(1, 2), False),
    "6/8": (2, Fraction(3, 2), True),
    "9/8": (3, Fraction(3, 2), True),
    "12/8": (4, Fraction(3, 2), True),
}


def _unsupported(time_signature: str) -> str:
    return f"The time signature {time_signature} is not supported. Use one of: {', '.join(METERS)}."


@dataclass
class Attack:
    """All notes struck together."""

    time: float
    salience: float
    pitches: list[int]


@dataclass
class Meter:
    """One reading of the rhythm: where the beats and bar lines fall."""

    beats: np.ndarray  # beat times in seconds, extended to cover every note
    time_signature: str
    downbeat: int  # index into `beats` of a bar start
    bpm: float  # beats per minute, for the beat of this time signature
    score: float = 0.0
    details: dict = field(default_factory=dict)
    held: tuple[float, ...] = ()  # times of beats left out because a note was held through them (fermatas)

    @property
    def beats_per_bar(self) -> int:
        return METERS[self.time_signature][0]

    @property
    def beat_quarters(self) -> Fraction:
        return METERS[self.time_signature][1]

    @property
    def compound(self) -> bool:
        return METERS[self.time_signature][2]

    def position(self, time: float | np.ndarray) -> np.ndarray:
        """Seconds to beats (fractional index into `beats`)."""
        return np.interp(time, self.beats, np.arange(len(self.beats)))

    def written_as(self, time_signature: str) -> Meter:
        """The same beats and bar lines under another time signature, e.g. 3/4 written as 3/8."""
        if time_signature not in METERS:
            raise ValueError(_unsupported(time_signature))
        per_bar, _, compound = METERS[time_signature]
        if per_bar != self.beats_per_bar or compound != self.compound:
            raise ValueError(
                f"{time_signature} has a different beat pattern than {self.time_signature}; "
                "estimate the meter again with that time signature instead."
            )
        return replace(self, time_signature=time_signature, details=dict(self.details))

    def first_bar_line(self, after: float = 0.0) -> float:
        """Time of the first bar line at or just before `after` seconds (the music's first note)."""
        bar_lines = self.beats[self.downbeat % self.beats_per_bar :: self.beats_per_bar]
        later = bar_lines[bar_lines >= after - 0.05]
        return float(later[0] if len(later) else bar_lines[-1])

    def moved(self, beats: int) -> Meter:
        """The same beats with every bar line `beats` beats later (earlier if negative)."""
        downbeat = (self.downbeat + beats) % self.beats_per_bar
        return replace(self, downbeat=downbeat, details=dict(self.details))

    def realigned(self, at: float, beats: int, struck: np.ndarray) -> Meter:
        """The bar line nearest `at` seconds and every one after it moved `beats` beats later
        (earlier if negative); the bar lines before it stay where they are.

        A note held past its time (a fermata, a long breath) is counted as if in time, and from
        there on every bar line is out of step. Moving them later leaves out beats of the bar
        before, those farthest from any note struck (`struck`, in seconds): the beats the held
        note was counted with, kept in `held` so that the note is marked with a fermata.
        Moving them earlier adds a beat in the middle of the emptiest beats of that bar instead."""
        per_bar = self.beats_per_bar
        if not 0 < abs(beats) < per_bar:
            limit = "1 beat" if per_bar == 2 else f"1 to {per_bar - 1} beats"
            raise ValueError(f"Bar lines can be moved by {limit} in {self.time_signature}.")
        times = np.asarray(self.beats, dtype=float)
        lines = np.arange(self.downbeat % per_bar, len(times), per_bar)
        line = int(lines[np.argmin(np.abs(times[lines] - at))])
        if line < per_bar:  # no whole bar before it: every bar line moves
            return self.moved(beats)
        struck = np.asarray(struck, dtype=float)

        def emptiness(points: np.ndarray, spacing: np.ndarray) -> np.ndarray:
            if not len(struck):
                return np.full(len(points), np.inf)
            return np.min(np.abs(points[:, None] - struck[None, :]), axis=1) / spacing

        if beats > 0:
            window = np.arange(line - per_bar + 1, line + 1)  # after the bar line before, up to this one
            empty = emptiness(times[window], np.gradient(times)[window])
            order = sorted(range(len(window)), key=lambda i: (-empty[i], -i))
            left_out = window[order[:beats]]
            new_times = np.delete(times, left_out)
            held = tuple(sorted({*self.held, *(float(t) for t in times[left_out])}))
        else:
            starts = np.arange(line - per_bar, line)  # the beats of the bar before, as spans to the next beat
            middles = (times[starts] + times[starts + 1]) / 2
            empty = emptiness(middles, times[starts + 1] - times[starts])
            order = sorted(range(len(starts)), key=lambda i: (-empty[i], -i))
            new_times = np.sort(np.concatenate([times, middles[order[:-beats]]]))
            held = self.held
        return replace(self, beats=new_times, downbeat=self.downbeat % per_bar, details=dict(self.details), held=held)

    def compared_with(self, shown: Meter) -> str:
        """What changes on the page if this reading is written instead of `shown`, in a few words."""
        quarters, shown_quarters = self.bpm * float(self.beat_quarters), shown.bpm * float(shown.beat_quarters)
        if self.time_signature != shown.time_signature or abs(np.log2(quarters / shown_quarters)) > 0.06:
            return f"{self.time_signature} at {self.bpm:.0f} bpm"
        # The same beat: how far the bar lines move, in beats, measured in the middle of the music.
        bar_lines = self.beats[self.downbeat % self.beats_per_bar :: self.beats_per_bar]
        index = float(shown.position(bar_lines[len(bar_lines) // 2])) - shown.downbeat
        per_bar = shown.beats_per_bar
        shift = round(2 * (index % per_bar)) / 2 % per_bar
        later = shift if shift <= per_bar / 2 else shift - per_bar
        if later == 0:
            return "The same bar lines, with the beats placed differently"
        amount = abs(later)
        words = {0.5: "half a beat", 1: "one beat", 1.5: "one and a half beats", 2: "two beats"}
        return f"Bar lines {words.get(amount, f'{amount:g} beats')} {'later' if later > 0 else 'earlier'}"

    def summary(self, first_note: float = 0.0) -> dict:
        return {
            "time_signature": self.time_signature,
            "bpm": round(self.bpm, 1),
            "first_bar_line_s": round(self.first_bar_line(first_note), 2),
            "score": round(self.score, 3),
            **self.details,
        }


def attacks(notes: list[Note]) -> list[Attack]:
    """Group notes into attacks and rate how heavy each one sounds."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: n.start)
    median_duration = float(np.median([n.duration for n in ordered]))
    low_pitch = float(np.percentile([n.pitch for n in ordered], 25))
    groups: list[list[Note]] = [[ordered[0]]]
    for n in ordered[1:]:
        if n.start - groups[-1][0].start <= GROUP_WINDOW:
            groups[-1].append(n)
        else:
            groups.append([n])
    out = []
    for group in groups:
        longest = max(n.duration for n in group)
        length_term = float(np.clip(np.log2(max(longest, 1e-3) / max(median_duration, 1e-3)), 0, 2)) / 2
        chord_term = min(len(group) - 1, 3) / 3
        bass_term = 1.0 if min(n.pitch for n in group) <= low_pitch else 0.0
        loudness = float(np.mean([n.velocity for n in group])) / 127
        salience = (1.0 + length_term + 0.5 * chord_term + 0.75 * bass_term) * (0.5 + 0.5 * loudness)
        out.append(Attack(float(np.mean([n.start for n in group])), salience, [n.pitch for n in group]))
    return out


def extend_beats(beats: np.ndarray, start: float, end: float) -> tuple[np.ndarray, int]:
    """Continue the beat grid at its local tempo so it covers [start, end]. Also returns
    how many beats were added in front."""
    beats = list(beats)
    head = float(np.median(np.diff(beats[:5])))
    tail = float(np.median(np.diff(beats[-5:])))
    added = 0
    while beats[0] > start - head:
        beats.insert(0, beats[0] - head)
        added += 1
    while beats[-1] < end + tail:
        beats.append(beats[-1] + tail)
    return np.asarray(beats), added


def _beat_chroma(notes: list[Note], beats: np.ndarray) -> np.ndarray:
    """Pitch-class content of each beat, weighted by how long each note sounds in it."""
    chroma = np.zeros((len(beats) - 1, 12))
    for n in notes:
        first = max(0, int(np.searchsorted(beats, n.start, side="right")) - 1)
        last = min(len(beats) - 1, int(np.searchsorted(beats, n.end, side="left")))
        for k in range(first, last):
            overlap = min(n.end, beats[k + 1]) - max(n.start, beats[k])
            if overlap > 0:
                chroma[k, n.pitch % 12] += overlap
    return chroma


def _harmony_change(chroma: np.ndarray) -> np.ndarray:
    """How much the harmony changes going into each beat (0 = same, 1 = unrelated)."""
    change = np.zeros(len(chroma))
    for k in range(1, len(chroma)):
        a, b = chroma[k - 1], chroma[k]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        change[k] = 1.0 - (float(a @ b) / denom if denom > 0 else 0.0)
    return change


# How likely a grid position is to be empty, to carry an ordinary attack, or a heavy one
# (bass note, full chord, long note). Stronger positions attract more and heavier attacks;
# the finest positions are usually empty. Columns: empty, light, heavy.
_BAR, _STRONG, _BEAT, _SUB, _FINE = range(5)
_LEVEL_P = np.log(
    np.array(
        [
            [0.08, 0.32, 0.60],  # bar start
            [0.12, 0.40, 0.48],  # secondary strong beat (beat 3 of 4)
            [0.25, 0.45, 0.30],  # other beats
            [0.72, 0.24, 0.04],  # main subdivision of the beat
            [0.94, 0.055, 0.005],  # finest positions
        ]
    )
)
_OFF_GRID = np.log(0.004)  # an attack that sits on no grid position
_TIMING_SIGMA = 0.03  # seconds an attack may stray from its position
# Listeners feel the beat near 100 per minute and bars of two to three seconds; among
# readings that fit the notes about equally, these pick the level to call "the beat".
_TEMPO_CENTER, _TEMPO_OCTAVES, _TEMPO_WEIGHT = 105.0, 0.7, 0.5
_BAR_CENTER, _BAR_OCTAVES, _BAR_WEIGHT = 2.0, 0.9, 0.1
_HARMONY_WEIGHT, _METER_WEIGHT, _START_WEIGHT = 0.5, 0.15, 0.1
_METER_PRIOR = {"4/4": 0.0, "3/4": 0.0, "2/4": -0.9, "6/8": -0.4, "12/8": -1.4, "9/8": -1.0}


def _heaviness(events: list[Attack]) -> np.ndarray:
    """1 for an ordinary attack, 2 for a heavy one (a bass note, or a note followed by a gap)."""
    times = np.array([e.time for e in events])
    low = np.array([min(e.pitches) for e in events], dtype=float)
    gaps = np.diff(times)
    typical = float(np.median(gaps)) if len(gaps) else 0.5
    category = np.ones(len(events), dtype=int)
    wide, narrow = float(np.clip(4 * typical, 0.6, 2.5)), 1.6 * typical
    for i, _e in enumerate(events):
        around = np.abs(times - times[i]) <= wide
        register = float(np.median(np.concatenate([events[j].pitches for j in np.flatnonzero(around)])))
        neighbours = (np.abs(times - times[i]) <= narrow) & (np.arange(len(events)) != i)
        is_bass = low[i] <= register - 5 and (not neighbours.any() or low[i] <= low[neighbours].min())
        is_long = i < len(gaps) and gaps[i] >= 1.8 * typical
        if is_bass or is_long:
            category[i] = 2
    return category


def _slot_levels(slots: np.ndarray, steps: int, per_bar: int, phase: int) -> np.ndarray:
    beat, within = np.divmod(slots, steps)
    in_bar = (beat - phase) % per_bar
    level = np.full(slots.shape, _FINE)
    level[within % 2 == 0] = _SUB
    if steps == 6:
        level[within == 3] = _FINE
    else:
        level[(within == 1) | (within == 3)] = _FINE
    on_beat = within == 0
    level[on_beat] = _BEAT
    level[on_beat & (in_bar == 0)] = _BAR
    if per_bar == 4:
        level[on_beat & (in_bar == 2)] = _STRONG
    return level


def _likelihood(
    times: np.ndarray, category: np.ndarray, beats: np.ndarray, triple: bool, per_bar: int, phase: int
) -> tuple[float, float, bool]:
    """Log-likelihood per second of the attacks under one grid, the share of attacks on
    the grid, and whether the first attack falls on a bar start."""
    steps = 6 if triple else 4
    position = np.interp(times, beats, np.arange(len(beats))) * steps
    slot = np.round(position).astype(int)
    index = np.clip(slot // steps, 0, len(beats) - 2)
    error = (position - slot) / steps * np.diff(beats)[index]

    first, last = int(slot.min()), int(slot.max())
    all_levels = _slot_levels(np.arange(first, last + 1), steps, per_bar, phase)
    base = float(_LEVEL_P[all_levels, 0].sum())

    level = all_levels[slot - first]
    gain = _LEVEL_P[level, category] - 0.5 * (error / _TIMING_SIGMA) ** 2 - _LEVEL_P[level, 0]
    best = np.full(last - first + 1, -np.inf)
    np.maximum.at(best, slot - first, gain)
    count = np.bincount(slot - first, minlength=last - first + 1)
    used = count > 0
    on_grid = best[used] > _OFF_GRID
    total = base + float(np.maximum(best[used], _OFF_GRID).sum()) + float((count[used] - 1).sum()) * _OFF_GRID
    duration = max(float(times.max() - times.min()), 1.0)
    starts_bar = bool(all_levels[0] == _BAR and best[0] > _OFF_GRID)
    return total / duration, float(on_grid.sum()) / len(times), starts_bar


def _harmony_alignment(change: np.ndarray, per_bar: int, phase: int) -> float:
    """How much more the harmony changes at bar lines than inside bars (-1..1)."""
    index = np.arange(len(change))
    at_bar = (index - phase) % per_bar == 0
    if not at_bar.any() or at_bar.all():
        return 0.0
    return float(change[at_bar].mean() - change[~at_bar].mean())


def _rhythm_patterns(times: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Where in each beat the attacks fall: one row per beat, 12 places per beat."""
    patterns = np.zeros((len(beats) - 1, 12))
    index = np.searchsorted(beats, times, side="right") - 1
    inside = (index >= 0) & (index < len(beats) - 1)
    index = index[inside]
    place = (times[inside] - beats[index]) / np.diff(beats)[index]
    np.add.at(patterns, (index, np.minimum(11, np.rint(place * 12).astype(int) % 12)), 1.0)
    return patterns


def _repetition(patterns: np.ndarray, lags: tuple[int, ...] = (2, 3, 4)) -> dict[int, float]:
    """How alike beats are `lag` beats apart (mean cosine similarity), for each lag. Music
    repeats its rhythm bar by bar, so the bar length tends to be the most alike."""
    norms = np.linalg.norm(patterns, axis=1, keepdims=True)
    unit = patterns / np.maximum(norms, 1e-9)
    return {
        lag: float(np.mean(np.sum(unit[:-lag] * unit[lag:], axis=1))) if len(unit) > lag else 0.0
        for lag in lags
    }


def _signature(per_bar: int, triple: bool) -> str:
    if triple:
        return {2: "6/8", 3: "9/8", 4: "12/8"}[per_bar]
    return {2: "2/4", 3: "3/4", 4: "4/4"}[per_bar]


def _tempo_prior(bpm: float) -> float:
    return -0.5 * (np.log2(bpm / _TEMPO_CENTER) / _TEMPO_OCTAVES) ** 2


def _bar_prior(seconds: float) -> float:
    return -0.5 * (np.log2(seconds / _BAR_CENTER) / _BAR_OCTAVES) ** 2


def _total(
    fit: float, harmony: float, starts_bar: bool, bpm: float, per_bar: int, signature: str, bpm_hint: float | None
) -> float:
    if bpm_hint:
        tempo = -0.5 * (np.log2(bpm / bpm_hint) / 0.12) ** 2
    else:
        tempo = _tempo_prior(bpm)
    return float(
        fit
        + _TEMPO_WEIGHT * tempo
        + _BAR_WEIGHT * _bar_prior(per_bar * 60.0 / bpm)
        + _HARMONY_WEIGHT * harmony
        + _START_WEIGHT * starts_bar
        + _METER_WEIGHT * _METER_PRIOR.get(signature, -1.0)
    )


# How the readings are ranked: how well the notes fit each reading (_total), plus a
# preference for the pulse the tracker followed (not twice or half as fast) and for the
# bar lines it chose. Tuned on the training half of benchmarks/real.py together with the
# synthetic pieces of benchmarks/run.py. When the tempo is given, the tracker's own bar
# lines help little on real performances and mislead on the synthetic pieces, so the bar
# lines are then left to how well the notes fit. The path weight was chosen on the training
# half of the folk tunes (benchmarks/folk.py): it tells four beats to the bar from three.
_TRACKED_LEVEL_BONUS = 5.0
_REGROUPED_BONUS = 2.5  # the tracked bars, regrouped (6/8 read as 3/4 and the other way)
_PATH_PHASE_BONUS = 2.5
# The tracker may follow the eighths of a slow 6/8, or the quarters of a 2/2: its bars of six
# or four are then this one's, with every third or second beat the beat. Chosen on the training
# half of the folk tunes. Four beats in 2/4 are only likely when the time signature is given,
# and in 2/2, whose bar has four quarters, likelier still.
_SIXES_BONUS, _SIXES_GIVEN_BONUS = 2.5, 4.2  # unasked, more would read a quick 3/4 as one beat to the bar
_PAIRED_BONUS, _PAIRED_GIVEN_BONUS, _PAIRED_HALVES_BONUS = 2.5, 5.0, 8.0
_REPEAT_WEIGHT = 6.0  # rhythm repeating bar by bar (see _repetition)
_PATH_WEIGHT = 0.3  # how much worse the tracker found this bar length than its best one


@dataclass
class _Level:
    name: str
    beats: np.ndarray
    per_bar: int
    triple: tuple[bool, ...]  # the ways the beat may divide
    bar_start: int | None  # index into `beats` of a bar start the tracker chose, if any


def _levels(path: pulse.Tracked) -> list[_Level]:
    """The tracked pulse; the same pulse at twice and half the speed, and half a beat later;
    and the tracked bars regrouped (two beats of three in place of three beats of two, and
    the other way round: 6/8 against 3/4, the commonest close call)."""
    beats, per_bar = path.beats, path.per_bar
    start = path.first_downbeat
    if per_bar == 6:
        return [_Level("sixes", beats[start % 3 :: 3], 2, (True,), start // 3)]
    middle = beats[:-1] + np.diff(beats) / 2
    either = (False, True)
    out = [
        _Level("tracked", beats, per_bar, either, path.first_downbeat),
        _Level("double", np.sort(np.concatenate([beats, middle])), per_bar, either, None),
        _Level("half", beats[0::2], per_bar, either, None),
        _Level("half, shifted", beats[1::2], per_bar, either, None),
        _Level("off the beat", middle, per_bar, either, None),
    ]
    if per_bar == 4:
        out.append(_Level("paired", beats[start % 2 :: 2], 2, either, start // 2))
    if per_bar in (2, 3):
        bars = beats[start :: per_bar]
        if len(bars) >= 3:
            parts = 5 - per_bar  # 2 -> 3 beats, 3 -> 2 beats
            fractions = np.arange(parts) / parts
            regrouped = (bars[:-1, None] + np.diff(bars)[:, None] * fractions[None, :]).ravel()
            out.append(_Level("regrouped", np.append(regrouped, bars[-1]), parts, (parts == 2,), 0))
    return out


def _readings(notes: list[Note], bpm_hint: float | None, time_signature: str | None) -> list[Meter]:
    """Every (pulse, grid, meter, downbeat) reading considered, unsorted."""
    events = attacks(notes)
    if len(events) < 4:
        raise ValueError("Too few notes to find a beat.")
    if bpm_hint is not None and not 30 <= bpm_hint <= 300:
        raise ValueError(f"A tempo of {bpm_hint:g} beats per minute is out of range. Give one between 30 and 300.")
    if time_signature is not None and time_signature not in METERS:
        raise ValueError(_unsupported(time_signature))

    times = np.array([e.time for e in events])
    category = _heaviness(events)
    start, end = min(n.start for n in notes), max(n.end for n in notes)

    if time_signature:
        per_bar, _, triple = METERS[time_signature]
        shapes = [(triple, per_bar)]
    else:
        shapes = [(triple, per_bar) for triple in (False, True) for per_bar in (2, 3, 4)]

    settings = pulse.Settings()
    if bpm_hint:
        # Follow a beat near the tempo given, letting it drift as the music does.
        period = 60.0 / bpm_hint
        settings = replace(
            settings, shortest=period * 2**-0.4, longest=period * 2**0.4, usual_tempo=bpm_hint, tempo_pull=3.0
        )
    bar_lengths = {n for _, n in shapes}
    # 3/4 can come from regrouping a path of two beats to the bar, 6/8 from one of three.
    bar_lengths |= {5 - n for triple, n in shapes if (triple, n) in ((False, 3), (True, 2))}
    if (False, 2) in shapes:
        bar_lengths.add(4)  # the four quarters of 2/2, or four eighths of 2/4
    if (True, 2) in shapes and not bpm_hint:
        bar_lengths.add(6)  # the six eighths of 6/8
    paths = pulse.track(times, [e.pitches for e in events], notes, tuple(sorted(bar_lengths)), settings)

    level_bonus = {"tracked": _TRACKED_LEVEL_BONUS, "regrouped": _REGROUPED_BONUS}
    level_bonus["sixes"] = _SIXES_GIVEN_BONUS if time_signature else _SIXES_BONUS
    level_bonus["paired"] = _PAIRED_GIVEN_BONUS if time_signature else _PAIRED_BONUS
    if time_signature == "2/2":
        level_bonus["paired"] = _PAIRED_HALVES_BONUS
    if bpm_hint:
        # The tempo is known, so only where the beat falls is in question: syncopated
        # music can pull the tracker half a beat off, so both places compete on the notes.
        level_bonus["off the beat"] = _TRACKED_LEVEL_BONUS
    results: list[Meter] = []
    for path in paths:
        behind = path.score - paths[0].score  # 0 for the bar length that fits best, else negative
        for level in _levels(path):
            per_bar = level.per_bar
            wanted = [triple for triple, n in shapes if n == per_bar and triple in level.triple]
            if not wanted or len(level.beats) < 4:
                continue
            beats, added = extend_beats(level.beats, start, end)
            bpm = 60.0 / float(np.median(np.diff(level.beats)))
            if bpm_hint and abs(np.log2(bpm / bpm_hint)) > 0.5:
                continue
            path_phase = None if level.bar_start is None else (level.bar_start + added) % per_bar
            change = _harmony_change(_beat_chroma(notes, beats))
            repeats = _repetition(_rhythm_patterns(times, beats))
            repeat = repeats.get(per_bar, 0.0) - float(np.mean(list(repeats.values())))
            for triple in wanted:
                signature = time_signature or _signature(per_bar, triple)
                for phase in range(per_bar):
                    fit, on_grid, starts_bar = _likelihood(times, category, beats, triple, per_bar, phase)
                    harmony = _harmony_alignment(change, per_bar, phase)
                    score = (
                        _total(fit, harmony, starts_bar, bpm, per_bar, signature, bpm_hint)
                        + level_bonus.get(level.name, 0.0)
                        + _REPEAT_WEIGHT * repeat
                        + _PATH_WEIGHT * behind
                        + (_PATH_PHASE_BONUS if phase == path_phase and not bpm_hint else 0.0)
                    )
                    results.append(
                        Meter(
                            beats=beats,
                            time_signature=signature,
                            downbeat=phase,
                            bpm=bpm,
                            score=score,
                            details={
                                "fit": round(float(fit), 3),
                                "harmony": round(harmony, 3),
                                "on_grid": round(on_grid, 3),
                                "starts_on_downbeat": starts_bar,
                                "repeat": round(repeat, 3),
                            },
                        )
                    )
    if not results:
        raise ValueError("No steady beat could be found in these notes. Try another tempo, or leave the tempo out.")
    return results


def estimate_meters(
    notes: list[Note],
    bpm_hint: float | None = None,
    time_signature: str | None = None,
    top: int = 5,
) -> list[Meter]:
    """Rank readings of the rhythm, best first.

    `bpm_hint` is the tempo of the beat (the quarter note in x/4, the dotted quarter
    in 6/8). `time_signature` restricts the search to that meter.
    """
    results = sorted(_readings(notes, bpm_hint, time_signature), key=lambda m: m.score, reverse=True)
    distinct: list[Meter] = []
    for m in results:
        bar = 60 / m.bpm * m.beats_per_bar
        same = any(
            m.time_signature == d.time_signature
            and abs(np.log2(m.bpm / d.bpm)) < 0.06
            and min(
                (m.beats[m.downbeat] - d.beats[d.downbeat]) % bar, (d.beats[d.downbeat] - m.beats[m.downbeat]) % bar
            )
            < 0.08
            for d in distinct
        )
        if not same:
            distinct.append(m)
        if len(distinct) >= top:
            break
    return distinct


def constant_meter(notes: list[Note], bpm: float, time_signature: str, first_downbeat: float) -> Meter:
    """A fixed-tempo grid, for when the caller already knows the tempo exactly."""
    period = 60.0 / bpm
    start, end = min(n.start for n in notes), max(n.end for n in notes)
    first = first_downbeat - np.ceil((first_downbeat - start) / period + 1) * period
    beats = np.arange(first, end + 2 * period, period)
    downbeat = int(round((first_downbeat - first) / period)) % METERS[time_signature][0]
    return Meter(beats=beats, time_signature=time_signature, downbeat=downbeat, bpm=bpm, score=1.0)
