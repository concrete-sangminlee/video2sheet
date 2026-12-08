"""Find the beat, the meter and the bar lines of a performance from its notes.

A beat tracker alone often locks onto the wrong pulse (twice or 1.5x the real
tempo). So several tempos are tracked, and each complete hypothesis - tempo,
whether beats divide in two or three, beats per bar, which beat is the downbeat -
is scored by how well the music's heavy moments (long notes, bass notes, chords,
harmony changes) land on its strong positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .notes import Note

FPS = 100  # resolution of the onset envelope used for beat tracking
_HOP = 512
GROUP_WINDOW = 0.035  # notes starting this close together count as one attack
FIT_SIGMA = 0.035  # seconds of timing error that still counts as on the grid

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

    def written_as(self, time_signature: str) -> "Meter":
        """The same beats and bar lines under another time signature, e.g. 3/4 written as 3/8."""
        if time_signature not in METERS:
            raise ValueError(_unsupported(time_signature))
        per_bar, _, compound = METERS[time_signature]
        if per_bar != self.beats_per_bar or compound != self.compound:
            raise ValueError(
                f"{time_signature} has a different beat pattern than {self.time_signature}; "
                "estimate the meter again with that time signature instead."
            )
        return Meter(self.beats, time_signature, self.downbeat, self.bpm, self.score, dict(self.details))

    def first_bar_line(self, after: float = 0.0) -> float:
        """Time of the first bar line at or just before `after` seconds (the music's first note)."""
        bar_lines = self.beats[self.downbeat % self.beats_per_bar :: self.beats_per_bar]
        later = bar_lines[bar_lines >= after - 0.05]
        return float(later[0] if len(later) else bar_lines[-1])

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


def _envelope(events: list[Attack]) -> np.ndarray:
    length = int((events[-1].time + 2.0) * FPS)
    env = np.zeros(length)
    for e in events:
        env[int(round(e.time * FPS))] += e.salience
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    return np.convolve(env, kernel, mode="same")


def tempo_candidates(env: np.ndarray, hint: float | None = None, extra: list[float] = ()) -> list[float]:
    """Plausible beat tempos: autocorrelation peaks and their simple ratios."""
    centered = env - env.mean()
    spectrum = np.fft.rfft(centered, 2 * len(centered))
    acf = np.fft.irfft(spectrum * np.conj(spectrum))[: len(centered)]
    lo, hi = int(FPS * 60 / 300), min(int(FPS * 60 / 30), len(acf) - 1)
    window = acf[lo:hi]
    peaks = [i for i in range(1, len(window) - 1) if window[i] > window[i - 1] and window[i] >= window[i + 1]]
    peaks.sort(key=lambda i: window[i], reverse=True)
    base = [60.0 * FPS / (lo + i) for i in peaks[:5]] + list(extra)

    if hint:
        # Trust the hint, but still try the pulses a beat tracker confuses it with.
        pool = [hint, hint * 2, hint / 2, hint * 3, hint / 3]
    else:
        pool = [b * r for b in base for r in (1, 2, 0.5, 3, 1 / 3, 1.5, 2 / 3)]
    out: list[float] = []
    for bpm in pool:
        if 38 <= bpm <= 230 and not any(abs(np.log2(bpm / o)) < 0.04 for o in out):
            out.append(float(bpm))
    return out


def track_beats(env: np.ndarray, bpm: float) -> np.ndarray:
    """Beat times that follow the envelope while staying near `bpm`."""
    import librosa

    _, frames = librosa.beat.beat_track(
        onset_envelope=env, sr=FPS * _HOP, hop_length=_HOP, bpm=bpm, tightness=100, trim=False
    )
    return np.asarray(frames, dtype=float) / FPS


def extend_beats(beats: np.ndarray, start: float, end: float) -> np.ndarray:
    """Continue the beat grid at its local tempo so it covers [start, end]."""
    beats = list(beats)
    head = float(np.median(np.diff(beats[:5])))
    tail = float(np.median(np.diff(beats[-5:])))
    while beats[0] > start - head:
        beats.insert(0, beats[0] - head)
    while beats[-1] < end + tail:
        beats.append(beats[-1] + tail)
    return np.asarray(beats)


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
    for i, e in enumerate(events):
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


def _signature(per_bar: int, triple: bool) -> str:
    if triple:
        return {2: "6/8", 3: "9/8", 4: "12/8"}[per_bar]
    return {2: "2/4", 3: "3/4", 4: "4/4"}[per_bar]


def _tempo_prior(bpm: float) -> float:
    return -0.5 * (np.log2(bpm / _TEMPO_CENTER) / _TEMPO_OCTAVES) ** 2


def _bar_prior(seconds: float) -> float:
    return -0.5 * (np.log2(seconds / _BAR_CENTER) / _BAR_OCTAVES) ** 2


def _snap(beats: np.ndarray, times: np.ndarray, salience: np.ndarray) -> np.ndarray:
    """Move each tracked beat onto the attack it was tracking, if one is close."""
    snapped = beats.copy()
    for k, beat in enumerate(beats):
        near = np.flatnonzero(np.abs(times - beat) <= 0.045)
        if len(near):
            snapped[k] = times[near[np.argmax(salience[near])]]
    # A snap must not bend the grid: undo any that changes a beat length by more than 12%.
    period = float(np.median(np.diff(beats)))
    for k in range(1, len(snapped) - 1):
        if abs((snapped[k] - snapped[k - 1]) - period) > 0.12 * period and abs(
            (snapped[k + 1] - snapped[k]) - period
        ) > 0.12 * period:
            snapped[k] = beats[k]
    return snapped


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


def _readings(
    notes: list[Note], bpm_hint: float | None, time_signature: str | None, extra_tempos: list[float]
) -> list[Meter]:
    """Every (tempo, grid, meter, downbeat) reading considered, unsorted."""
    events = attacks(notes)
    if len(events) < 4:
        raise ValueError("Too few notes to find a beat.")
    if bpm_hint is not None and not 30 <= bpm_hint <= 300:
        raise ValueError(f"A tempo of {bpm_hint:g} beats per minute is out of range. Give one between 30 and 300.")
    if time_signature is not None and time_signature not in METERS:
        raise ValueError(_unsupported(time_signature))

    env = _envelope(events)
    times = np.array([e.time for e in events])
    salience = np.array([e.salience for e in events])
    category = _heaviness(events)
    start, end = min(n.start for n in notes), max(n.end for n in notes)

    if time_signature:
        per_bar, _, triple = METERS[time_signature]
        shapes = [(triple, per_bar)]
    else:
        shapes = [(triple, per_bar) for triple in (False, True) for per_bar in (2, 3, 4)]

    results: list[Meter] = []
    for bpm in tempo_candidates(env, bpm_hint, extra_tempos):
        tracked = track_beats(env, bpm)
        if len(tracked) < 4:
            continue
        # The tracker finds the pulse but can lock onto an off-beat (a steady accompaniment
        # figure is as regular as the beat), so the grid is also tried shifted by each
        # subdivision: halves and quarters of a beat, and thirds where beats divide in three.
        gaps = np.diff(tracked)
        shifts = [(0.0, None), (1 / 2, None), (1 / 4, False), (3 / 4, False), (1 / 3, True), (2 / 3, True)]
        for shift, only_triple in shifts:
            wanted = [(t, n) for t, n in shapes if only_triple is None or t == only_triple]
            if not wanted:
                continue
            grid = _snap(tracked[:-1] + gaps * shift if shift else tracked, times, salience)
            beats = extend_beats(grid, start, end)
            actual_bpm = 60.0 / float(np.median(np.diff(grid)))
            change = _harmony_change(_beat_chroma(notes, beats))
            for triple, per_bar in wanted:
                signature = time_signature or _signature(per_bar, triple)
                for phase in range(per_bar):
                    fit, on_grid, starts_bar = _likelihood(times, category, beats, triple, per_bar, phase)
                    harmony = _harmony_alignment(change, per_bar, phase)
                    results.append(
                        Meter(
                            beats=beats,
                            time_signature=signature,
                            downbeat=phase,
                            bpm=actual_bpm,
                            score=_total(fit, harmony, starts_bar, actual_bpm, per_bar, signature, bpm_hint),
                            details={
                                "fit": round(float(fit), 3),
                                "harmony": round(harmony, 3),
                                "on_grid": round(on_grid, 3),
                                "starts_on_downbeat": starts_bar,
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
    extra_tempos: list[float] = (),
    top: int = 5,
) -> list[Meter]:
    """Rank readings of the rhythm, best first.

    `bpm_hint` is the tempo of the beat (the quarter note in x/4, the dotted quarter
    in 6/8). `time_signature` restricts the search to that meter.
    """
    results = sorted(_readings(notes, bpm_hint, time_signature, extra_tempos), key=lambda m: m.score, reverse=True)
    distinct: list[Meter] = []
    for m in results:
        bar = 60 / m.bpm * m.beats_per_bar
        same = any(
            m.time_signature == d.time_signature
            and abs(np.log2(m.bpm / d.bpm)) < 0.06
            and min((m.beats[m.downbeat] - d.beats[d.downbeat]) % bar, (d.beats[d.downbeat] - m.beats[m.downbeat]) % bar)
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
