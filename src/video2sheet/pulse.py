"""Follow the beat and the bar lines through a performance, attack by attack.

Pianists slow down, push ahead and pause, so a beat grid of one tempo drifts off the
music within a few bars. Here the beat is a path through the attacks (the moments
notes are struck): each step goes to a later attack one, two or three beats on, the
tempo may change a little at every step, and each step is scored by

- how much the attack it lands on sounds like a beat, and like the start of a bar
  when it is one (bass notes, chords, long notes and harmony changes),
- how well the attacks it passes over sit on halves, thirds and quarters of the beat,
- how much the tempo changed, and how far it is from a usual tempo.

The best path for each bar length is found by dynamic programming.

How much an attack sounds like a beat or a bar start is judged by a small convolutional
network, run here in NumPy, from the features of the attack and of some thirty on either
side: a long note means little on its own, but a good deal if one came four notes ago too.
It learned from the training halves of two benchmarks, piano performances and folk tunes
(benchmarks/fit_evidence.py); benchmarks/real.py and folk.py measure the result on the
other halves. The piano performances are also shown to it as their top line alone, and
the tunes without accompaniment, as a violin or a voice alone has no chords or bass to go by.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .notes import Note

FEATURES = (
    "log chord size",
    "bass below the local register",
    "lowest note nearby",
    "log length of the longest note, in typical gaps",
    "loudness against the local average",
    "log gap before, in typical gaps",
    "log gap after, in typical gaps",
    "top note above the local register",
    "harmony change",
    "bass change",
    "log gap before, in seconds",
    "log gap after, in seconds",
    "log ratio of the two gaps",
    "step from the top note before",
    "step to the top note after",
    "step from the bass before",
    "size of the step from the top note before, up to three semitones",
    "same top note as before",
)
NETWORK = Path(__file__).parent / "models" / "beat_evidence.npz"
MELODY_BEAT_BONUS = 1.0  # added to Settings.beat_bonus for a single line, whose evidence is weaker
MELODY_TEMPO_CHANGE = 60.0  # in place of Settings.tempo_change for a single line: little else says where its beat is

_NEAR = 0.35  # seconds: attacks this close are neighbours
_REGION = 1.0  # seconds either side that set the local register, loudness and pace
_HARMONY_SPAN = 0.5  # seconds of sound compared before and after an attack
_RING = 0.12  # seconds at the end of a note that may be its ringing tail, not its sound


@dataclass(frozen=True)
class Settings:
    shortest: float = 0.25  # seconds per beat
    longest: float = 1.6
    steps: int = 64  # tempo resolution between shortest and longest
    max_skip: int = 6  # a step may cover up to this many beats: a note held for a bar or more
    longest_step: float = 4.8  # seconds a step may cover; after a longer pause the beat is picked up again
    tempo_change: float = 25.0  # cost per squared octave of tempo change between beats
    usual_tempo: float = 100.0  # beats per minute
    tempo_pull: float = 0.3  # cost per beat per squared octave away from the usual tempo
    beat_bonus: float = 1.6  # added to every beat's evidence, so a path wants to cover the music
    empty_beat: float = 1.5  # cost of a beat with no attack on it
    between: float = 0.3  # weight of how well the attacks passed over sit on the grid
    between_sigma: float = 0.03  # seconds an attack may stray from a grid position
    between_cap: float = 2.0  # most one stray attack can cost
    restart: float = 6.0  # cost of picking the beat up again after a pause too long to step over
    edge: float = 2.0  # the path starts and ends within this many seconds of the music's ends
    edge_share: float = 0.25  # or within this share of its length, if less (a short piece is otherwise skipped over)


@dataclass(frozen=True)
class Tracked:
    """A path of beats through the music."""

    beats: np.ndarray  # times in seconds
    bar_position: np.ndarray  # 0 for a bar start, then 1, 2, ...
    per_bar: int
    score: float

    @property
    def first_downbeat(self) -> int:
        starts = np.flatnonzero(self.bar_position == 0)
        return int(starts[0]) if len(starts) else 0


def _sorted_by_start(notes: list[Note]) -> tuple[np.ndarray, ...]:
    order = sorted(notes, key=lambda n: n.start)
    return (
        np.array([n.start for n in order]),
        np.array([n.end for n in order]),
        np.array([n.pitch for n in order]),
        np.array([n.velocity for n in order], dtype=float),
    )


def attack_features(times: np.ndarray, pitches: list[list[int]], notes: list[Note]) -> np.ndarray:
    """One row of FEATURES per attack (all notes struck together at `times`)."""
    n = len(times)
    starts, ends, pitch, velocity = _sorted_by_start(notes)
    low = np.array([min(p) for p in pitches], dtype=float)
    high = np.array([max(p) for p in pitches], dtype=float)
    size = np.array([len(p) for p in pitches], dtype=float)

    # Each note belongs to the attack nearest its start.
    following = np.clip(np.searchsorted(times, starts), 1, max(1, n - 1))
    nearer_before = np.abs(times[following - 1] - starts) <= np.abs(times[np.minimum(following, n - 1)] - starts)
    owner = np.where(nearer_before, following - 1, following)
    owner = np.clip(owner, 0, n - 1)
    longest = np.zeros(n)
    loudest = np.zeros(n)
    np.maximum.at(longest, owner, ends - starts)
    np.maximum.at(loudest, owner, velocity)

    gap_before = np.diff(times, prepend=times[0] - 1.0)
    gap_after = np.diff(times, append=times[-1] + 1.0)
    region_lo = np.searchsorted(times, times - _REGION)
    region_hi = np.searchsorted(times, times + _REGION, side="right")
    near_lo = np.searchsorted(times, times - _NEAR)
    near_hi = np.searchsorted(times, times + _NEAR, side="right")
    span = _HARMONY_SPAN

    features = np.zeros((n, len(FEATURES)))
    for j in range(n):
        a, b = region_lo[j], region_hi[j]
        pace = max(float(np.median(np.diff(times[a:b]))) if b - a > 2 else 0.25, 0.03)
        neighbours = np.r_[near_lo[j] : j, j + 1 : near_hi[j]]
        lowest = not len(neighbours) or low[j] <= low[neighbours].min()

        # Pitch classes sounding in the half second after the attack and the half second before.
        now = times[j]
        s0, s1 = np.searchsorted(starts, now - 0.02), np.searchsorted(starts, now + span)
        heard = np.minimum(ends[s0:s1], now + span) - starts[s0:s1]
        coming = np.bincount(pitch[s0:s1] % 12, weights=heard, minlength=12)
        p0 = np.searchsorted(starts, now - 2 * span, side="right")
        held = slice(p0, s0)
        weights = np.minimum(ends[held], now) - np.maximum(starts[held], now - span)
        keep = weights > 0
        before = np.bincount(pitch[held][keep] % 12, weights=weights[keep], minlength=12)
        norms = np.linalg.norm(coming) * np.linalg.norm(before)
        change = 1.0 - (float(coming @ before) / norms if norms > 0 else 0.0)

        previous_bass = low[max(0, j - 8) : j]
        features[j] = (
            np.log(size[j]),
            (np.median(low[a:b]) - low[j]) / 12,
            float(lowest),
            np.log(max(longest[j], 1e-2) / pace),
            (loudest[j] - np.mean(loudest[a:b])) / 20,
            np.log(max(gap_before[j], 1e-2) / pace),
            np.log(max(gap_after[j], 1e-2) / pace),
            (high[j] - np.median(high[a:b])) / 12,
            change,
            float(len(previous_bass) > 0 and abs(low[j] - np.median(previous_bass)) >= 3),
            *(0.0,) * 8,
        )

    before = np.log2(np.clip(gap_before, 0.03, 3))
    after = np.log2(np.clip(gap_after, 0.03, 3))
    top_step, bass_step = np.diff(high, prepend=high[0]), np.diff(low, prepend=low[0])
    features[:, 10:] = np.column_stack([
        before,
        after,
        after - before,
        np.clip(top_step / 12, -1.5, 1.5),
        np.clip(np.append(top_step[1:], 0.0) / 12, -1.5, 1.5),
        np.clip(bass_step / 12, -1.5, 1.5),
        np.minimum(np.abs(top_step), 3) / 3,
        top_step == 0,
    ])
    features[0, -1] = 0.0  # there is no note before the first
    features[:, :10] = np.clip(features[:, :10], -4, 4)  # one odd attack should not drown its neighbours
    return features


def single_line(pitches: list[list[int]], notes: list[Note]) -> bool:
    """Whether the music is one line, as a violin, flute or voice alone plays it: most attacks
    are one note, and two notes seldom sound together (leaving out each note's ringing tail).
    They may do so more where nearly every attack is one note: across the strings, and in a room,
    a violin's notes ring on under the next ones. Of 1,276 piano performances one passes, and in none
    are more than 93% of the attacks one note; a transcribed violin alone passes."""
    one = float(np.mean([len(p) == 1 for p in pitches])) if pitches else 0.0
    if one < 0.8:
        return False
    kept = [n for n in notes if n.end - _RING > n.start]
    if not kept:
        return True
    events = sorted([(n.start, 1) for n in kept] + [(n.end - _RING, -1) for n in kept])
    times = np.array([t for t, _ in events])
    sounding = np.cumsum([step for _, step in events])[:-1]
    spans = np.diff(times)
    heard = spans[sounding >= 1].sum()
    return bool(heard <= 0 or spans[sounding >= 2].sum() < (0.35 if one >= 0.95 else 0.2) * heard)


@lru_cache(maxsize=1)
def _network() -> dict[str, np.ndarray]:
    with np.load(NETWORK) as stored:
        return {name: stored[name].astype(np.float64) for name in stored.files}


def _convolve(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    """Dilated convolution along time, the output as long as the input: `x` is (channels, time),
    `kernel` (channels out, channels in, taps)."""
    reach = dilation * (kernel.shape[2] // 2)
    padded = np.pad(x, ((0, 0), (reach, reach)))
    taps = (kernel[:, :, k] @ padded[:, k * dilation : k * dilation + x.shape[1]] for k in range(kernel.shape[2]))
    return sum(taps) + bias[:, None]


def evidence(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-odds that each attack falls on a beat, and that a beat there starts a bar."""
    net = _network()
    x = ((features - net["mean"]) / net["spread"]).T
    hidden = _convolve(x, net["in_kernel"], net["in_bias"], 1)
    for layer in range(net["kernels"].shape[0]):
        hidden = hidden + np.maximum(_convolve(hidden, net["kernels"][layer], net["biases"][layer], 2**layer), 0.0)
    out = _convolve(np.maximum(hidden, 0.0), net["out_kernel"], net["out_bias"], 1)
    out = out + _convolve(x, net["skip_kernel"], net["skip_bias"], 1)
    return out[0], out[1]


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


_GRID = np.array([0, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1])


@dataclass
class _Steps:
    """Every step the path may take, worked out once and shared by all bar lengths."""

    periods: np.ndarray  # log2 seconds per beat, one per tempo step
    sources: list[np.ndarray]  # per attack: the earlier attacks a step can come from
    beats: list[np.ndarray]  # how many beats the step covers
    tempo: list[np.ndarray]  # the tempo step it implies
    cost: list[np.ndarray]  # how badly the attacks passed over fit the grid


def _steps(times: np.ndarray, settings: Settings) -> _Steps:
    s = settings
    periods = np.linspace(np.log2(s.shortest), np.log2(s.longest), s.steps)
    width = periods[1] - periods[0]
    lo_all = np.searchsorted(times, times - s.longest_step * 1.03)
    hi_all = np.searchsorted(times, times - 0.97 * s.shortest, side="right")
    counts = np.arange(1, s.max_skip + 1)
    out = _Steps(periods, [], [], [], [])
    for j in range(len(times)):
        lo, hi = lo_all[j], min(hi_all[j], j)
        source = np.arange(lo, hi)
        gap = times[j] - times[source]
        tempo = np.rint((np.log2(gap[:, None] / counts[None, :]) - periods[0]) / width).astype(int)
        rows, cols = np.nonzero((tempo >= 0) & (tempo < s.steps))
        source, gap, beats, tempo = source[rows], gap[rows], counts[cols], tempo[rows, cols]
        cost = np.zeros(len(source))
        if s.between:
            for k in np.flatnonzero(source < j - 1):
                period = gap[k] / beats[k]
                place = (times[source[k] + 1 : j] - times[source[k]]) / period
                stray = np.min(np.abs((place - np.floor(place))[:, None] - _GRID[None, :]), axis=1) * period
                cost[k] = np.minimum(0.5 * (stray / s.between_sigma) ** 2, s.between_cap).sum()
        out.sources.append(source)
        out.beats.append(beats)
        out.tempo.append(tempo)
        out.cost.append(s.between * cost)
    return out


def follow(
    times: np.ndarray,
    beat_logit: np.ndarray,
    downbeat_logit: np.ndarray,
    per_bar: int,
    settings: Settings = Settings(),
    steps: _Steps | None = None,
) -> Tracked:
    """The best path of beats with `per_bar` beats to the bar."""
    s = settings
    steps = steps or _steps(times, s)
    n, q_count, bars = len(times), s.steps, per_bar
    periods = steps.periods
    change = s.tempo_change * (periods[:, None] - periods[None, :]) ** 2  # [from, to]
    pull = -s.tempo_pull * (periods - np.log2(60.0 / s.usual_tempo)) ** 2
    as_downbeat = _log_sigmoid(downbeat_logit)
    as_other = _log_sigmoid(-downbeat_logit)
    position = np.arange(bars)

    score = np.full((n, q_count, bars), -np.inf)
    from_attack = np.full((n, q_count, bars), -1, dtype=np.int64)
    from_tempo = np.zeros((n, q_count, bars), dtype=np.int64)
    from_position = np.zeros((n, q_count, bars), dtype=np.int64)
    best_so_far = (-np.inf, -1, 0, 0)  # the best state of any earlier attack, to restart from
    best_until = np.full(n, -np.inf)
    best_state = np.zeros((n, 3), dtype=np.int64)
    edge = min(s.edge, s.edge_share * (times[-1] - times[0]))
    startable = times <= times[0] + edge
    a_beat_before = np.searchsorted(times, times - 0.97 * s.shortest, side="right") - 1  # -1: none is that early

    for j in range(n):
        gain = beat_logit[j] + s.beat_bonus + np.where(position == 0, as_downbeat[j], as_other[j])  # by bar position
        here = score[j].reshape(-1)
        if startable[j]:
            score[j] = pull[:, None] + gain[None, :]
        source = steps.sources[j]
        resumed = a_beat_before[j]
        if resumed >= 0 and not np.isfinite(score[source]).any():
            # No step reaches this attack (it follows a long pause): pick the beat up again here.
            value = best_until[resumed] - s.restart + pull[:, None] + gain[None, :]
            better = value > score[j]
            score[j][better] = value[better]
            for array, part in zip((from_attack[j], from_tempo[j], from_position[j]), best_state[resumed], strict=True):
                array[better] = part
        if len(source):
            tempo, count = steps.tempo[j], steps.beats[j]
            candidates = score[source] - change[:, tempo].T[:, :, None]  # (steps, from tempo, from position)
            best_tempo = candidates.argmax(axis=1)
            value = np.take_along_axis(candidates, best_tempo[:, None, :], 1)[:, 0, :]
            to_position = (position[None, :] + count[:, None]) % bars
            value = (
                value
                + gain[to_position]
                + pull[tempo][:, None]
                - s.empty_beat * (count[:, None] - 1)
                - steps.cost[j][:, None]
            )
            target = (tempo[:, None] * bars + to_position).ravel()
            value = value.ravel()
            order = np.argsort(value)  # ascending: for a repeated target the best is written last
            target, value = target[order], value[order]
            better = value > here[target]
            target = target[better]
            here[target] = value[better]
            from_attack[j].reshape(-1)[target] = np.repeat(source, bars)[order][better]
            from_tempo[j].reshape(-1)[target] = best_tempo.ravel()[order][better]
            from_position[j].reshape(-1)[target] = np.tile(position, len(source))[order][better]
        flat = int(np.argmax(here))
        if here[flat] > best_so_far[0]:
            best_so_far = (float(here[flat]), j, *divmod(flat, bars))
        best_until[j] = best_so_far[0]
        best_state[j] = best_so_far[1:]

    ends = np.flatnonzero(times >= times[-1] - edge)
    last = ends[int(np.argmax(score[ends].reshape(len(ends), -1).max(axis=1)))]
    tempo_index, bar_position = divmod(int(np.argmax(score[last].reshape(-1))), bars)
    total = float(score[last, tempo_index, bar_position])
    path = []
    j, q, b = int(last), tempo_index, bar_position
    while j >= 0:
        path.append((j, q, b))
        j, q, b = int(from_attack[j, q, b]), int(from_tempo[j, q, b]), int(from_position[j, q, b])
    path.reverse()

    beat_times, positions = [times[path[0][0]]], [path[0][2]]
    for (i, q_from, b_from), (j, q, b) in itertools.pairwise(path):
        gap = times[j] - times[i]
        count = max(1, int(round(gap / 2 ** periods[q])))
        if (b_from + count) % bars != b:  # a restart: keep the bar count consistent across the gap
            period = 2 ** periods[q_from]
            options = [c for c in range(1, int(gap / period) + bars + 1) if (b_from + c) % bars == b]
            count = min(options, key=lambda c: abs(c * period - gap))
        beat_times.extend(times[i] + gap * np.arange(1, count + 1) / count)
        positions.extend((b_from + np.arange(1, count + 1)) % bars)
    return Tracked(np.asarray(beat_times), np.asarray(positions), per_bar, total)


def track(
    times: np.ndarray,
    pitches: list[list[int]],
    notes: list[Note],
    bar_lengths: tuple[int, ...] = (2, 3, 4),
    settings: Settings = Settings(),
) -> list[Tracked]:
    """The best path for each bar length, best first."""
    melody = single_line(pitches, notes)
    beat_logit, downbeat_logit = evidence(attack_features(times, pitches, notes))
    if melody:
        settings = replace(
            settings,
            beat_bonus=settings.beat_bonus + MELODY_BEAT_BONUS,
            tempo_change=max(settings.tempo_change, MELODY_TEMPO_CHANGE),
        )
    steps = _steps(times, settings)
    found = [follow(times, beat_logit, downbeat_logit, per_bar, settings, steps) for per_bar in bar_lengths]
    return sorted(found, key=lambda t: t.score, reverse=True)
