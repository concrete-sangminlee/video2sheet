import numpy as np
import pytest

from video2sheet import pulse
from video2sheet.notes import Note
from video2sheet.rhythm import attacks


def perform(beat_times, per_bar=4):
    """A left hand on every beat (a low bass note at each bar start, a chord otherwise)
    under a right hand in eighth notes, following the given beat times."""
    notes = []
    for k, t in enumerate(beat_times):
        period = (beat_times[k + 1] if k + 1 < len(beat_times) else 2 * t - beat_times[k - 1]) - t
        if k % per_bar == 0:
            notes += [Note(t, t + 0.9 * period, 36 + k % 5, 90), Note(t, t + 0.9 * period, 48, 75)]
        else:
            notes += [Note(t, t + 0.9 * period, 52, 60), Note(t, t + 0.9 * period, 55, 60)]
        notes.append(Note(t, t + 0.45 * period, 72 + k % 5, 70))
        notes.append(Note(t + 0.5 * period, t + 0.95 * period, 74 + k % 3, 55))
    return notes


def track(notes, **settings):
    events = attacks(notes)
    times = np.array([e.time for e in events])
    return pulse.track(times, [e.pitches for e in events], notes, settings=pulse.Settings(**settings))


def hit_rate(reference, found, window=0.05):
    return float(np.mean([np.min(np.abs(found - r)) <= window for r in reference]))


def path_with(paths, per_bar):
    return next(p for p in paths if p.per_bar == per_bar)


def test_a_steady_beat_and_its_bar_lines_are_found():
    beats = 0.5 + 0.6 * np.arange(32)
    paths = track(perform(beats))
    path = path_with(paths, 4)
    assert hit_rate(beats, path.beats) > 0.95
    assert len(path.beats) == pytest.approx(len(beats), abs=2)
    bar_lines = path.beats[path.bar_position == 0]
    assert hit_rate(beats[::4], bar_lines) > 0.9


def test_the_beat_is_followed_through_a_change_of_tempo():
    periods = np.linspace(0.7, 0.42, 40)  # from about 86 to 143 beats per minute
    beats = 0.5 + np.concatenate([[0], np.cumsum(periods[:-1])])
    path = path_with(track(perform(beats)), 4)
    assert hit_rate(beats, path.beats) > 0.9


def test_bars_of_three_are_told_from_bars_of_four():
    beats = 0.5 + 0.55 * np.arange(36)
    paths = track(perform(beats, per_bar=3))
    assert paths[0].per_bar == 3
    path = path_with(paths, 3)
    assert hit_rate(beats[::3], path.beats[path.bar_position == 0]) > 0.9


def test_the_beat_is_picked_up_again_after_a_long_pause():
    before = 0.5 + 0.5 * np.arange(16)
    after = before[-1] + 7.0 + 0.5 * np.arange(16)  # a pause longer than any step
    notes = perform(before) + perform(after)
    path = path_with(track(notes), 4)
    assert hit_rate(before, path.beats) > 0.9
    assert hit_rate(after, path.beats) > 0.9


def test_heavy_attacks_are_stronger_beat_evidence():
    notes = [
        Note(0.0, 1.0, 36, 100), Note(0.0, 1.0, 48, 90), Note(0.0, 1.0, 55, 90),  # a long low chord
        Note(0.5, 0.6, 79, 50),  # a short high note
        Note(1.0, 2.0, 43, 100), Note(1.0, 2.0, 50, 90),
        Note(1.5, 1.6, 81, 50),
        Note(2.0, 3.0, 36, 100), Note(2.0, 3.0, 52, 90),
    ]
    events = attacks(notes)
    times = np.array([e.time for e in events])
    beat, _downbeat = pulse.evidence(pulse.attack_features(times, [e.pitches for e in events], notes))
    assert beat[0] > beat[1] and beat[2] > beat[3]
    assert pulse.attack_features(times, [e.pitches for e in events], notes).shape == (5, len(pulse.FEATURES))
    assert len(pulse.BEAT_WEIGHTS) == len(pulse.DOWNBEAT_WEIGHTS) == len(pulse.FEATURES) + 1
