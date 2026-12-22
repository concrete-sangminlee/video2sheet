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


def test_a_spread_first_chord_is_one_beat():
    # The first chord heard as two attacks 40 ms apart, each as strong a beat as the other. They
    # were once taken for two beats, which put every later bar one bar late.
    times = np.concatenate([[0.61, 0.65], 1.6 + np.arange(16)])
    strong = np.full(len(times), 8.0)
    path = pulse.follow(times, strong, np.zeros(len(times)), 2)
    assert np.diff(path.beats).min() > 0.2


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


def test_the_evidence_at_an_attack_depends_only_on_its_surroundings():
    """The network looks some thirty attacks either way, so a long piece is judged bar by bar."""
    notes = perform(0.5 + 0.5 * np.arange(120))
    events = attacks(notes)
    features = pulse.attack_features(np.array([e.time for e in events]), [e.pitches for e in events], notes)
    beat, downbeat = pulse.evidence(features)
    assert beat.shape == downbeat.shape == (len(events),)
    changed = features.copy()
    changed[80:] = 0.0
    beat_changed, downbeat_changed = pulse.evidence(changed)
    np.testing.assert_allclose(beat_changed[:50], beat[:50])
    np.testing.assert_allclose(downbeat_changed[:50], downbeat[:50])
    assert not np.allclose(beat_changed[70:80], beat[70:80])


def test_a_single_line_is_told_from_piano_music():
    beats = 0.5 + 0.5 * np.arange(24)
    # A violin alone: one note at a time, each ringing a little into the next.
    line = [Note(t, t + 0.58, 67 + k % 7, 80) for k, t in enumerate(beats)]
    events = attacks(line)
    assert pulse.single_line([e.pitches for e in events], line)
    piano = perform(beats)
    events = attacks(piano)
    assert not pulse.single_line([e.pitches for e in events], piano)
    # Two voices, one holding while the other moves, is not a single line either.
    held = line + [Note(t, t + 1.9, 55, 70) for t in beats[::4]]
    events = attacks(held)
    assert not pulse.single_line([e.pitches for e in events], held)


def test_a_short_tune_is_followed_from_end_to_end():
    # A violin alone, as transcribed: five seconds, a long note and a rest in the middle.
    # The beat once skipped nearly all of it (two beats, from 2.06 to 3.29 s).
    played = [(0.63, 0.17, 62), (0.80, 0.20, 63), (1.00, 0.34, 64), (1.15, 2.14, 72), (1.51, 0.37, 64),
              (2.06, 0.35, 64), (3.29, 0.28, 72), (3.46, 0.16, 74), (3.62, 0.17, 75), (3.80, 0.31, 76),
              (3.98, 0.28, 72), (4.17, 0.26, 74), (4.34, 0.46, 76), (4.70, 0.34, 71), (4.89, 0.48, 74),
              (5.26, 1.55, 72)]  # fmt: skip
    notes = [Note(start, start + length, pitch, 90) for start, length, pitch in played]
    for path in track(notes):
        assert path.beats[0] < 1.8 and path.beats[-1] > 4.1  # within a quarter of its length of the ends
        assert len(path.beats) >= 6


@pytest.mark.parametrize("held", [4, 6])
def test_a_long_held_note_does_not_put_the_bars_out_of_step(held):
    # A violin alone, 4/4: three bars, a note held for a whole bar or longer, three bars more.
    # A step once covered three beats at the most, so four held beats were counted as three and
    # every bar line after them came a beat late.
    tune = [(67, 1), (69, 1), (71, 1), (72, 1), (74, 2), (71, 1), (67, 1), (69, 1), (71, 1), (69, 1), (66, 1),
            (67, held), *([(71, 1), (69, 1)] if held == 6 else []), (74, 2), (72, 1), (71, 1),
            (69, 1), (71, 1), (72, 1), (69, 1), (67, 4)]  # fmt: skip
    beat, notes = 0, []
    for pitch, length in tune:
        notes.append(Note(0.6 * beat, 0.6 * (beat + 0.95 * length), pitch, 90))
        beat += length
    found = path_with(track(notes), 4).beats
    inside = found[(found > 0.6 * 11.5) & (found < 0.6 * (12 + held + 0.5))]
    assert np.allclose(inside, 0.6 * np.arange(12, 12 + held + 1), atol=0.03)
