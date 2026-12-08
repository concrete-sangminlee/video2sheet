from fractions import Fraction as F

import pytest

from pieces import BY_NAME
from video2sheet import notation
from video2sheet.harmony import Key, estimate_keys, parse_key
from video2sheet.notation import ScoreOptions, build_score, metric_units, split_span
from video2sheet.notes import Note
from video2sheet.rhythm import METERS, constant_meter


def spans(start, end, time_signature, rest=False):
    return [(float(a), float(b)) for a, b in split_span(F(start), F(end), rest, time_signature)]


def test_metric_units():
    assert metric_units("4/4")[:4] == (F(4), F(2), F(1), F(1, 2))
    assert metric_units("6/8")[:3] == (F(3), F(3, 2), F(1, 2))
    assert metric_units("3/4")[:3] == (F(3), F(1), F(1, 2))


@pytest.mark.parametrize(
    "start, end, time_signature, expected",
    [
        (0, 4, "4/4", [(0, 4)]),  # whole note
        (0, 3, "4/4", [(0, 3)]),  # dotted half on beat 1
        (1, 3, "4/4", [(1, 3)]),  # quarter-half-quarter syncopation is written plainly
        ("1/2", "3/2", "4/4", [(0.5, 1.5)]),  # eighth-quarter-eighth too
        ("3/2", "5/2", "4/4", [(1.5, 2), (2, 2.5)]),  # but never across the middle of the bar
        (1, "5/2", "4/4", [(1, 2), (2, 2.5)]),
        ("1/2", "5/2", "4/4", [(0.5, 1), (1, 2), (2, 2.5)]),
        ("1/4", 1, "4/4", [(0.25, 0.5), (0.5, 1)]),  # sixteenth tied to an eighth
        ("1/2", 3, "3/4", [(0.5, 1), (1, 3)]),
        (0, "5/2", "3/4", [(0, 2), (2, 2.5)]),
        (0, 2, "6/8", [(0, 1.5), (1.5, 2)]),  # 6/8 always shows its two beats
        (1, 2, "6/8", [(1, 1.5), (1.5, 2)]),
        ("1/2", "3/2", "6/8", [(0.5, 1.5)]),
        (0, 3, "6/8", [(0, 3)]),
    ],
)
def test_notes_are_split_where_they_would_hide_the_beat(start, end, time_signature, expected):
    assert spans(start, end, time_signature) == expected


@pytest.mark.parametrize(
    "start, end, time_signature, expected",
    [
        (0, 2, "4/4", [(0, 2)]),
        (1, 3, "4/4", [(1, 2), (2, 3)]),  # rests never syncopate
        (0, 3, "4/4", [(0, 2), (2, 3)]),  # no dotted rests in simple time
        ("1/2", "3/2", "4/4", [(0.5, 1), (1, 1.5)]),
        (0, "3/2", "6/8", [(0, 1.5)]),  # a dotted quarter rest fills a 6/8 beat
    ],
)
def test_rests_follow_the_beat(start, end, time_signature, expected):
    assert spans(start, end, time_signature, rest=True) == expected


def test_keys_are_named_and_spelled():
    assert parse_key("F# minor") == Key(6, "minor")
    assert parse_key("Bb").name == "Bb major"
    assert parse_key("Am").name == "A minor"
    assert parse_key("Eb major").fifths == -3
    assert parse_key("D major").spell(61) == ("C", 1, 4)  # C sharp, not D flat
    assert parse_key("Ab major").spell(61) == ("D", -1, 4)
    assert parse_key("A minor").spell(68) == ("G", 1, 4)  # the raised leading note
    with pytest.raises(ValueError):
        parse_key("H major")


@pytest.mark.parametrize("name", list(BY_NAME))
def test_key_is_found(name):
    piece = BY_NAME[name]
    assert estimate_keys(piece.perform())[0][0].name == piece.key


def written_positions(score):
    bar_length = score.meter.beats_per_bar * score.meter.beat_quarters
    first = 0 if score.pickup else 1
    return {
        (first + index, segment.start / bar_length, pitch)
        for staff in score.bars
        for index, segments in enumerate(staff)
        for segment in segments
        if not segment.tie_from_previous
        for pitch in segment.pitches
    }


def true_meter(piece, notes):
    _, beat_quarters, _ = METERS[piece.time_signature]
    first_downbeat = 0.6 + float(piece.pickup) * 60 / piece.qpm
    return constant_meter(notes, piece.qpm / float(beat_quarters), piece.time_signature, first_downbeat)


@pytest.mark.parametrize("name", list(BY_NAME))
def test_every_note_lands_in_its_place(name):
    """With the right meter, a human-timed performance is written exactly as composed."""
    piece = BY_NAME[name]
    notes = piece.perform(humanize=1.0, seed=2)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    truth = {
        (piece.position(n)[0], piece.position(n)[1] / piece.bar_length, n.pitch) for n in piece.truth()
    }
    assert written_positions(score) == truth
    assert score.pickup == piece.pickup


def test_bars_are_full():
    piece = BY_NAME["entertainer"]
    notes = piece.perform(humanize=1.0)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    bar_length = score.meter.beats_per_bar * score.meter.beat_quarters
    for staff in score.bars:
        for index, segments in enumerate(staff):
            expected = score.pickup if (index == 0 and score.pickup) else bar_length
            assert sum(s.end - s.start for s in segments) == expected
            assert all(a.end == b.start for a, b in zip(segments, segments[1:]))


def test_triplets_are_written_as_triplets():
    piece = BY_NAME["jesu_joy"]
    notes = piece.perform(humanize=1.0)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    assert score.stats["triplet_beats"] >= 10
    lengths = {s.end - s.start for segments in score.bars[0] for s in segments if s.pitches}
    assert F(1, 3) in lengths
    plain = build_score(notes, true_meter(piece, notes), parse_key(piece.key), ScoreOptions(triplets=False))
    assert plain.stats["triplet_beats"] == 0


def test_hands_are_split_and_melody_can_stand_alone():
    piece = BY_NAME["twinkle"]
    notes = piece.perform()
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    right = {p for e in score.staves[0] for p in e.pitches}
    left = {p for e in score.staves[1] for p in e.pitches}
    assert min(right) >= 60 and max(left) < 60
    melody = build_score(notes, true_meter(piece, notes), parse_key(piece.key), ScoreOptions(arrangement="melody"))
    assert len(melody.staves) == 1
    assert all(len(e.pitches) == 1 for e in melody.staves[0])


def test_musicxml_and_midi_are_written(tmp_path):
    piece = BY_NAME["greensleeves"]
    notes = piece.perform()
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key), ScoreOptions(title="Greensleeves"))
    xml = score.write_musicxml(tmp_path / "score.musicxml").read_text()
    assert "<fifths>0</fifths>" in xml and "<beats>6</beats>" in xml and "Greensleeves" in xml
    assert score.write_midi(tmp_path / "score.mid").stat().st_size > 100


def test_bad_options_are_refused():
    notes = [Note(0.5 * i, 0.5 * i + 0.4, 60 + i, 80) for i in range(8)]
    meter = constant_meter(notes, 120, "4/4", 0.0)
    with pytest.raises(ValueError):
        build_score(notes, meter, Key(0, "major"), ScoreOptions(finest="64th"))
    with pytest.raises(ValueError):
        build_score(notes, meter, Key(0, "major"), ScoreOptions(min_velocity=127))
    assert notation.arrange(notes, meter, ScoreOptions(transpose=2))[0][0][0].pitches == (62,)
