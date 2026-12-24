import itertools
from collections import Counter
from fractions import Fraction as F

import numpy as np
import pytest

from pieces import BY_NAME
from video2sheet import notation
from video2sheet.harmony import Key, estimate_keys, parse_key
from video2sheet.notation import ScoreOptions, build_score, metric_units, split_span
from video2sheet.notes import Note
from video2sheet.rhythm import METERS, Meter, constant_meter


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
        ("1/4", 1, "4/4", [(0.25, 1)]),  # a dotted eighth after a sixteenth, inside one beat
        ("1/4", 2, "4/4", [(0.25, 1), (1, 2)]),  # and tied on over the next beat
        ("1/2", 2, "4/4", [(0.5, 1), (1, 2)]),  # the same shape across a beat is still split
        ("1/4", "3/4", "4/4", [(0.25, 0.75)]),  # sixteenth-eighth-sixteenth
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
        for staff in score.voices
        for voice in staff
        for index, segments in enumerate(voice)
        for segment in segments or []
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
    for voice in (v for staff in score.voices for v in staff):
        for index, segments in enumerate(voice):
            if segments is None:
                continue  # the second voice is silent in this bar
            expected = score.pickup if (index == 0 and score.pickup) else bar_length
            if index == len(voice) - 1 and score.pickup:
                expected = bar_length - score.pickup  # the last bar and the pickup make one bar
            assert sum(s.end - s.start for s in segments) == expected
            assert all(a.end == b.start for a, b in itertools.pairwise(segments))


def test_held_notes_keep_their_length_in_a_second_voice(tmp_path):
    """Bach's prelude: a held bass note, a held middle note and running sixteenths."""
    from run import placement
    from video2sheet import render

    piece = BY_NAME["bach_prelude_c"]
    notes = piece.perform(humanize=1.0, seed=2)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    placed, right_length, _ = placement(piece, score)
    assert placed == 1.0 and right_length == 1.0
    assert score.stats["bars_with_two_voices"] >= 4
    assert any(e.voice == 1 for staff in score.staves for e in staff)
    xml_path = score.write_musicxml(tmp_path / "score.musicxml")
    assert "<voice>2</voice>" in xml_path.read_text()
    assert len(render.render_svg(xml_path)) == 1  # the engraver accepts two voices on a staff

    one_voice = build_score(notes, true_meter(piece, notes), parse_key(piece.key), ScoreOptions(voices=1))
    assert one_voice.stats["bars_with_two_voices"] == 0
    assert all(e.voice == 0 for staff in one_voice.staves for e in staff)
    assert placement(piece, one_voice)[1] < 0.9  # the held notes are cut short without it


def test_note_lengths_are_right_across_the_test_pieces():
    from run import placement

    shares = []
    for piece in BY_NAME.values():
        notes = piece.perform(humanize=1.0, seed=2)
        shares.append(placement(piece, build_score(notes, true_meter(piece, notes), parse_key(piece.key)))[1])
    assert sum(shares) / len(shares) > 0.97
    assert min(shares) > 0.85


def test_the_last_note_does_not_ring_into_extra_bars():
    piece = BY_NAME["twinkle"]
    notes = piece.perform()
    last = max(n.start for n in notes)
    ringing = [n if n.start < last else type(n)(n.start, n.end + 9.0, n.pitch, n.velocity) for n in notes]
    score = build_score(ringing, true_meter(piece, notes), parse_key(piece.key))
    assert score.stats["measures"] == 8


def test_a_note_that_stopped_is_not_tied_over_the_beat():
    """Für Elise: an eighth note, a sixteenth rest, then the arpeggio."""
    piece = BY_NAME["fur_elise"]
    notes = piece.perform(humanize=1.0, seed=2)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    bar_2 = score.bars[0][2]  # the pickup bar is first
    assert (bar_2[0].pitches, bar_2[0].end - bar_2[0].start, bar_2[0].tie_to_next) == ((69,), F(1, 2), False)
    assert not bar_2[1].pitches and bar_2[1].end - bar_2[1].start == F(1, 4)


def test_triplets_are_written_as_triplets():
    piece = BY_NAME["jesu_joy"]
    notes = piece.perform(humanize=1.0)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    assert score.stats["triplet_beats"] >= 10
    lengths = {s.end - s.start for segments in score.bars[0] for s in segments if s.pitches}
    assert F(1, 3) in lengths
    plain = build_score(notes, true_meter(piece, notes), parse_key(piece.key), ScoreOptions(triplets=False))
    assert plain.stats["triplet_beats"] == 0


def test_eighths_played_unevenly_are_not_written_as_sixteenths():
    """A player's eighths come a little early or late; where nothing in the piece sits
    halfway between two eighths, an attack that wavers past the middle is still an eighth.
    Sixteenths and dotted rhythms played evenly keep their sixteenths."""
    eighth = 0.25  # seconds, at 120 quarter notes a minute

    def line(step: float, places: list[float], wavers: list[float]) -> list[Note]:
        return [Note(1.0 + p * step + w, 1.0 + p * step + w + 0.1, 72 + i % 5, 90)
                for i, (p, w) in enumerate(zip(places, wavers, strict=True))]

    def starts(notes: list[Note]) -> list[F]:
        meter = constant_meter(notes, 120, "4/4", 1.0)
        staves, _ = notation.arrange(notes, meter, ScoreOptions(arrangement="melody"))
        return [e.start - staves[0][0].start for e in staves[0]]

    late = [0.07, 0.0, -0.03, 0.01, 0.08, -0.01, 0.02, 0.0, -0.075, 0.01, 0.03, 0.0, 0.075, 0.0, -0.02, 0.01] * 2
    assert starts(line(eighth, list(range(32)), late)) == [F(i, 2) for i in range(32)]

    even = [0.0, 0.01, -0.01, 0.005] * 8
    assert starts(line(eighth / 2, list(range(32)), even)) == [F(i, 4) for i in range(32)]
    dotted = [i // 2 * 2 + (1.5 if i % 2 else 0) for i in range(32)]  # a dotted eighth and a sixteenth
    assert starts(line(eighth, dotted, even)) == [F(int(p * 2), 4) for p in dotted]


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


def test_a_violin_part_is_one_treble_staff_in_the_violins_range(tmp_path):
    import pretty_midi

    piece = BY_NAME["twinkle"]
    notes = piece.perform()
    meter = true_meter(piece, notes)
    score = build_score(notes, meter, parse_key(piece.key), ScoreOptions(arrangement="violin"))
    melody = build_score(notes, meter, parse_key(piece.key), ScoreOptions(arrangement="melody"))
    assert len(score.staves) == 1 and all(len(e.pitches) == 1 for e in score.staves[0])
    assert [e.pitches for e in score.staves[0]] == [e.pitches for e in melody.staves[0]]  # already in range
    assert score.stats["octave_shift"] == 0 and score.stats["low_notes_raised"] == 0
    xml = score.write_musicxml(tmp_path / "violin.musicxml").read_text()
    assert "<sign>G</sign>" in xml and "<sign>F</sign>" not in xml and "Violin" in xml
    midi = pretty_midi.PrettyMIDI(str(score.write_midi(tmp_path / "violin.mid")))
    assert [(i.program, i.name) for i in midi.instruments] == [(40, "Violin")]


def test_a_low_line_is_moved_up_for_the_violin():
    low, high = notation.VIOLIN_RANGE
    bass = [Note(0.5 * i, 0.5 * i + 0.4, pitch, 80) for i, pitch in enumerate([36, 40, 43, 48, 43, 40, 38, 36])]
    meter = constant_meter(bass, 120, "4/4", 0.0)
    staves, stats = notation.arrange(bass, meter, ScoreOptions(arrangement="violin"))
    pitches = [p for e in staves[0] for p in e.pitches]
    assert stats["octave_shift"] == 24 and stats["low_notes_raised"] == 0
    assert pitches == [60, 64, 67, 72, 67, 64, 62, 60]

    # Notes the violin can play below middle C stay in its part, though a piano's left hand would take them.
    tune = [Note(0.5 * i, 0.5 * i + 0.4, pitch, 80) for i, pitch in enumerate([67, 64, 60, 57, 55, 59, 62, 67])]
    staves, stats = notation.arrange(tune, meter, ScoreOptions(arrangement="violin"))
    assert [p for e in staves[0] for p in e.pitches] == [67, 64, 60, 57, 55, 59, 62, 67]
    assert stats["octave_shift"] == 0 and stats["low_notes_raised"] == 0

    # One stray low note in a line that fits is raised on its own; the rest stays put.
    line = [67, 69, 71, 50, 72, 74, 76, 79, 76, 74, 72, 71, 69, 67, 69, 71]
    tune = [Note(0.5 * i, 0.5 * i + 0.4, pitch, 80) for i, pitch in enumerate(line)]
    staves, stats = notation.arrange(
        tune, constant_meter(tune, 120, "4/4", 0.0), ScoreOptions(arrangement="violin", split_pitch=40)
    )
    pitches = [p for e in staves[0] for p in e.pitches]
    assert stats["octave_shift"] == 0 and stats["low_notes_raised"] == 1
    assert pitches == [62 if p == 50 else p for p in line]
    assert all(low <= p <= high for p in pitches)


def test_a_violin_part_keeps_its_held_note_over_the_accompaniment():
    held = Note(0.0, 1.95, 79, 100)  # a whole bar at 120 bpm
    under = [Note(t, t + 0.45, p, 70) for t, p in ((0.5, 60), (1.0, 64), (1.5, 67))]
    after = Note(2.0, 2.9, 81, 100)
    notes = [held, *under, after]
    meter = constant_meter(notes, 120, "4/4", 0.0)
    staves, _ = notation.arrange(notes, meter, ScoreOptions(arrangement="violin"))
    assert [(e.pitches, e.end - e.start) for e in staves[0]][:2] == [((79,), 4), ((81,), 2)]
    # The melody arrangement still takes the top of every attack in the right hand.
    staves, _ = notation.arrange(notes, meter, ScoreOptions(arrangement="melody"))
    assert [e.pitches for e in staves[0]] == [(79,), (67,), (81,)]


def test_the_accompaniment_does_not_fill_the_violins_short_rests():
    """While the violin rests for half a beat, the top of the piano's arpeggio is not the violin;
    a violin alone dipping an octave for a moment (a string crossing) is."""
    violin = [Note(0.0, 0.45, 76, 100), Note(0.75, 1.2, 72, 100), Note(1.25, 1.95, 74, 100)]
    dip = Note(0.5, 0.74, 57, 70)  # A3, the top of the arpeggio, while the violin rests
    piano = [Note(0.0, 1.9, 45, 70), Note(0.25, 1.9, 52, 70), dip]
    meter = constant_meter(violin, 120, "4/4", 0.0)
    staves, _ = notation.arrange(violin + piano, meter, ScoreOptions(arrangement="violin"))
    assert [e.pitches for e in staves[0]] == [(76,), (72,), (74,)]
    staves, _ = notation.arrange([*violin, dip], meter, ScoreOptions(arrangement="violin"))
    assert [e.pitches for e in staves[0]] == [(76,), (57,), (72,), (74,)]


def test_an_accompaniment_attacked_just_before_the_violin_is_not_the_violin():
    """In a real ensemble the other parts often attack a moment before the violin's soft bow,
    and that moment can fall in the slot before the violin's note. Their chord, still sounding
    under the violin's note, is not the violin's; a violin alone moving up quickly is."""
    violin = [Note(0.0, 0.98, 71, 100), Note(1.08, 1.98, 72, 100)]  # starts a sixteenth after the chord
    chord = [Note(1.0, 1.98, 60, 70), Note(1.0, 1.98, 64, 70)]
    meter = constant_meter(violin, 120, "4/4", 0.0)
    staves, _ = notation.arrange(violin + chord, meter, ScoreOptions(arrangement="violin"))
    first, second = staves[0]
    assert (first.pitches, second.pitches, second.start - first.start) == ((71,), (72,), 2)
    run = [Note(0.0, 0.98, 71, 100), Note(1.0, 1.1, 64, 100), Note(1.12, 1.98, 72, 100)]
    staves, _ = notation.arrange(run, meter, ScoreOptions(arrangement="violin"))
    assert [e.pitches for e in staves[0]] == [(71,), (64,), (72,)]


def test_a_note_under_the_join_of_two_violin_notes_is_not_the_violins():
    """Winds or strings in the violin's register move under its notes: a note that starts while
    one violin note sounds and goes on into the next, which follows without a gap, is theirs.
    The violin's own lower note between two others stays, and so does any such note where
    nothing else sounds (a violin alone whose notes ring into each other in a room)."""
    violin = [Note(0.0, 1.02, 74, 100), Note(1.0, 1.95, 76, 100)]
    alto = Note(0.8, 1.3, 67, 80)  # starts under the first note, goes on under the second
    bass = Note(0.0, 1.95, 50, 80)
    meter = constant_meter(violin, 120, "4/4", 0.0)

    def line(notes: list[Note]) -> list[tuple[int, ...]]:
        staves, _ = notation.arrange(notes, meter, ScoreOptions(arrangement="violin"))
        return [e.pitches for e in staves[0]]

    assert line([*violin, alto, bass]) == [(74,), (76,)]
    assert line([*violin, alto]) == [(74,), (67,), (76,)]
    own = [Note(0.0, 0.85, 74, 100), Note(0.75, 1.3, 67, 100), Note(1.25, 1.95, 76, 100)]  # rings on, then moves
    assert line([*own, bass]) == [(74,), (67,), (76,)]


def test_a_violin_alone_keeps_a_low_note_under_the_last_ones_ringing():
    """In a room the note before rings on under the next. Over an accompaniment a lower note under
    a held one is the accompaniment's; alone it is the line's own."""
    phrase = [Note(0.0, 0.5, 71, 100), Note(0.5, 1.0, 72, 100), Note(1.0, 1.9, 71, 100), Note(1.5, 4.0, 67, 100)]
    meter = constant_meter(phrase, 120, "4/4", 0.0)

    def line(notes: list[Note]) -> list[tuple[int, ...]]:
        staves, _ = notation.arrange(notes, meter, ScoreOptions(arrangement="violin"))
        return [e.pitches for e in staves[0]]

    assert line(phrase) == [(71,), (72,), (71,), (67,)]
    assert line([*phrase[:3], Note(1.5, 1.8, 67, 100)]) == [(71,), (72,), (71,), (67,)]  # and a quick one
    chords = [Note(t, t + 0.9, p, 80) for t in (0.0, 1.0, 2.0, 3.0) for p in (43, 47)]
    assert line([*phrase, *chords]) == [(71,), (72,), (71,)]


def test_a_violins_broken_chords_are_its_own_though_the_strings_ring_on():
    """Every note is played after the one before, and the top one rings on under the next two."""
    chord = [67, 71, 74, 79, 74, 71] * 4
    notes = [Note(0.25 * k, 0.25 * k + (0.75 if p == 79 else 0.32), p, 90) for k, p in enumerate(chord)]
    meter = constant_meter(notes, 120, "3/4", 0.0)
    staves, _ = notation.arrange(notes, meter, ScoreOptions(arrangement="violin"))
    assert [p for e in staves[0] for p in e.pitches] == chord


def test_pages_engrave_in_any_thread(tmp_path):
    """The web page engraves in its job thread; the fonts must be found there and after."""
    import threading

    from video2sheet import render

    piece = BY_NAME["twinkle"]
    notes = piece.perform(humanize=0.0, seed=1)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    xml_path = score.write_musicxml(tmp_path / "s.musicxml")
    pages = []
    worker = threading.Thread(target=lambda: pages.append(render.render_svg(xml_path)))
    worker.start()
    worker.join()
    pages.append(render.render_svg(xml_path))
    assert len(pages) == 2 and all(p and "<svg" in p[0] for p in pages)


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


def test_notes_json_reads_back(tmp_path):
    import json

    from video2sheet.notes import load_notes, save_notes

    notes = [
        Note(start=0.5, end=1.25, pitch=60, velocity=80),
        Note(start=1.0, end=3.0, pitch=64, velocity=70, changes=(2.0, 2.5)),
    ]
    save_notes(notes, tmp_path / "notes.json")
    assert load_notes(tmp_path / "notes.json") == notes
    # A note with no bow change is written as before, so older files read back the same.
    assert "changes" not in json.loads((tmp_path / "notes.json").read_text())[0]


def test_a_faint_bow_change_starts_a_new_note_only_on_a_beat():
    """A repeated note is bowed on a beat. A held note's sound wavers in a room, and a dip
    found off the beat is taken as that: the note stays held."""
    before = Note(0.0, 0.45, 76, 100)
    meter = constant_meter([before, Note(0.5, 2.45, 74, 100)], 120, "4/4", 0.0)  # a beat every 0.5 s

    def written(changes):
        held = Note(0.5, 2.45, 74, 100, changes=changes)
        staves, _ = notation.arrange([before, held], meter, ScoreOptions(arrangement="violin"))
        return [(e.pitches, e.end - e.start) for e in staves[0]]

    assert written(()) == [((76,), 1), ((74,), 4)]
    assert written((1.52,)) == [((76,), 1), ((74,), 2), ((74,), 2)]  # on beat 3
    assert written((1.0, 2.0)) == [((76,), 1), ((74,), 1), ((74,), 2), ((74,), 1)]
    assert written((1.25,)) == written(())  # halfway between two beats
    assert written((1.65,)) == written(())  # nearly a third of a beat off


@pytest.mark.parametrize("name, first_number", [("twinkle", 1), ("greensleeves", 0)])
def test_each_written_bar_knows_its_place_in_the_recording(name, first_number):
    piece = BY_NAME[name]
    notes = piece.perform()
    meter = true_meter(piece, notes)
    score = build_score(notes, meter, parse_key(piece.key))
    starts = score.bar_starts()
    assert [number for number, _ in starts] == list(range(first_number, first_number + len(score.bars[0])))
    lines = meter.beats[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]
    assert all(np.min(np.abs(lines - at)) < 1e-6 for _, at in starts)
    assert np.allclose(np.diff([at for _, at in starts]), meter.beats_per_bar * 60 / meter.bpm)


def test_a_note_held_through_beats_left_out_has_a_fermata(tmp_path):
    from music21.expressions import Fermata

    beats = np.arange(0.0, 20.0)  # 4/4 at 60 bpm; beat 3 of bar 2 (6 s) held until 9 s
    notes = [Note(t, t + 0.95, 67, 80) for t in beats[:-2] if not 6 <= t < 9] + [Note(6.0, 8.95, 72, 80)]
    meter = Meter(beats, "4/4", 0, 60.0)
    options = ScoreOptions(arrangement="violin")
    assert build_score(notes, meter, parse_key("C major"), options).stats["fermatas"] == 0
    realigned = meter.realigned(8.0, 2, np.array([n.start for n in notes]))
    assert realigned.held == (7.0, 8.0) and realigned.moved(1).held == realigned.held
    score = build_score(notes, realigned, parse_key("C major"), options)
    marked = [n for n in score.stream.recurse().notes if any(isinstance(e, Fermata) for e in n.expressions)]
    assert score.stats["fermatas"] == 1 and [n.pitch.midi for n in marked] == [72]
    assert marked[0].duration.quarterLength == 1  # written as the quarter it is; the fermata holds it
    assert "<fermata" in score.write_musicxml(tmp_path / "score.musicxml").read_text()


@pytest.mark.parametrize("name", ["amazing_grace", "ode_to_joy", "entertainer"])
def test_bar_times_say_which_bar_is_heard(name):
    """The page marks the bar being played from these times: each note of the played-back
    score must sound while its own bar is marked."""
    piece = BY_NAME[name]
    notes = piece.perform(humanize=1.0, seed=2)
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key))
    starts = score.bar_times()
    seconds_per_quarter = 60 / score.quarter_bpm
    bar_length = float(score.meter.beats_per_bar * score.meter.beat_quarters)
    assert len(starts) == len(score.bars[0]) and starts[0] == 0
    assert np.allclose(np.diff(starts[1:]), bar_length * seconds_per_quarter)
    if score.pickup:
        assert starts[1] == pytest.approx(float(score.pickup) * seconds_per_quarter)

    def bar_at(time):
        return max(index for index, start in enumerate(starts) if start <= time + 1e-6)

    heard = Counter(bar_at(start) for staff in score.played() for start, _, _ in staff)
    written = Counter(
        index
        for staff in score.voices
        for voice in staff
        for index, segments in enumerate(voice)
        for segment in segments or []
        if not segment.tie_from_previous
        for _ in segment.pitches
    )
    assert heard == written


def played(places: list[float], pitches: list[int], lengths: list[float] | None = None) -> list[Note]:
    """Notes at these places (quarter notes), at 120 a minute from 1.0 s."""
    if lengths is None:
        lengths = [*np.diff(places), 1.0]
    return [Note(1 + p / 2, 1 + (p + length * 0.95) / 2, pitch, 90)
            for p, pitch, length in zip(places, pitches, lengths, strict=True)]


def violin_line(notes: list[Note], time_signature: str = "4/4", bpm: float = 120):
    staves, stats = notation.arrange(
        notes, constant_meter(notes, bpm, time_signature, 1.0), ScoreOptions(arrangement="violin")
    )
    return [(e.start - staves[0][0].start, e.pitches[0]) for e in staves[0]], stats


def test_a_violin_note_that_enters_late_is_written_on_its_beat_and_a_syncopation_is_not():
    late = played([0, 1, 2.2, 3, 4, 5, 6, 7], [67, 69, 71, 72, 74, 72, 71, 69])  # the third after a breath
    assert [float(start) for start, _ in violin_line(late)[0]] == [0, 1, 2, 3, 4, 5, 6, 7]
    song = [0, 0.75, 1.75, 2.75, 3.5, 4.75, 6, 7]  # struck squarely a sixteenth before the beats
    assert [float(start) for start, _ in violin_line(played(song, [67, 69, 71, 72, 74, 72, 71, 69]))[0]] == song


def test_a_violin_alone_keeps_its_notes_below_g3():
    """A recording that sounds low, or a viola's: no other part plays, so the low notes are the tune's."""
    line = [57, 54, 52, 54, 57, 54, 57, 62] * 2
    found, stats = violin_line(played(list(range(16)), line))
    assert len(found) == 16
    assert stats["octave_shift"] or stats["low_notes_raised"]


def test_three_eighths_in_a_quarter_are_a_triplet_in_cut_time():
    places = [0, 1, 1 + 1 / 3, 1 + 2 / 3, 2, 3, 4, 5, 6, 7]
    notes = played(places, [67, 69, 71, 72, 74, 72, 71, 69, 67, 66])
    score = build_score(notes, constant_meter(notes, 60, "2/2", 1.0), parse_key("G major"),
                        ScoreOptions(arrangement="violin"))
    assert score.stats["triplet_beats"] == 1
    segments = [s for bar in score.bars[0] for s in bar if s.pitches]
    assert len(segments) == len(places)
    assert [s.end - s.start for s in segments][:5] == [1, F(1, 3), F(1, 3), F(1, 3), 1]


def test_two_uneven_notes_are_a_triplet_only_in_a_swing():
    def triplets(places):
        notes = played(places, [67 + i % 5 for i in range(len(places))])
        score = build_score(notes, constant_meter(notes, 120, "4/4", 1.0), parse_key("C major"),
                            ScoreOptions(arrangement="violin"))
        return score.stats["triplet_beats"]

    straight = [p / 2 for p in range(32)]
    straight[9] += 0.16  # one off-beat eighth played late
    assert triplets(straight) == 0
    assert triplets([beat + part for beat in range(16) for part in (0, 2 / 3)]) >= 15


def test_the_last_bar_and_the_pickup_make_one_bar():
    notes = played([2, 3, 4, 5, 6, 7, 8, 9], [62, 67, 71, 67, 71, 69, 66, 67], [1, 1, 1, 1, 1, 1, 1, 2.9])
    score = build_score(notes, constant_meter(notes, 120, "3/4", 1.0), parse_key("G major"),
                        ScoreOptions(arrangement="violin"))
    assert score.pickup == 1
    last = score.bars[0][-1]
    assert [s.end - s.start for s in last] == [2]


def test_a_raised_note_is_spelled_as_one():
    def names(key: str, pitches: list[int]) -> list[str]:
        notes = played(list(range(len(pitches))), pitches)
        score = build_score(notes, constant_meter(notes, 120, "4/4", 1.0), parse_key(key), ScoreOptions())
        return [n.name for n in score.stream.recurse().notes if n.isNote]

    assert names("C major", [74, 75, 76, 72]) == ["D", "D#", "E", "C"]
    assert names("C major", [74, 75, 75, 76]) == ["D", "D#", "D#", "E"]  # a repeated note keeps its name
    assert names("C major", [76, 75, 74, 72]) == ["E", "E-", "D", "C"]  # falling, it is the lowered one


def test_accidentals_are_printed_where_a_player_needs_them(tmp_path):
    """Read the signs back as a player would: the key signature, then the signs since the bar line."""
    import xml.etree.ElementTree as ET

    rng = np.random.default_rng(4)
    pitches = [int(p) for p in 72 + np.cumsum(rng.integers(-2, 3, 64)) % 12]
    notes = played([i / 2 for i in range(64)], pitches)
    key = parse_key("D major")
    score = build_score(notes, constant_meter(notes, 120, "4/4", 1.0), key, ScoreOptions(arrangement="violin"))
    root = ET.parse(score.write_musicxml(tmp_path / "s.musicxml")).getroot()
    signs = {"sharp": 1, "flat": -1, "natural": 0}
    for measure in root.iter("measure"):
        line = {}
        for element in measure.iter("note"):
            pitch = element.find("pitch")
            if pitch is None:
                continue
            place = pitch.findtext("step") + pitch.findtext("octave")
            before = line.get(place, 1 if place[0] in "FC" else 0)
            sign = element.findtext("accidental")
            now = signs[sign] if sign else before
            assert now == int(pitch.findtext("alter") or 0) or element.find("tie") is not None
            assert sign is None or place not in line or now != before  # never twice for nothing
            line[place] = now
    assert root.findall(".//barline/bar-style")[-1].text == "light-heavy"


def test_the_midi_file_has_the_scores_meter_and_key(tmp_path):
    import pretty_midi

    piece = BY_NAME["amazing_grace"]
    notes = piece.perform()
    score = build_score(notes, true_meter(piece, notes), parse_key("G major"))
    midi = pretty_midi.PrettyMIDI(str(score.write_midi(tmp_path / "score.mid")))
    signatures = [(t.numerator, t.denominator, round(t.time, 2)) for t in midi.time_signature_changes]
    assert signatures == [(1, 4, 0.0), (3, 4, round(60 / score.quarter_bpm, 2))]
    assert [k.key_number for k in midi.key_signature_changes] == [7]
