import numpy as np
import pytest

from pieces import BY_NAME
from video2sheet.rhythm import METERS, Meter, constant_meter, estimate_meters


def first_downbeat(piece):
    return 0.6 + float(piece.pickup) * 60 / piece.qpm


def downbeats(meter):
    return meter.beats[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]


@pytest.mark.parametrize(
    "name, time_signature, bpm",
    [
        ("ode_to_joy", "4/4", 120),
        ("minuet_in_g", "3/4", 120),
        ("greensleeves", "6/8", 60),
        ("amazing_grace", "3/4", 90),
    ],
)
def test_meter_tempo_and_bar_lines_are_found(name, time_signature, bpm):
    piece = BY_NAME[name]
    meter = estimate_meters(piece.perform(humanize=1.0, seed=5))[0]
    assert meter.time_signature == time_signature
    assert meter.bpm == pytest.approx(bpm, rel=0.03)
    assert np.min(np.abs(downbeats(meter) - first_downbeat(piece))) < 0.08


def test_a_close_call_keeps_the_right_reading_among_the_alternatives():
    """Fur Elise is in 3/8; its stream of even notes can also be heard in four. The
    right reading (three beats at 120, the same bars as 3/8) must stay on offer."""
    piece = BY_NAME["fur_elise"]
    meters = estimate_meters(piece.perform(humanize=1.0, seed=5))
    assert any(
        m.time_signature == "3/4"
        and m.bpm == pytest.approx(120, rel=0.03)
        and np.min(np.abs(downbeats(m) - first_downbeat(piece))) < 0.08
        for m in meters
    )


def test_a_given_time_signature_and_tempo_are_respected():
    piece = BY_NAME["bach_prelude_c"]
    meter = estimate_meters(piece.perform(humanize=1.0), bpm_hint=72, time_signature="4/4")[0]
    assert meter.time_signature == "4/4"
    assert meter.bpm == pytest.approx(72, rel=0.03)


def test_the_beat_is_found_when_the_accompaniment_is_as_regular_as_the_pulse():
    """Bach's prelude: steady sixteenths, so a tracker can settle on any of them. Told the
    meter and tempo, the reading must still put its bar lines where the bass notes are."""
    piece = BY_NAME["bach_prelude_c"]
    meter = estimate_meters(piece.perform(humanize=1.0, seed=3), bpm_hint=72, time_signature="4/4")[0]
    assert meter.bpm == pytest.approx(72, rel=0.03)
    assert np.min(np.abs(downbeats(meter) - first_downbeat(piece))) < 0.08


@pytest.mark.parametrize("name", ["twinkle", "jesu_joy", "fur_elise", "greensleeves"])
def test_bar_lines_are_right_when_told_the_meter_and_tempo(name):
    piece = BY_NAME[name]
    bpm = piece.qpm / float(METERS[piece.time_signature][1])
    meter = estimate_meters(piece.perform(humanize=1.0, seed=1), bpm_hint=bpm, time_signature=piece.time_signature)[0]
    assert meter.bpm == pytest.approx(bpm, rel=0.03)
    assert np.min(np.abs(downbeats(meter) - first_downbeat(piece))) < 0.08


def test_alternatives_are_distinct_and_ranked():
    meters = estimate_meters(BY_NAME["twinkle"].perform(humanize=1.0))
    assert len(meters) >= 3
    assert [m.score for m in meters] == sorted((m.score for m in meters), reverse=True)
    assert len({(m.time_signature, round(m.bpm), m.downbeat) for m in meters}) == len(meters)


def test_written_as_keeps_the_bars():
    piece = BY_NAME["fur_elise"]
    meter = estimate_meters(piece.perform(humanize=1.0), time_signature="3/4")[0]
    rewritten = meter.written_as("3/8")
    assert rewritten.beat_quarters * 2 == meter.beat_quarters
    assert rewritten.beats is meter.beats
    with pytest.raises(ValueError):
        meter.written_as("6/8")


def test_constant_meter_maps_time_to_beats():
    notes = BY_NAME["twinkle"].perform()
    meter = constant_meter(notes, 100, "4/4", 0.6)
    position = meter.position(np.array([0.6, 1.2, 3.0]))
    assert np.allclose(position - position[0], [0, 1, 4])
    assert (round(float(position[0])) - meter.downbeat) % METERS["4/4"][0] == 0


def test_too_few_notes_is_an_error():
    with pytest.raises(ValueError):
        estimate_meters(BY_NAME["twinkle"].perform()[:2])


def test_moved_bar_lines_are_described_as_a_reader_sees_them():
    notes = BY_NAME["twinkle"].perform()
    shown = constant_meter(notes, 100, "4/4", 0.6)
    assert shown.moved(1).compared_with(shown) == "Bar lines one beat later"
    assert shown.moved(2).compared_with(shown) == "Bar lines two beats later"
    assert shown.moved(-1).compared_with(shown) == "Bar lines one beat earlier"
    assert shown.moved(4).downbeat == shown.downbeat and shown.moved(1).beats is shown.beats
    assert np.min(np.abs(downbeats(shown.moved(1)) - (0.6 + 0.6))) < 1e-6  # one beat at 100 bpm later
    off_beat = constant_meter(notes, 100, "4/4", 0.9)
    assert off_beat.compared_with(shown) == "Bar lines half a beat later"
    assert constant_meter(notes, 100, "3/4", 0.6).compared_with(shown) == "3/4 at 100 bpm"
    assert constant_meter(notes, 50, "4/4", 0.6).compared_with(shown) == "4/4 at 50 bpm"


def test_bar_lines_are_put_back_in_step_after_a_held_note():
    """A note held past its time is counted as if in time, and every bar line after it is out
    of step. Moving them from that bar on leaves out the beats the held note was counted with."""
    beats = np.arange(0.0, 20.0)  # 4/4 at 60 bpm, a bar line every 4 seconds
    meter = Meter(beats, "4/4", 0, 60.0)
    struck = np.array([t for t in beats if not 6 < t < 9])  # beat 3 of bar 2 held until 9 s
    later = meter.realigned(8.0, 2, struck)
    assert list(downbeats(later)) == [0, 4, 10, 14, 18]  # the beats at 7 and 8 s are let go
    assert len(later.beats) == len(beats) - 2 and later.bpm == meter.bpm
    earlier = meter.realigned(8.2, -1, struck)  # the nearest bar line is meant
    assert list(downbeats(earlier)) == [0, 4, 7.5, 11, 15, 19]  # a beat added in the held note
    assert meter.realigned(0.0, 1, struck).downbeat == meter.moved(1).downbeat  # no bar before: all move
    for wrong in (0, 4, -4):
        with pytest.raises(ValueError, match="1 to 3 beats"):
            meter.realigned(8.0, wrong, struck)


@pytest.mark.parametrize("time_signature, qpm, per_bar", [("2/2", 100, 4), ("6/8", 60, 3)])
def test_a_given_cut_time_or_slow_six_eight_gets_whole_bars(time_signature, qpm, per_bar):
    """Where the beat followed is the quarter of a 2/2 or the eighth of a slow 6/8, the bars must
    still have their full length."""
    from video2sheet.notes import Note

    lengths = {"2/2": [2, 1, 1, 1, 1, 1, 1, 3, 1, 2, 1, 1, 4], "6/8": [1, .5, .5, .5, .5, 1, .5, 1.5, 1, .5, 1, .5, 3]}
    pitches = [67, 71, 72, 74, 72, 71, 69, 67, 69, 71, 69, 66, 67]
    notes, at = [], 0.0
    for _ in range(3):
        for length, pitch in zip(lengths[time_signature], pitches, strict=True):
            notes.append(Note(0.6 + at * 60 / qpm, 0.6 + (at + length * 0.95) * 60 / qpm, pitch, 90))
            at += length
    meter = estimate_meters(notes, time_signature=time_signature)[0]
    assert np.median(np.diff(downbeats(meter))) == pytest.approx(per_bar * 60 / qpm, rel=0.03)
