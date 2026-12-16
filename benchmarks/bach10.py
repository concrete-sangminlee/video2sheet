"""Measure violin parts written from real recordings: the Bach10 chorales.

    python benchmarks/bach10.py --bach10 /path/Bach10 [--solo] [--room] [--half test|train|all]

violin.py renders its pieces with a soundfont. Here a real violinist plays the melody of
ten Bach chorales, with a clarinet, a saxophone and a bassoon on the other three lines
(`--solo`: the violin's own track). Each note's start and end in the recording were
found by alignment and checked by hand. With `--room` the recording is made to sound
like one from a video, as in violin.py (needs ffmpeg). The audio is transcribed with the
general note model and written as a violin part with only the time signature given, as
the page does when that is all that is chosen:

  heard   share of the violin's notes the note model found (right pitch, start within 100 ms;
          the hand-checked starts of soft bowed attacks are less exact than a rendering's)
  found   share of the violin's notes written with the right pitch where they are played
          (the written place, turned back into time by the beats found, within 150 ms)
  extra   share of the written notes that are not the violin's
  rhythm  share of two violin notes in a row, both found, written as far apart as the score
          has them (in beats; a beat followed at twice or half the speed is taken as it comes)
  bars    F-measure of the bar lines with the time signature given (within 150 ms); chorales
          hold the end of each line (a fermata), which the beat has to wait through
  tap     the same for the best of the other placings the page offers under the score
  fixed   the same after that and up to two moves of the bar lines "from bar N on", each the
          one a reader would choose (a held note counted as if in time puts every bar line
          after it out of step, and no placing of the whole piece can mend that)
  alone   the same as bars, with nothing given

Data (not part of this repository): Bach10 v1.1 by Zhiyao Duan and Bryan Pardo, described
in http://www2.ece.rochester.edu/~zduan/resource/Bach10%20Dataset_v1.0.pdf; a copy is at
https://github.com/flippy-fyp/Bach10_v1.1. Cite their papers if you publish results.
Pieces 1, 3, 5, 7 and 9 are the half to fit on (--half train); the even ones are held out
and reported by default.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from soundfont import like_a_video
from video2sheet import notation
from video2sheet.harmony import estimate_keys
from video2sheet.notes import Note
from video2sheet.pipeline import READINGS, analyze, other_readings
from video2sheet.rhythm import Meter, attacks, estimate_meters
from video2sheet.transcribe import options_for, transcribe

HEARD_WITHIN = 0.1
WRITTEN_WITHIN = 0.15
BAR_WITHIN = 0.15
FIXES = 2  # moves of the bar lines from one bar on, for `fixed`


def _violin_rows(folder: Path) -> np.ndarray:
    """The alignment's rows for the violin (part 1): time in the recording and in the score
    (both in ms) and the pitch, in the order played."""
    rows = np.loadtxt(folder / f"{folder.name}.txt", ndmin=2)
    rows = rows[rows[:, 3] == 1]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def violin_notes(folder: Path) -> list[Note]:
    """The violin's notes as played. The alignment gives only where each note starts; a
    chorale's line is legato, so each note is taken to last until the next one."""
    rows = _violin_rows(folder)
    starts = rows[:, 0] / 1000
    ends = np.append(starts[1:], starts[-1] + 0.5)
    return [Note(start=float(a), end=float(b), pitch=int(p), velocity=80)
            for a, b, p in zip(starts, ends, rows[:, 2], strict=True)]


def score_places(folder: Path) -> np.ndarray:
    """Where each of the violin's notes (in the order played) stands in the score, in beats."""
    import pretty_midi

    beats = np.array(pretty_midi.PrettyMIDI(str(folder / f"{folder.name}.mid")).get_beats())
    places = np.interp(_violin_rows(folder)[:, 1] / 1000, beats, np.arange(len(beats)))
    return np.round(places * 24) / 24


def true_bar_lines(folder: Path) -> tuple[str, np.ndarray]:
    """The time signature, and the bar lines in the recording: the score's bar lines, carried
    into the performance through the violin's notes (each is aligned to its place in the score)."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(folder / f"{folder.name}.mid"))
    signature = midi.time_signature_changes[0]
    rows = _violin_rows(folder)
    times, score_times = rows[:, 0] / 1000, rows[:, 1] / 1000
    order = np.argsort(score_times, kind="stable")
    score_times, times = score_times[order], times[order]
    downbeats = np.array(midi.get_downbeats())
    inside = (downbeats >= score_times[0]) & (downbeats <= score_times[-1])
    return f"{signature.numerator}/{signature.denominator}", np.interp(downbeats[inside], score_times, times)


def heard(detected: list[Note], played: list[Note]) -> float:
    return float(np.mean([any(d.pitch == p.pitch and abs(d.start - p.start) <= HEARD_WITHIN for d in detected)
                          for p in played]))


def written_line(score: notation.WrittenScore) -> list[tuple[float, int]]:
    """Every written note of the violin part as (time in the recording, pitch)."""
    meter = score.meter
    index = np.arange(len(meter.beats))
    return [(float(np.interp(float(e.start / meter.beat_quarters), index, meter.beats)), pitch)
            for e in score.staves[0] for pitch in e.pitches]


def written_beats(score: notation.WrittenScore) -> list[float]:
    """Where each note of written_line stands in the written score, in beats."""
    return [float(e.start / score.meter.beat_quarters) for e in score.staves[0] for _ in e.pitches]


def matched(written: list[tuple[float, int]], played: list[Note]) -> list[int | None]:
    """For each played note, the written note that stands for it (same pitch, near the same
    time, each used once), or None."""
    used: set[int] = set()
    found: list[int | None] = []
    for p in played:
        near = [i for i, (t, pitch) in enumerate(written)
                if i not in used and pitch == p.pitch and abs(t - p.start) <= WRITTEN_WITHIN]
        found.append(min(near, key=lambda i: abs(written[i][0] - p.start)) if near else None)
        if near:
            used.add(found[-1])
    return found


def line_scores(score: notation.WrittenScore, played: list[Note]) -> tuple[float, float]:
    """found and extra: one written note per played note, same pitch, near the same time."""
    written = written_line(score)
    found = [i for i in matched(written, played) if i is not None]
    return len(found) / len(played), 1 - len(found) / max(1, len(written))


def rhythm(score: notation.WrittenScore, played: list[Note], places: np.ndarray) -> float:
    """Of two played notes in a row that are both found, the share written as far apart as the
    score has them, at the speed the beat was followed (the nearest power of two)."""
    written = written_beats(score)
    found = matched(written_line(score), played)
    pairs = [(places[k + 1] - places[k], written[b] - written[a])
             for k, (a, b) in enumerate(itertools.pairwise(found)) if a is not None and b is not None]
    ratios = [w / t for t, w in pairs if t > 0 and w > 0]
    if not ratios:
        return 0.0
    level = 2.0 ** round(float(np.log2(np.median(ratios))))
    return float(np.mean([abs(w - t * level) < 1e-6 for t, w in pairs]))


def bar_f(meter: Meter, truth: np.ndarray) -> float:
    found = np.asarray(meter.beats)[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]
    found = found[(found >= truth[0] - BAR_WITHIN) & (found <= truth[-1] + BAR_WITHIN)]
    used: set[int] = set()
    hits = 0
    for t in truth:
        near = [i for i, f in enumerate(found) if i not in used and abs(f - t) <= BAR_WITHIN]
        if near:
            used.add(min(near, key=lambda i: abs(found[i] - t)))
            hits += 1
    if not hits:
        return 0.0
    precision, recall = hits / len(found), hits / len(truth)
    return 2 * precision * recall / (precision + recall)


def fixed(meter: Meter, notes: list[Note], truth: np.ndarray, fixes: int = FIXES) -> float:
    """Bar-line F after up to `fixes` moves "from bar N on", each the best one (as a reader
    who sees where the bar lines go out of step would choose)."""
    struck = np.array([a.time for a in attacks(notes)])
    best = bar_f(meter, truth)
    for _ in range(fixes):
        lines = np.asarray(meter.beats)[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]
        moves = [b for b in range(1 - meter.beats_per_bar, meter.beats_per_bar) if b]
        tried = [meter.realigned(at, beats, struck) for at in lines for beats in moves]
        score, choice = max(((bar_f(m, truth), m) for m in tried), key=lambda pair: pair[0])
        if score <= best:
            break
        best, meter = score, choice
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bach10", type=Path, required=True, help="the Bach10 folder (01-AchGottundHerr, ...)")
    parser.add_argument("--solo", action="store_true", help="the violin's own track, without the other three")
    parser.add_argument("--room", action="store_true", help="with a room's reverb and a video's audio coding")
    parser.add_argument("--half", choices=("test", "train", "all"), default="test",
                        help="which pieces: the even ones (default), the odd ones used for fitting, or all")
    parser.add_argument("--audio-dir", type=Path, default=Path(".video2sheet/benchmark-bach10"))
    args = parser.parse_args()

    folders = sorted(p for p in args.bach10.iterdir() if p.is_dir() and p.name[:2].isdigit())
    if not folders:
        raise SystemExit(f"No Bach10 pieces in {args.bach10}.")
    rows = []
    for folder in folders:
        number = int(folder.name[:2])
        if args.half != "all" and (number % 2 == 1) != (args.half == "train"):
            continue
        wav = folder / (f"{folder.name}-violin.wav" if args.solo else f"{folder.name}.wav")
        if args.room:
            args.audio_dir.mkdir(parents=True, exist_ok=True)
            clean, wav = wav, args.audio_dir / f"{wav.stem}-room.wav"
            if not wav.exists():
                like_a_video(clean, wav)
        played = violin_notes(folder)
        time_signature, bar_lines = true_bar_lines(folder)
        notes, _ = transcribe(wav, "general", options_for("violin"))
        readings = analyze(notes, time_signature, None).meters[:READINGS]
        meter = readings[0]
        key = estimate_keys(notes)[0][0]
        score = notation.build_score(notes, meter, key, notation.ScoreOptions(arrangement="violin"))
        found, extra = line_scores(score, played)
        steady = rhythm(score, played, score_places(folder))
        offered = [meter] + [readings[o["reading"]].moved(o["move"])
                             for o in other_readings(readings, 0, 0, notes[0].start)]
        placed = max(offered, key=lambda m: bar_f(m, bar_lines))
        tap = bar_f(placed, bar_lines)
        try:
            alone = bar_f(estimate_meters(notes)[0], bar_lines)
        except ValueError:  # no steady beat found at all
            alone = 0.0
        rows.append((heard(notes, played), found, extra, steady, bar_f(meter, bar_lines), tap,
                     fixed(placed, notes, bar_lines), alone))
        print(f"{folder.name:30s} heard {rows[-1][0]:.2f}  found {found:.2f}  extra {extra:.2f}  "
              f"rhythm {steady:.2f}  bars {rows[-1][4]:.2f}  tap {tap:.2f}  fixed {rows[-1][6]:.2f}  "
              f"alone {alone:.2f}")

    means = np.mean(rows, axis=0)
    title = ("violin alone" if args.solo else "violin with three winds") + (", in a room" if args.room else "")
    print(f"\n{title} ({args.half}, {len(rows)} pieces): heard {means[0]:.3f}   found {means[1]:.3f}   "
          f"extra {means[2]:.3f}   rhythm {means[3]:.3f}   bars {means[4]:.3f}   tap {means[5]:.3f}   "
          f"fixed {means[6]:.3f}   alone {means[7]:.3f}")


if __name__ == "__main__":
    main()
