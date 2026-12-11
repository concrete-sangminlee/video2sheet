"""Measure the beat and bar lines on real human performances.

    python benchmarks/real.py --maestro /path/maestro-v3.0.0 --annotations /path/asap/annotations/beats

The synthetic benchmark (run.py) plays every piece at one steady tempo. Pianists do
not: they slow down, push ahead and pause. This one uses 468 recorded performances
from the MAESTRO dataset whose beats and bar lines were annotated by hand in the ASAP
dataset. Only the rhythm is measured, from the performance's own notes (no audio).

Data (not part of this repository):

  MAESTRO v3 MIDI   https://magenta.tensorflow.org/datasets/maestro  (CC BY-NC-SA 4.0)
  beat annotations  https://zenodo.org/records/13922116, beat_this_annotations.zip,
                    folder asap/annotations/beats  (from the ASAP dataset)

real_pairs.csv says which MAESTRO file each annotation belongs to and where in that
file the piece starts.

The table reports, per composer and overall:

  beat    F-measure of the beats found, against the annotated beats (within 70 ms)
  pulse   the same, but also accepting a steady pulse at twice, half, three times or a
          third of the annotated beat (a score written in 2/4 instead of 4/4 still reads)
  bars    F-measure of the bar lines found (within 70 ms)

and the share of performances where each is at least 0.8.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from video2sheet.notes import Note, read_midi
from video2sheet.rhythm import GROUP_WINDOW, estimate_meters

WINDOW = 0.07
PAIRS = Path(__file__).with_name("real_pairs.csv")


def half(name: str) -> str:
    """"train" or "test". Performances of the same piece stay together, so a piece used to
    fit the beat evidence (fit_evidence.py) is never used to measure it."""
    piece = "_".join(name.split("_")[:-1])  # the name without the performer
    return "train" if int(hashlib.md5(piece.encode()).hexdigest(), 16) % 2 == 0 else "test"


def f_measure(reference: np.ndarray, estimated: np.ndarray, window: float = WINDOW) -> float:
    """Each reference time may be claimed by one estimate within the window."""
    if not len(reference) or not len(estimated):
        return 0.0
    hits = j = 0
    for r in reference:
        while j < len(estimated) and estimated[j] < r - window:
            j += 1
        if j < len(estimated) and abs(estimated[j] - r) <= window:
            hits += 1
            j += 1
    if not hits:
        return 0.0
    precision, recall = hits / len(estimated), hits / len(reference)
    return 2 * precision * recall / (precision + recall)


def levels(beats: np.ndarray) -> dict[str, np.ndarray]:
    """The same pulse at other metrical levels."""
    gaps = np.diff(beats)
    out = {"x1": beats}
    out["x2"] = np.sort(np.concatenate([beats, beats[:-1] + gaps / 2]))
    out["x3"] = np.sort(np.concatenate([beats, beats[:-1] + gaps / 3, beats[:-1] + 2 * gaps / 3]))
    for k in range(2):
        out[f"/2+{k}"] = beats[k::2]
    for k in range(3):
        out[f"/3+{k}"] = beats[k::3]
    return out


def load(maestro: Path, annotations: Path, row: dict) -> tuple[list[Note], np.ndarray, np.ndarray]:
    """The notes of one piece on the annotation's clock, its beats and its bar lines."""
    data = np.loadtxt(annotations / f"{row['name']}.beats", ndmin=2)
    beats, downbeats = data[:, 0], data[data[:, 1] == 1, 0]
    offset = float(row["offset"])
    lead, tail = 1.0, 2 * float(np.median(np.diff(beats)))
    notes = [
        Note(n.start - offset, n.end - offset, n.pitch, n.velocity)
        for n in read_midi(maestro / row["midi_filename"])
        if beats[0] - lead <= n.start - offset <= beats[-1] + tail
    ]
    return notes, beats, downbeats


def top_line(notes: list[Note]) -> list[Note]:
    """The notes a melody instrument would play: the top note of each attack, leaving out
    those that start under a higher note still sounding, each cut short where the next begins."""
    line: list[Note] = []
    for n in sorted(notes, key=lambda n: (n.start, -n.pitch)):
        under = line and n.pitch < line[-1].pitch and n.start < line[-1].end
        if under or (line and n.start - line[-1].start <= GROUP_WINDOW):
            continue
        line.append(n)
    return [Note(a.start, min(a.end, b.start), a.pitch, a.velocity) for a, b in itertools.pairwise(line)] + line[-1:]


def measure(job: tuple[Path, Path, dict, dict]) -> dict:
    maestro, annotations, row, options = job
    options = dict(options)
    notes, beats, downbeats = load(maestro, annotations, row)
    if options.pop("melody", False):
        notes = top_line(notes)
    started = time.time()
    try:
        meter = estimate_meters(notes, **options)[0]
    except ValueError as error:
        return {"name": row["name"], "error": str(error)}
    seconds = time.time() - started
    inside = (meter.beats >= beats[0] - WINDOW) & (meter.beats <= beats[-1] + WINDOW)
    found = meter.beats[inside]
    by_level = {name: f_measure(beats, b) for name, b in levels(found).items()}
    level = max(by_level, key=by_level.get)
    bar_lines = meter.beats[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]
    bar_lines = bar_lines[(bar_lines >= beats[0] - WINDOW) & (bar_lines <= beats[-1] + WINDOW)]
    return {
        "name": row["name"],
        "beat": by_level["x1"],
        "pulse": by_level[level],
        "level": level,
        "bars": f_measure(downbeats, bar_lines),
        "time_signature": meter.time_signature,
        "bpm": meter.bpm,
        "true_bpm": 60 / float(np.median(np.diff(beats))),
        "minutes": (beats[-1] - beats[0]) / 60,
        "seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maestro", type=Path, required=True, help="the unpacked maestro-v3.0.0 folder")
    parser.add_argument("--annotations", type=Path, required=True, help="the folder of .beats files")
    parser.add_argument("--half", choices=("test", "train", "all"), default="test",
                        help="which pieces: the test half (default), the half used for fitting, or all")
    parser.add_argument("--only", default="", help="only pieces whose name contains this")
    parser.add_argument("--every", type=int, default=1, help="take every n-th piece, for a quick run")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--csv", type=Path, help="write one row per piece here")
    parser.add_argument("--melody", action="store_true", help="keep only the top line, as a violin or flute would play")
    args = parser.parse_args()

    rows = [
        r
        for r in csv.DictReader(PAIRS.open(encoding="utf-8"))
        if args.only in r["name"] and args.half in ("all", half(r["name"]))
    ][:: args.every]
    jobs = [(args.maestro, args.annotations, row, {"melody": args.melody}) for row in rows]
    results = []
    with Pool(args.jobs) as pool:
        for result in pool.imap_unordered(measure, jobs):
            results.append(result)
            if "error" in result:
                print(f"{result['name']:60s} {result['error']}", file=sys.stderr)
    results.sort(key=lambda r: r["name"])
    good = [r for r in results if "error" not in r]
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(good[0]))
            writer.writeheader()
            writer.writerows(good)

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in good:
        groups[r["name"].split("_")[0]].append(r)
    groups["all"] = good

    def line(name: str, items: list[dict]) -> str:
        cells = [f"{name:13s} {len(items):4d}"]
        for key in ("beat", "pulse", "bars"):
            values = np.array([r[key] for r in items])
            cells.append(f"{values.mean():.3f} ({(values >= 0.8).mean():4.0%})")
        return "   ".join(cells)

    print(f"{'':13s} {'n':>4s}   {'beat':13s}   {'pulse':13s}   {'bars':13s}")
    for name in sorted(groups, key=lambda n: (n == "all", n)):
        print(line(name, groups[name]))
    print(
        f"\n{len(results) - len(good)} failed; "
        f"{sum(r['seconds'] for r in good) / max(1e-9, sum(r['minutes'] for r in good)):.1f} s of analysis "
        "per minute of music"
    )


if __name__ == "__main__":
    main()
