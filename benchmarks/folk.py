"""Measure the beat and bar lines on folk tunes, played as a violin alone would play them.

    python benchmarks/folk.py [--accompanied] [--given-meter] [--half train] [--every 5]

real.py measures piano performances. This one measures simple tunes: thousands of folk
songs and dances that come with music21 (the Essen folksong collection, O'Neill's Music
of Ireland, Ryan's Mammoth Collection), whose time signatures and bar lines are written
down. No recording goes with them, so each is performed here with a player's timing: the
tempo wanders and slows at the end, notes start a little early or late, some are missed,
and some repeated notes run together, as happens when a recording is transcribed.
With --accompanied, simple chords are played under them; with --given-meter, the program is told
the time signature, as on the web page. There is no audio.

The table reports what real.py does (beat, pulse and bars), and
  exact     share of the tunes with the right time signature, tempo and bar lines
  readable  the same, also accepting bars of twice or half the length, or the same bars
            with the beats grouped another way

Half of the tunes (by title) is used to fit the beat evidence (fit_evidence.py); the other
half is reported by default. Tunes that share a melody with pieces.py, or a title with the
Bach10 chorales, are left out of both.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import zlib
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pieces import VIOLIN_PIECES
from real import WINDOW, f_measure, levels
from video2sheet.notes import Note
from video2sheet.pipeline import analyze
from video2sheet.rhythm import estimate_meters

COLLECTIONS = ("essenFolksong", "oneills1850", "ryansMammoth")
CACHE = Path(".video2sheet/folk_tunes.json")
# time signature -> beats per bar, quarter notes per beat, usual beats per minute (slow, fast)
BEATS = {
    "2/4": (2, 1.0, (60, 132)),
    "3/4": (3, 1.0, (76, 152)),
    "4/4": (4, 1.0, (66, 144)),
    "2/2": (2, 2.0, (50, 100)),
    "3/2": (3, 2.0, (60, 110)),
    "4/2": (4, 2.0, (66, 130)),
    "3/8": (3, 0.5, (90, 170)),
    "6/8": (2, 1.5, (44, 112)),
    "9/8": (3, 1.5, (50, 112)),
}
_CHORALES = "ach gott und herr|ach lieben christen|christe der du bist|christe du beistand|die nacht|die sonn|" \
    "herr ?gott|f(ue|ü)r deinen thron|jesus|nun bitten"
_IN_PIECES = "morgen kommt der weihnachtsmann|sch(oe|ö)ner g(oe|ö)tterfunken|green ?sleeves"
_SHARED = 8  # a tune is left out if this many notes in a row go as in pieces.py


@dataclass
class Tune:
    title: str
    collection: str
    time_signature: str
    pickup: float  # quarter notes before the first bar line
    notes: list[tuple[float, float, int]]  # start and length in quarter notes, pitch


def half(tune: Tune) -> str:
    """"train" or "test"; tunes of the same title stay together."""
    title = re.sub(r"[^a-zäöüß]+", "", tune.title.lower())
    return "train" if int(hashlib.md5(title.encode()).hexdigest(), 16) % 2 == 0 else "test"


def _melody(notes: list[tuple[float, float, int]]) -> list[tuple[int, float]]:
    """Each step of a tune as (semitones, how much longer the next note comes), in any key and tempo."""
    gaps = [b[0] - a[0] for a, b in itertools.pairwise(notes)]
    return [
        (b[2] - a[2], round(np.log2(g2 / g1), 1))
        for (a, b), g1, g2 in zip(itertools.pairwise(notes[:-1]), gaps, gaps[1:], strict=False)
    ]


def _known() -> set[tuple]:
    runs = set()
    for piece in VIOLIN_PIECES:
        steps = _melody([(float(n.onset), float(n.length), n.pitch) for n in piece.truth() if n.voice == 0])
        runs |= {tuple(steps[i : i + _SHARED]) for i in range(len(steps) - _SHARED + 1)}
    return {run for run in runs if len(set(run)) > 3}  # a plain scale is nobody's melody


def _read(path: Path) -> list[Tune]:
    """The tunes of one ABC file that keep one time signature and whole bars throughout."""
    from music21 import converter, stream

    text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"\{[^}]*\}", "", text)  # grace notes are not transcribed as notes of their own
    out, known = [], _known()
    for block in re.split(r"(?m)^(?=X: *\d)", text)[1:]:
        if re.search(r"(?m)^M: *none", block):
            continue
        try:
            score = converter.parse(block, format="abc")
            parts = list(score.recurse().getElementsByClass(stream.Part)) or [score]
            measures = list(parts[0].getElementsByClass(stream.Measure))
            signatures = {
                s.ratioString for s in parts[0].recurse().getElementsByClass("TimeSignature")
            }
            title = score.metadata.title or ""
        except Exception:
            continue
        if len(signatures) != 1 or len(measures) < 6 or re.search(f"{_CHORALES}|{_IN_PIECES}", title.lower()):
            continue
        signature = signatures.pop()
        if signature not in BEATS:
            continue
        per_bar, quarters, _ = BEATS[signature]
        bar = per_bar * quarters
        lengths = [float(m.duration.quarterLength) for m in measures]
        pickup = lengths[0] if lengths[0] < bar else 0.0
        # Repeats split a bar in two around the bar line; put the halves together by counting time.
        at, line_errors, starts = 0.0, 0, []
        for length in lengths:
            starts.append(at)
            place = (at - pickup) % bar
            line_errors += min(place, bar - place) > 0.01
            at += length
        if line_errors > 0.1 * len(lengths):
            continue
        # Once a bar is short or long, every later bar line would be out of step.
        keep = next((i for i, s in enumerate(starts[1:], 1) if min((s - pickup) % bar, -(s - pickup) % bar) > 0.01
                     and (i + 1 >= len(starts) or min((starts[i + 1] - pickup) % bar,
                                                      -(starts[i + 1] - pickup) % bar) > 0.01)), len(starts))
        notes: list[tuple[float, float, int]] = []
        for start, measure in list(zip(starts, measures, strict=True))[:keep]:
            for n in measure.recurse().notes:
                pitch = max(p.midi for p in n.pitches)
                onset, length = start + float(n.getOffsetInHierarchy(measure)), float(n.duration.quarterLength)
                if length <= 0:
                    continue
                if notes and n.tie is not None and n.tie.type in ("stop", "continue") and notes[-1][2] == pitch:
                    notes[-1] = (notes[-1][0], onset + length - notes[-1][0], pitch)
                else:
                    notes.append((onset, length, pitch))
        if len(notes) < 16 or any(b[0] <= a[0] for a, b in itertools.pairwise(notes)):
            continue
        steps = _melody(notes)
        if any(tuple(steps[i : i + _SHARED]) in known for i in range(len(steps) - _SHARED + 1)):
            continue
        out.append(Tune(title, path.parent.name, signature, pickup, notes))
    return out


def tunes(which: str = "all", jobs: int = 4, cache: Path = CACHE) -> list[Tune]:
    """Every usable tune ("train", "test" or "all"). Reading them takes minutes the first time."""
    if cache.is_file():
        found = [Tune(**t) for t in json.loads(cache.read_text(encoding="utf-8"))]
    else:
        import music21

        corpus = Path(music21.__file__).parent / "corpus"
        files = [f for name in COLLECTIONS for f in sorted((corpus / name).glob("*.abc"))]
        with Pool(jobs) as pool:
            found = [t for part in pool.imap(_read, files, chunksize=1) for t in part]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([asdict(t) for t in found]), encoding="utf-8")
    return [t for t in found if which in ("all", half(t))]


def _chords(tune: Tune, bar: float) -> list[int]:
    """The root (a pitch class) of a plain triad for each bar: the one its notes fit best among
    those of the key, preferring the main three. Bar 0 is the pickup's."""
    weights = np.zeros(12)
    for _, length, pitch in tune.notes:
        weights[pitch % 12] += length
    scale = [0, 2, 4, 5, 7, 9, 11]
    tonic = max(range(12), key=lambda k: weights[[(k + s) % 12 for s in scale]].sum() + 0.3 * weights[k])
    count = int((tune.notes[-1][0] - tune.pickup) // bar) + 2
    inside = np.zeros((count, 12))
    for onset, length, pitch in tune.notes:
        index = int((onset - tune.pickup) // bar) + 1
        inside[max(0, index), pitch % 12] += length
    triads = {0: (0, 4, 7), 5: (5, 9, 0), 7: (7, 11, 2), 9: (9, 0, 4), 2: (2, 5, 9)}
    liking = {0: 0.3, 5: 0.15, 7: 0.2, 9: 0.0, 2: 0.0}
    out = []
    for content in inside:
        fit = {r: content[[(tonic + t) % 12 for t in triad]].sum() / max(content.sum(), 1e-9) + liking[r]
               for r, triad in triads.items()}
        out.append((tonic + max(fit, key=fit.get)) % 12 + (0 if max(fit, key=fit.get) in (0, 5, 7) else 12))
    return out


def _accompaniment(tune: Tune, rng: np.random.Generator) -> list[tuple[float, float, int]]:
    """Plain chords under the tune, in one of the usual patterns: held, bass then chords, or broken."""
    per_bar, quarters, _ = BEATS[tune.time_signature]
    bar = per_bar * quarters
    pattern = rng.choice(["held", "bass and chords", "broken", "beats"])
    out: list[tuple[float, float, int]] = []
    for index, chord in enumerate(_chords(tune, bar)):
        at = tune.pickup + (index - 1) * bar
        if at < 0 or at >= tune.notes[-1][0] + tune.notes[-1][1]:
            continue
        root, minor = 36 + chord % 12, chord >= 12
        triad = [root + 12, root + (15 if minor else 16), root + 19]
        if pattern == "held":
            out += [(at, bar, p) for p in (root, *triad)]
        elif pattern == "bass and chords":
            out.append((at, quarters, root))
            step = quarters / 3 if tune.time_signature == "6/8" else quarters
            places = [2 * step, 3 * step, 5 * step] if tune.time_signature == "6/8" else np.arange(1, per_bar) * step
            out += [(at + place, step, p) for place in places for p in triad]
        elif pattern == "broken":
            step = quarters / 3 if tune.time_signature in ("6/8", "9/8") else quarters / 2
            order = [root, triad[0], triad[1], triad[2], triad[1], triad[0]]
            out += [(at + k * step, 1.5 * step, order[k % 6 if k < 6 else 1 + k % 3])
                    for k in range(round(bar / step))]
        else:
            out += [(at + k * quarters, quarters, p)
                    for k in range(per_bar) for p in (triad if k else (root, *triad))]
    return out


def perform(tune: Tune, seed: int = 0, accompanied: bool = False) -> tuple[list[Note], np.ndarray, np.ndarray]:
    """The tune as played and heard: its notes in seconds, its beats and its bar lines."""
    rng = np.random.default_rng([seed, zlib.crc32(json.dumps([tune.title, tune.notes[:20]]).encode())])
    per_bar, quarters, (slow, fast) = BEATS[tune.time_signature]
    bar = per_bar * quarters
    end = tune.notes[-1][0] + tune.notes[-1][1]
    seconds = 60 / float(np.exp(rng.uniform(np.log(slow), np.log(fast)))) / quarters  # per quarter note

    # The tempo wanders by a few per cent from beat to beat, and slows into the end.
    grid = np.arange(-bar, end + 2 * bar, quarters / 2)
    drift = np.zeros(len(grid))
    wander = rng.uniform(0.0, 0.03)
    for i in range(1, len(grid)):
        drift[i] = 0.9 * drift[i - 1] + rng.normal(0, wander)
    slowing = rng.uniform(0, 0.4) * np.clip((grid - (end - bar)) / bar, 0, 1) ** 2
    clock = np.concatenate([[0.0], np.cumsum(seconds * quarters / 2 * np.exp(drift + slowing))[:-1]])
    clock += rng.uniform(0.2, 1.5) - np.interp(0.0, grid, clock)

    def when(at):
        return np.interp(at, grid, clock)

    timing = rng.uniform(0.005, 0.03)
    accent, detached = rng.uniform(0, 8), rng.uniform(0.02, 0.2)
    missed, merged = rng.uniform(0, 0.06), rng.choice([0.0, 0.1, 0.3])
    heard: list[Note] = []
    for onset, length, pitch in tune.notes:
        if rng.random() < missed:
            continue
        on_bar = min((onset - tune.pickup) % bar, -(onset - tune.pickup) % bar) < 0.01
        start = float(when(onset) + rng.normal(0, timing))
        stop = float(max(start + 0.06, start + (when(onset + length) - when(onset)) * (1 - rng.uniform(0, detached))))
        if heard and heard[-1].pitch == pitch and start - heard[-1].start < 1.5 and rng.random() < merged:
            heard[-1] = Note(heard[-1].start, stop, pitch, heard[-1].velocity)
            continue
        loudness = int(np.clip(80 + rng.normal(0, 8) + accent * on_bar, 20, 120))
        heard.append(Note(max(0.0, start), stop, pitch, loudness))
    if accompanied:
        for onset, length, pitch in _accompaniment(tune, rng):
            if rng.random() >= missed:
                start = max(0.0, float(when(onset) + rng.normal(0, timing)))
                loudness = int(np.clip(62 + rng.normal(0, 8), 20, 120))
                heard.append(Note(start, max(start + 0.06, float(when(onset + 0.95 * length))), pitch, loudness))
    first = tune.pickup - bar * np.ceil(tune.pickup / bar)
    beats = np.arange(first, end + 0.01, quarters)
    beats = beats[beats >= tune.notes[0][0] - 0.01]
    lines = np.arange(tune.pickup, end + 0.01, bar)
    return sorted(heard, key=lambda n: n.start), when(beats), when(lines)


def measure(job: tuple[Tune, int, bool, bool]) -> dict | None:
    *performance, given = job
    notes, beats, lines = perform(*performance)
    try:
        meter = (analyze(notes, time_signature=job[0].time_signature).meters if given else estimate_meters(notes))[0]
    except ValueError:
        return None
    found = meter.beats[(meter.beats >= beats[0] - WINDOW) & (meter.beats <= beats[-1] + WINDOW)]
    bar_lines = meter.beats[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]
    bar_lines = bar_lines[(bar_lines >= beats[0] - WINDOW) & (bar_lines <= beats[-1] + WINDOW)]
    beat, bars = f_measure(beats, found), f_measure(lines, bar_lines)
    halved = max(f_measure(lines[k::2], bar_lines) for k in (0, 1))
    doubled = max(f_measure(lines, bar_lines[k::2]) for k in (0, 1))
    return {
        "beat": beat,
        "pulse": max(f_measure(beats, b) for b in levels(found).values()),
        "bars": bars,
        "exact": float(bars >= 0.8 and beat >= 0.8),
        "readable": float(max(bars, halved, doubled) >= 0.8),
        "time_signature": job[0].time_signature,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--half", choices=("test", "train", "all"), default="test")
    parser.add_argument("--every", type=int, default=4, help="take every n-th tune (default: 4)")
    parser.add_argument("--accompanied", action="store_true", help="with simple chords under the tune")
    parser.add_argument("--given-meter", action="store_true", help="tell the program each tune's time signature")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    chosen = tunes(args.half, args.jobs)[:: args.every]
    jobs = [(t, 1, args.accompanied, args.given_meter) for t in chosen]
    with Pool(args.jobs) as pool:
        results = [r for r in pool.map(measure, jobs, chunksize=8) if r]
    keys = ("beat", "pulse", "bars", "exact", "readable")
    print(f"{'':6s} {'n':>5s}  " + "  ".join(f"{k:>8s}" for k in keys))
    for name in [*BEATS, "all"]:
        rows = [r for r in results if name in (r["time_signature"], "all")]
        if rows:
            means = "  ".join(f"{np.mean([r[k] for r in rows]):8.3f}" for k in keys)
            print(f"{name:6s} {len(rows):5d}  {means}")


if __name__ == "__main__":
    main()
