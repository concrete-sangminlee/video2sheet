"""Measure the violin part written from a violin playing with a piano.

    V2S_SOUNDFONT=/path/FluidR3_GM.sf2 python benchmarks/violin.py [--solo] [--room] [piece ...]

Each piece's melody is played on a violin, with vibrato, over its accompaniment on a
piano (`--solo`: the violin alone). With `--room` the recording is made to sound like one
from a video: a room's reverb, a little noise, and Opus at 128 kb/s (needs ffmpeg). The
audio is transcribed with the general note model, as the page does for a violin part, and
written as a violin part with the true time signature and tempo, so that only the notes
and the choice of line are measured:

  heard   share of the melody's notes the note model found (right pitch, start within 50 ms)
  found   share of the melody's notes written at the right place in the right bar
  extra   share of the written notes that are not in the melody
  length  of the notes found, the share written with the right length
  meter   what the time signature and tempo would have been read as without help

Where the bar lines still land wrong with the time signature and tempo given, it says whether
one of the other placings the page offers ("Bar lines one beat later") would put them right.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from pieces import VIOLIN_BY_NAME, VIOLIN_PIECES, Piece
from run import LEAD_IN, meter_verdict, written_notes
from soundfont import like_a_video, render_parts
from video2sheet import notation
from video2sheet.harmony import parse_key
from video2sheet.notes import Note
from video2sheet.pipeline import READINGS, analyze, other_readings
from video2sheet.rhythm import METERS, estimate_meters
from video2sheet.transcribe import options_for, transcribe

VIOLIN, PIANO = 40, 0


def heard(detected: list[Note], melody: list[Note], tolerance: float = 0.05) -> float:
    """Recall of the melody among the detected notes."""
    found = 0
    for m in melody:
        found += any(d.pitch == m.pitch and abs(d.start - m.start) <= tolerance for d in detected)
    return found / len(melody)


def line_scores(piece: Piece, score: notation.WrittenScore) -> tuple[float, float, float]:
    """found, extra and length for the melody (voice 0) against the written part."""
    written = written_notes(score)
    melody = [n for n in piece.truth() if n.voice == 0]
    found = right_length = 0
    matched = set()
    for n in melody:
        bar, offset = piece.position(n)
        key = (bar, offset / piece.bar_length, n.pitch)
        if key in written:
            found += 1
            matched.add(key)
            right_length += written[key][0] == n.length / piece.bar_length
    extra = sum(key not in matched for key in written)
    return found / len(melody), extra / max(1, len(written)), right_length / max(1, found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pieces", nargs="*", help="piece names (default: all)")
    parser.add_argument("--solo", action="store_true", help="the violin alone, without the piano")
    parser.add_argument("--room", action="store_true", help="with a room's reverb and a video's audio coding")
    parser.add_argument("--audio-dir", type=Path, default=Path(".video2sheet/benchmark-violin"))
    args = parser.parse_args()
    args.audio_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for piece in [VIOLIN_BY_NAME[name] for name in args.pieces] or VIOLIN_PIECES:
        played = piece.perform_parts(humanize=1.0, seed=1, lead_in=LEAD_IN)
        melody = [n for n, voice in played if voice == 0]
        rest = [n for n, voice in played if voice != 0]
        wav = args.audio_dir / f"{piece.name}{'-solo' if args.solo else ''}.wav"
        if not wav.exists():
            parts = [(melody, VIOLIN, True)] + ([] if args.solo else [(rest, PIANO, False)])
            render_parts(parts, wav)
        if args.room:
            clean, wav = wav, wav.with_name(f"{wav.stem}-room.wav")
            if not wav.exists():
                like_a_video(clean, wav)
        notes, _ = transcribe(wav, "general", options_for("violin"))
        _, beat_quarters, _ = METERS[piece.time_signature]
        bpm = piece.qpm / float(beat_quarters)
        try:
            unaided = meter_verdict(piece, estimate_meters(notes)[0])
        except ValueError:  # no steady beat found at all
            unaided = "none"
        fix = None
        try:
            readings = analyze(notes, piece.time_signature, bpm).meters[:READINGS]
            meter = readings[0]
            verdict = meter_verdict(piece, meter)
        except ValueError:
            verdict = "none"
        if verdict not in ("exact", "none"):
            offered = other_readings(readings, 0, 0, notes[0].start)
            fix = next((o["label"] for o in offered
                        if meter_verdict(piece, readings[o["reading"]].moved(o["move"])) == "exact"), "")
        found = extra = length = None
        if verdict == "exact":
            options = notation.ScoreOptions(arrangement="violin")
            found, extra, length = line_scores(piece, notation.build_score(notes, meter, parse_key(piece.key), options))
        rows.append((heard(notes, melody), found, extra, length, unaided, verdict, fix))
        print(
            f"{piece.name:20s} heard {rows[-1][0]:.2f}  "
            f"found {'  - ' if found is None else f'{found:.2f}'}  "
            f"extra {'  - ' if extra is None else f'{extra:.2f}'}  "
            f"length {'  - ' if length is None else f'{length:.2f}'}  meter {unaided}"
            + ("" if verdict == "exact" else f"  (given meter read as {verdict}"
               + (f"; fixed by \"{fix}\")" if fix else ")"))
        )

    def mean(index: int) -> float:
        values = [r[index] for r in rows if r[index] is not None]
        return float(np.mean(values)) if values else float("nan")

    title = ("violin alone" if args.solo else "violin with piano") + (", in a room" if args.room else "")
    print(
        f"\n{title}: heard {mean(0):.3f}   found {mean(1):.3f}   "
        f"extra {mean(2):.3f}   length {mean(3):.3f}   "
        f"meter exact {sum(r[4] == 'exact' for r in rows)}/{len(rows)}, "
        f"readable {sum(r[4] in ('exact', 'grouping', 'bars x2') for r in rows)}/{len(rows)}\n"
        f"bar lines wrong with the meter given: {sum(r[5] != 'exact' for r in rows)}/{len(rows)}, "
        f"put right by one of the offered placings: {sum(bool(r[6]) for r in rows)}"
    )


if __name__ == "__main__":
    main()
