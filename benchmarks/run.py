"""Measure video2sheet on pieces whose notes, key and meter are known exactly.

    V2S_SOUNDFONT=/path/FluidR3_GM.sf2 python benchmarks/run.py [--model piano|general] [piece ...]

Each piece is performed with human-like timing, rendered to audio with a
soundfont, transcribed, and written out. The table reports:

  notes   F1 of detected notes (right pitch, start within 50 ms)
  tempo   detected beats per minute (and the true value)
  meter   "exact", or what differs: "bars x2" (4/4 heard as 2/4 or the reverse),
          "grouping" (same bars, beats grouped differently), "phase" (bar lines
          shifted), "wrong"
  key     detected key, marked ok or not
  placed  share of the true notes that land on exactly the right spot of the
          right bar in the written score (only when the bars line up)
  length  of those, the share that are also written with the right length
  hands   of those, the share on the right staff (top voice above, the rest below)
"""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from pieces import BY_NAME, PIECES, Piece  # noqa: E402
from soundfont import render  # noqa: E402

from video2sheet import notation  # noqa: E402
from video2sheet.harmony import estimate_keys  # noqa: E402
from video2sheet.notes import Note  # noqa: E402
from video2sheet.pipeline import analyze  # noqa: E402
from video2sheet.rhythm import METERS, Meter, estimate_meters  # noqa: E402
from video2sheet.transcribe import transcribe  # noqa: E402

LEAD_IN = 0.6


def note_f1(detected: list[Note], truth: list[Note], tolerance: float = 0.05) -> float:
    used: set[int] = set()
    hits = 0
    for d in detected:
        for i, t in enumerate(truth):
            if i not in used and t.pitch == d.pitch and abs(t.start - d.start) <= tolerance:
                used.add(i)
                hits += 1
                break
    if not detected or not truth or not hits:
        return 0.0
    precision, recall = hits / len(detected), hits / len(truth)
    return 2 * precision * recall / (precision + recall)


def meter_verdict(piece: Piece, meter: Meter) -> str:
    per_bar, beat_quarters, compound = METERS[piece.time_signature]
    seconds_per_quarter = 60 / piece.qpm
    true_bar = float(piece.bar_length) * seconds_per_quarter
    true_beat = float(beat_quarters) * seconds_per_quarter
    first_downbeat = LEAD_IN + float(piece.pickup) * seconds_per_quarter
    beat = 60 / meter.bpm
    bar = beat * meter.beats_per_bar
    downbeats = meter.beats[meter.downbeat % meter.beats_per_bar :: meter.beats_per_bar]
    in_phase = float(np.min(np.abs(downbeats - first_downbeat))) < 0.09

    def close(a: float, b: float) -> bool:
        return abs(np.log2(a / b)) < 0.06

    if close(bar, true_bar):
        if not in_phase:
            return "phase"
        return "exact" if meter.beats_per_bar == per_bar and close(beat, true_beat) else "grouping"
    if (close(bar, true_bar / 2) or close(bar, true_bar * 2)) and in_phase:
        return "bars x2"
    return "wrong"


def written_notes(score: notation.WrittenScore) -> dict[tuple[int, Fraction, int], tuple[Fraction, int]]:
    """Every written note as (bar number, place in the bar, pitch) -> (length in bars, staff). Ties are joined."""
    bar_length = score.meter.beats_per_bar * score.meter.beat_quarters
    first_number = 0 if score.pickup else 1
    written: dict[tuple[int, Fraction, int], tuple[Fraction, int]] = {}
    for staff_index, voices in enumerate(score.voices):
        for voice in voices:
            sounding: dict[int, tuple[int, Fraction, int]] = {}  # pitch -> the note a tie is still extending
            for index, segments in enumerate(voice):
                for segment in segments or []:
                    length = Fraction(segment.end - segment.start) / bar_length
                    extended = {}
                    for pitch in segment.pitches:
                        key = sounding.get(pitch) if segment.tie_from_previous else None
                        if key is None:
                            key = (first_number + index, Fraction(segment.start) / bar_length, pitch)
                            written[key] = (Fraction(0), staff_index)
                        written[key] = (written[key][0] + length, staff_index)
                        if segment.tie_to_next:
                            extended[pitch] = key
                    sounding = extended
    return written


def placement(piece: Piece, score: notation.WrittenScore) -> tuple[float, float, float]:
    """Share of true notes written at the right place in the right bar; of those, the share
    with the right length; and the share in the right hand (the top voice right, the rest left)."""
    written = written_notes(score)
    placed = right_length = right_hand = 0
    truth = piece.truth()
    for n in truth:
        bar, offset = piece.position(n)
        found = written.get((bar, offset / piece.bar_length, n.pitch))
        if found is not None:
            placed += 1
            right_length += found[0] == n.length / piece.bar_length
            right_hand += found[1] == (0 if n.voice == 0 else 1)
    return placed / len(truth), right_length / max(1, placed), right_hand / max(1, placed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pieces", nargs="*", help="piece names (default: all)")
    parser.add_argument("--model", default="auto", choices=("auto", "piano", "general"))
    parser.add_argument("--audio-dir", type=Path, default=Path(".video2sheet/benchmark"))
    parser.add_argument("--given-meter", action="store_true",
                        help="tell it the true time signature and tempo, to measure the notation on its own")
    args = parser.parse_args()
    args.audio_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for piece in [BY_NAME[name] for name in args.pieces] or PIECES:
        truth = piece.perform(humanize=1.0, seed=1, lead_in=LEAD_IN)
        wav = args.audio_dir / f"{piece.name}.wav"
        if not wav.exists():
            render(truth, wav)
        notes, model = transcribe(wav, args.model)
        f1 = note_f1(notes, truth)
        _, beat_quarters, _ = METERS[piece.time_signature]
        if args.given_meter:
            meter = analyze(notes, piece.time_signature, piece.qpm / float(beat_quarters)).meters[0]
        else:
            meter = estimate_meters(notes)[0]
        key = estimate_keys(notes)[0][0]
        verdict = meter_verdict(piece, meter)
        score = notation.build_score(notes, meter, key)
        placed, length, hands = placement(piece, score) if verdict in ("exact", "grouping") else (None, None, None)
        rows.append((piece, f1, meter, verdict, key, placed, piece.qpm / float(beat_quarters), model, length, hands))
        print(
            f"{piece.name:15s} notes {f1:.2f}  tempo {meter.bpm:5.1f} ({rows[-1][6]:.0f})  "
            f"meter {meter.time_signature:5s} ({piece.time_signature}) {verdict:9s} "
            f"key {key.name:9s} {'ok ' if key.name == piece.key else 'NO '} "
            f"placed {'  - ' if placed is None else f'{placed:.2f}'}  "
            f"length {'  - ' if length is None else f'{length:.2f}'}  "
            f"hands {'  - ' if hands is None else f'{hands:.2f}'}"
        )
    placed_values = [r[5] for r in rows if r[5] is not None]
    length_values = [r[8] for r in rows if r[8] is not None]
    hand_values = [r[9] for r in rows if r[9] is not None]
    print(
        f"\nmodel: {rows[0][7]}   notes F1 {np.mean([r[1] for r in rows]):.3f}   "
        f"meter exact {sum(r[3] == 'exact' for r in rows)}/{len(rows)}, "
        f"readable {sum(r[3] in ('exact', 'grouping', 'bars x2') for r in rows)}/{len(rows)}   "
        f"key {sum(r[4].name == r[0].key for r in rows)}/{len(rows)}   "
        f"placed {np.mean(placed_values) if placed_values else float('nan'):.3f}, "
        f"length {np.mean(length_values) if length_values else float('nan'):.3f}, "
        f"hands {np.mean(hand_values) if hand_values else float('nan'):.3f} (over {len(placed_values)} pieces)"
    )


if __name__ == "__main__":
    main()
