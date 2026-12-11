"""Fit the beat evidence weights in video2sheet/pulse.py.

    python benchmarks/fit_evidence.py --maestro /path/maestro-v3.0.0 --annotations /path/asap/annotations/beats

Uses the training half of the real-performance benchmark (see real.py) only, so the
test half measures the result fairly. Two logistic regressions are fitted on the
features of every attack: does it fall on an annotated beat, and does a beat there
start a bar. Paste the printed weights into pulse.py. With --melody they are fitted on
the top line of each performance (see real.top_line), for the MELODY_ weights.
"""

from __future__ import annotations

import argparse
import csv
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from real import PAIRS, half, load, top_line
from video2sheet import pulse
from video2sheet.rhythm import attacks

LABEL_WINDOW = 0.035  # an attack this close to an annotated beat is on it


def examples(
    maestro: Path, annotations: Path, melody: bool, row: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    notes, beats, downbeats = load(maestro, annotations, row)
    if melody:
        notes = top_line(notes)
    events = attacks(notes)
    times = np.array([e.time for e in events])
    features = pulse.attack_features(times, [e.pitches for e in events], notes)

    def near(reference: np.ndarray) -> np.ndarray:
        index = np.clip(np.searchsorted(reference, times), 1, len(reference) - 1)
        return np.minimum(np.abs(reference[index - 1] - times), np.abs(reference[index] - times)) <= LABEL_WINDOW

    return features, near(beats), near(downbeats)


def logistic(features: np.ndarray, labels: np.ndarray, ridge: float = 1e-3, rounds: int = 30) -> np.ndarray:
    """Intercept and weights, by Newton's method."""
    x = np.hstack([np.ones((len(features), 1)), features])
    w = np.zeros(x.shape[1])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-(x @ w)))
        gradient = x.T @ (p - labels) + ridge * w
        hessian = (x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w))
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    positives = labels.sum()
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * (len(labels) - positives)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maestro", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--melody", action="store_true", help="fit on the top line, for a single line of music")
    args = parser.parse_args()

    rows = list(csv.DictReader(PAIRS.open(encoding="utf-8")))
    with Pool(args.jobs) as pool:
        read = partial(examples, args.maestro, args.annotations, args.melody)
        train = pool.map(read, [r for r in rows if half(r["name"]) == "train"])
        test = pool.map(read, [r for r in rows if half(r["name"]) == "test"])

    def stack(data):
        return tuple(np.concatenate(part) for part in zip(*data, strict=True))

    x, on_beat, on_bar = stack(train)
    tx, test_beat, test_bar = stack(test)
    beat = logistic(x, on_beat)
    bar = logistic(x[on_beat], on_bar[on_beat])
    print(f"{len(train)} training pieces, {len(x)} attacks; {len(test)} test pieces")
    print(f"beat: test AUC {auc(beat[0] + tx @ beat[1:], test_beat):.3f}")
    print(f"bar start, among beats: test AUC {auc(bar[0] + tx[test_beat] @ bar[1:], test_bar[test_beat]):.3f}")
    prefix = "MELODY_" if args.melody else ""
    print(f"{prefix}BEAT_WEIGHTS = (" + ", ".join(f"{w:.4f}" for w in beat) + ")")
    print(f"{prefix}DOWNBEAT_WEIGHTS = (" + ", ".join(f"{w:.4f}" for w in bar) + ")")


if __name__ == "__main__":
    main()
