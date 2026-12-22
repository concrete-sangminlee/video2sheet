"""Fit the network that judges beats in video2sheet/pulse.py.

    pip install torch
    python benchmarks/fit_evidence.py --maestro /path/maestro-v3.0.0 --annotations /path/asap/annotations/beats

It learns, for every attack of a performance, whether it falls on a beat and whether a beat
there starts a bar, from the training halves of real.py (piano performances, and their top
line alone) and folk.py (folk tunes, alone and with chords) only, so that the other halves
measure the result fairly. Besides each piano performance as it was played, it is shown
changed copies: faster or slower, notes a little early or late, some missing, and repeated
notes run together, as the note models hear them.

It takes about ten minutes on four cores and writes src/video2sheet/models/beat_evidence.npz.
It then prints how well the network tells beats from other attacks, and bar starts from other
beats, on the test halves (area under the curve; 0.5 is guessing).
"""

from __future__ import annotations

import argparse
import csv
import zlib
from collections import Counter
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import folk
import numpy as np
import torch
from torch import nn

from real import PAIRS, half, load, top_line
from video2sheet import pulse
from video2sheet.notes import Note
from video2sheet.rhythm import attacks

LABEL_WINDOW = 0.035  # an attack this close to an annotated beat is on it
TUNE_WINDOW = 0.07  # the same for folk tunes, whose beats are exact and whose notes stray from them
CHANNELS, LAYERS, TAPS = 48, 4, 5
COPIES = 3  # changed copies of each piano performance
LENGTH, BATCH, EPOCHS = 256, 32, 8


@dataclass
class Example:
    piece: str  # recordings of one piece count together
    kind: str
    features: np.ndarray
    on_beat: np.ndarray
    on_bar: np.ndarray


def _example(piece: str, kind: str, notes: list[Note], beats: np.ndarray, bars: np.ndarray, window: float) -> Example:
    events = attacks(notes)
    times = np.array([e.time for e in events])
    features = pulse.attack_features(times, [e.pitches for e in events], notes).astype(np.float32)

    def near(reference: np.ndarray) -> np.ndarray:
        index = np.clip(np.searchsorted(reference, times), 1, len(reference) - 1)
        return np.minimum(np.abs(reference[index - 1] - times), np.abs(reference[index] - times)) <= window

    return Example(piece, kind, features, near(beats), near(bars))


def _changed(notes: list[Note], rng: np.random.Generator, melody: bool) -> list[Note]:
    """The performance with small mistakes of timing and hearing."""
    softer = rng.uniform(0.3, 1.0)
    kept = [n for n in notes if rng.random() > 0.05]
    moved = []
    for n, late in zip(kept, rng.normal(0, 0.012, len(kept)), strict=True):
        start = max(0.0, n.start + late)
        velocity = int(np.clip(64 + (n.velocity - 64) * softer, 1, 127))
        moved.append(Note(start, max(n.end, start + 0.03), n.pitch, velocity))
    moved.sort(key=lambda n: n.start)
    if not melody:
        return moved
    line: list[Note] = []
    for n in moved:
        again = line and n.pitch == line[-1].pitch and n.start - line[-1].start < 1.2
        if again and rng.random() < 0.25:
            line[-1] = Note(line[-1].start, n.end, n.pitch, line[-1].velocity)
        else:
            line.append(n)
    return line


def piano_examples(maestro: Path, annotations: Path, copies: int, row: dict) -> list[Example]:
    out = []
    played, beats, bars = load(maestro, annotations, row)
    piece = "_".join(row["name"].split("_")[:-1])
    for melody in (True, False):
        notes = top_line(played) if melody else played
        kind = "top line" if melody else "piano"
        out.append(_example(piece, kind, notes, beats, bars, LABEL_WINDOW))
        for copy in range(1, copies + 1):
            rng = np.random.default_rng([copy, zlib.crc32(row["name"].encode())])
            speed = 2 ** rng.uniform(-0.35, 0.35)
            changed = [Note(n.start * speed, n.end * speed, n.pitch, n.velocity) for n in _changed(notes, rng, melody)]
            out.append(_example(piece, kind, changed, beats * speed, bars * speed, LABEL_WINDOW))
    return out


def tune_examples(performances: int, tune: folk.Tune) -> list[Example]:
    wanted = [(100 + k, False) for k in range(performances)] + [(100, True)]
    return [
        _example(f"folk {tune.title}", "tune with chords" if chords else "tune",
                 *folk.perform(tune, seed, chords), TUNE_WINDOW)
        for seed, chords in wanted
    ]


class Network(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.into = nn.Conv1d(inputs, CHANNELS, 1)
        self.layers = nn.ModuleList(
            nn.Conv1d(CHANNELS, CHANNELS, TAPS, padding=TAPS // 2 * 2**k, dilation=2**k) for k in range(LAYERS)
        )
        self.out = nn.Conv1d(CHANNELS, 2, 1)
        self.skip = nn.Conv1d(inputs, 2, 1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.into(x)
        for layer in self.layers:
            hidden = hidden + self.dropout(torch.relu(layer(hidden)))
        return self.out(torch.relu(hidden)) + self.skip(x)


def _stretches(examples: list[Example], rng: np.random.Generator) -> list[tuple[np.ndarray, ...]]:
    """The performances cut into stretches of LENGTH attacks, from a random place."""
    out = []
    for e in examples:
        for begin in range(-int(rng.integers(0, LENGTH)), len(e.features), LENGTH):
            a, b = max(0, begin), min(len(e.features), begin + LENGTH)
            if b - a < 16:
                continue
            features = np.zeros((LENGTH, e.features.shape[1]), np.float32)
            labels, there = np.zeros((LENGTH, 2), np.float32), np.zeros(LENGTH, np.float32)
            features[: b - a] = e.features[a:b]
            labels[: b - a, 0], labels[: b - a, 1] = e.on_beat[a:b], e.on_bar[a:b]
            there[: b - a] = 1
            out.append((features, labels, there))
    return out


def fit(examples: list[Example], seed: int = 0) -> dict[str, np.ndarray]:
    """The network's weights, by name, as pulse.py reads them."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    everything = np.concatenate([e.features for e in examples])
    mean, spread = everything.mean(0), everything.std(0) + 1e-3
    examples = [Example(e.piece, e.kind, (e.features - mean) / spread, e.on_beat, e.on_bar) for e in examples]
    # A piece recorded twenty times should not count twenty times.
    recordings = Counter(e.piece for e in examples)
    share = {piece: count**-0.5 for piece, count in recordings.items()}
    usual = np.mean([share[e.piece] for e in examples])

    def epoch() -> list[tuple[np.ndarray, ...]]:
        return _stretches([e for e in examples if rng.random() < share[e.piece] / usual], rng)

    network = Network(len(mean))
    optimizer = torch.optim.AdamW(network.parameters(), 3e-3, weight_decay=1e-2)
    steps = int(len(epoch()) // BATCH * EPOCHS * 1.3) + 50
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-3, total_steps=steps)
    loss_of = nn.BCEWithLogitsLoss(reduction="none")
    for number in range(EPOCHS):
        stretches = epoch()
        order = rng.permutation(len(stretches))
        losses = []
        for i in range(0, len(order) - BATCH + 1, BATCH):
            batch = zip(*(stretches[k] for k in order[i : i + BATCH]), strict=True)
            features, labels, there = (torch.from_numpy(np.stack(part)) for part in batch)
            out = network(features.transpose(1, 2)).transpose(1, 2)
            on_beat = there * labels[..., 0]
            loss = (loss_of(out[..., 0], labels[..., 0]) * there).sum() / there.sum()
            loss = loss + (loss_of(out[..., 1], labels[..., 1]) * on_beat).sum() / on_beat.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        print(f"epoch {number + 1}/{EPOCHS}: loss {np.mean(losses):.3f}", flush=True)

    def array(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().numpy().astype(np.float16)

    return {
        "mean": mean.astype(np.float32),
        "spread": spread.astype(np.float32),
        "in_kernel": array(network.into.weight),
        "in_bias": array(network.into.bias),
        "kernels": np.stack([array(layer.weight) for layer in network.layers]),
        "biases": np.stack([array(layer.bias) for layer in network.layers]),
        "out_kernel": array(network.out.weight),
        "out_bias": array(network.out.bias),
        "skip_kernel": array(network.skip.weight),
        "skip_bias": array(network.skip.bias),
    }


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
    parser.add_argument("--out", type=Path, default=pulse.NETWORK)
    args = parser.parse_args()

    rows = list(csv.DictReader(PAIRS.open(encoding="utf-8")))

    def gather(which: str, copies: int, performances: int, every: int = 1) -> list[Example]:
        with Pool(args.jobs) as pool:
            read = partial(piano_examples, args.maestro, args.annotations, copies)
            parts = pool.map(read, [r for r in rows if half(r["name"]) == which][::every], chunksize=4)
            tunes = folk.tunes(which, args.jobs)[::every]
            parts += pool.map(partial(tune_examples, performances), tunes, chunksize=32)
        return [e for part in parts for e in part]

    train = gather("train", COPIES, 3)
    print(f"{len(train)} performances, {sum(len(e.features) for e in train)} attacks", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **fit(train))
    pulse.NETWORK = args.out

    test = gather("test", 0, 1, every=2)
    for kind in ("piano", "top line", "tune", "tune with chords"):
        some = [e for e in test if e.kind == kind]
        beat, bar = (np.concatenate(part) for part in zip(*(pulse.evidence(e.features) for e in some), strict=True))
        on_beat = np.concatenate([e.on_beat for e in some])
        on_bar = np.concatenate([e.on_bar for e in some])
        among_beats = auc(bar[on_beat], on_bar[on_beat])
        print(f"{kind:17s} beat {auc(beat, on_beat):.3f}   bar start among beats {among_beats:.3f}")


if __name__ == "__main__":
    main()
