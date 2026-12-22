"""Measure how the violin that plays scores back (voice.py) compares with a real violinist.

    python benchmarks/violin_sound.py --bach10 /path/Bach10 [--half test|train|all]
    python benchmarks/violin_sound.py --tunes [--half test|train|all]

Each piece's violin line, as the Bach10 violinist played it (bach10.violin_notes), is
played by voice.py; both are measured where the pitch holds steady, the violinist's from
the dataset's own pitch track:

  gap     how far the first 12 harmonics' levels (each against all of them, dB; the median
          over steady moments) are from the violinist's, on average, from D4 to E5
  low     the fundamental against the second harmonic (dB) from D4 to G#4, ours / the violinist's
  high    the same from A4 to E5
  right   share of the violin's notes the note model finds in voice.py's sound (right pitch,
          start within 100 ms)
  octave  notes it finds an octave above one being played, for every hundred played

With `--tunes` it instead plays 40 folk tunes (folk.py), which unlike the chorales are full of
short notes and small rests, and needs no recordings:

  right   share of the notes played that the note model finds (right pitch, within 150 ms)
  extra   share of the notes it finds that were not played
  octave  as above

Needs the violin sound (`video2sheet get-violin`). Data as in bach10.py; pieces 1, 3, 5, 7
and 9 are the half to fit on (--half train); the even ones are held out and reported by
default.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from bach10 import HEARD_WITHIN, violin_notes

from video2sheet import voice
from video2sheet.transcribe import options_for, transcribe_general

RATE, HOP, COUNT = 16000, 160, 12
BANDS = {"low": (62, 69), "high": (69, 76)}


def harmonic_levels(samples: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """For each 10 ms frame with a pitch (Hz, 0 for none): the first harmonics' levels (dB)
    against their total; NaN where there is no pitch or a harmonic is above 7.6 kHz."""
    from scipy.signal import stft

    frequencies, _, spectrum = stft(samples, RATE, window="hann", nperseg=2048, noverlap=2048 - HOP)
    spectrum = np.abs(spectrum)
    frames = min(spectrum.shape[1], len(hz))
    out = np.full((frames, COUNT), np.nan)
    for frame in range(frames):
        if not hz[frame] > 0:
            continue
        levels = np.full(COUNT, np.nan)
        for number in range(1, COUNT + 1):
            centre = number * hz[frame]
            if centre > 7600:
                break
            low, high = np.searchsorted(frequencies, [centre * 0.975 - 8, centre * 1.025 + 8])
            levels[number - 1] = spectrum[low:high + 1, frame].max()
        power = np.nansum(levels ** 2)
        if power > 0:
            out[frame] = 20 * np.log10(np.maximum(levels, 1e-9)) - 10 * np.log10(power)
    return out


def steady(midi: np.ndarray) -> np.ndarray:
    """Frames whose pitch stays within a third of a semitone 40 ms either side."""
    held = midi > 0
    for shift in (-4, 4):
        held &= np.abs(np.roll(midi, shift) - midi) < 0.35
    return held


def as_hz(midi: np.ndarray) -> np.ndarray:
    return np.where(midi > 0, 440 * 2 ** ((midi - 69) / 12), 0.0)


def violinist(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """The violinist's harmonic levels and pitch (MIDI, 0 where not steady), frame by frame."""
    import scipy.io
    import soundfile
    from scipy.signal import resample_poly

    samples, rate = soundfile.read(folder / f"{folder.name}-violin.wav")
    samples = resample_poly(samples, RATE, rate)
    track = scipy.io.loadmat(folder / f"{folder.name}-GTF0s.mat")["GTF0s"][0]  # MIDI, 10 ms frames from 23 ms
    times = np.arange(len(samples) // HOP + 1) * HOP / RATE
    midi = np.interp(times, 0.023 + 0.01 * np.arange(len(track)), track, left=0, right=0)
    midi = np.where(steady(midi), midi, 0.0)
    return harmonic_levels(samples, as_hz(midi)), midi


def ours(notes: list[tuple[float, float, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """voice.py's sound of the notes, its harmonic levels and pitch (0 where not steady)."""
    samples = voice.render(notes)
    hz, loudness, gain = voice.controls(notes)
    times = np.arange(len(samples) // HOP + 1) * HOP / RATE
    at = np.arange(len(hz)) / voice.FRAME_RATE
    midi = 69 + 12 * np.log2(np.maximum(np.interp(times, at, hz), 1.0) / 440)
    bowed = (np.interp(times, at, loudness) > -40) & (np.interp(times, at, gain) > -6)
    midi = np.where(steady(np.where(bowed, midi, 0.0)), midi, 0.0)
    return samples, harmonic_levels(samples, as_hz(midi)), midi


def profile(levels: np.ndarray, midi: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    chosen = (midi[: len(levels)] >= band[0]) & (midi[: len(levels)] < band[1])
    return np.nanmedian(levels[chosen], axis=0)


def heard(samples: np.ndarray, notes: list[tuple[float, float, int]],
          within: float = HEARD_WITHIN) -> tuple[int, int, int]:
    """Notes the note model finds in the sound, notes it finds an octave above one played, and
    all it finds."""
    import soundfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "violin.wav"
        soundfile.write(path, samples, voice.SAMPLE_RATE)
        found = transcribe_general(path, options_for("violin"))
    used: set[int] = set()
    for start, _, pitch in notes:
        near = [(abs(note.start - start), index) for index, note in enumerate(found)
                if note.pitch == pitch and index not in used and abs(note.start - start) < within]
        if near:
            used.add(min(near)[1])
    octave = sum(1 for index, note in enumerate(found) if index not in used
                 and any(note.pitch == pitch + 12 and start - 0.05 <= note.start <= end for start, end, pitch in notes))
    return len(used), octave, len(found)


def play_tune(job) -> tuple[int, int, int, int]:
    """One folk tune's first 25 seconds: notes played, right, found, and an octave above."""
    from folk import perform

    seed, tune = job
    played = perform(tune, seed=seed)[0]
    first = played[0].start
    notes = [(n.start - first + 0.6, n.end - first + 0.6, n.pitch) for n in played if n.start < first + 25]
    right, octave, found = heard(voice.render(notes, seed=seed), notes, within=0.15)
    return len(notes), right, found, octave


def measure_tunes(half: str, count: int = 40) -> None:
    from multiprocessing import Pool

    from folk import tunes

    chosen = tunes(half)
    step = max(1, len(chosen) // count)
    with Pool(4) as pool:
        rows = pool.map(play_tune, list(enumerate(chosen[::step][:count])), chunksize=1)
    played, right, found, octave = np.sum(rows, axis=0)
    print(f"voice.py playing folk tunes ({half}, {len(rows)} tunes, {played} notes): right {right / played:.3f}   "
          f"extra {1 - right / found:.3f}   octave {100 * octave / played:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bach10", type=Path, help="the Bach10 folder (01-AchGottundHerr, ...)")
    parser.add_argument("--tunes", action="store_true", help="play folk tunes instead, which have rests")
    parser.add_argument("--half", choices=("test", "train", "all"), default="test",
                        help="which pieces: the even ones (default), the odd ones used for fitting, or all")
    args = parser.parse_args()
    if not voice.available():
        raise SystemExit("The violin sound is not downloaded: run `video2sheet get-violin` first.")
    if args.tunes:
        return measure_tunes(args.half)
    if not args.bach10:
        parser.error("give --bach10 (the Bach10 folder) or --tunes")
    folders = sorted(p for p in args.bach10.iterdir() if p.is_dir() and p.name[:2].isdigit())
    if not folders:
        raise SystemExit(f"No Bach10 pieces in {args.bach10}.")
    theirs, mine, played, right, octave = [], [], 0, 0, 0
    for folder in folders:
        number = int(folder.name[:2])
        if args.half != "all" and (number % 2 == 1) != (args.half == "train"):
            continue
        notes = [(note.start, note.end, note.pitch) for note in violin_notes(folder)]
        theirs.append(violinist(folder))
        samples, levels, midi = ours(notes)
        mine.append((levels, midi))
        found, above, _ = heard(samples, notes)
        played, right, octave = played + len(notes), right + found, octave + above
        print(f"{folder.name:30s} right {found / len(notes):.2f}  octave {100 * above / len(notes):.1f}")

    def joined(pairs):
        return np.concatenate([a for a, _ in pairs]), np.concatenate([b[: len(a)] for a, b in pairs])

    (their_levels, their_midi), (my_levels, my_midi) = joined(theirs), joined(mine)
    gaps, balance = [], {}
    for name, band in BANDS.items():
        real, made = profile(their_levels, their_midi, band), profile(my_levels, my_midi, band)
        gaps.append(np.nanmean(np.abs(real - made)))
        balance[name] = f"{made[0] - made[1]:+.1f} / {real[0] - real[1]:+.1f}"
    print(f"\nvoice.py against the Bach10 violinist ({args.half}, {len(theirs)} pieces): gap {np.mean(gaps):.2f} dB   "
          f"low {balance['low']}   high {balance['high']}   right {right / played:.3f}   "
          f"octave {100 * octave / played:.1f}")


if __name__ == "__main__":
    main()
