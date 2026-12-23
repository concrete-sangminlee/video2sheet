"""Audio to note events with Spotify's Basic Pitch model, run through ONNX Runtime.

The model file and the note-decoding algorithm come from Basic Pitch
(https://github.com/spotify/basic-pitch, Copyright 2022 Spotify AB, Apache-2.0;
see models/basic_pitch/LICENSE and NOTICE). The decoding here is a
reimplementation of basic_pitch.note_creation.output_to_notes_polyphonic so the
package runs without TensorFlow, which Basic Pitch pins to versions that have no
wheels for current Python releases.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.signal

from .notes import Note

MODEL_PATH = Path(__file__).parent / "models" / "basic_pitch" / "nmp.onnx"

SAMPLE_RATE = 22050
FFT_HOP = 256
FRAMES_PER_SECOND = SAMPLE_RATE // FFT_HOP  # 86
WINDOW_FRAMES = FRAMES_PER_SECOND * 2  # 172 output frames per 2 s window
WINDOW_SAMPLES = SAMPLE_RATE * 2 - FFT_HOP  # 43844
OVERLAP_FRAMES = 30
OVERLAP_SAMPLES = OVERLAP_FRAMES * FFT_HOP
HOP_SAMPLES = WINDOW_SAMPLES - OVERLAP_SAMPLES
MIDI_OFFSET = 21  # the model's lowest bin is A0
N_PITCHES = 88
ENERGY_TOLERANCE = 11  # frames a note may dip below the threshold before it ends
ATTACK_LOOKBACK = 12  # frames (about 140 ms) before a note without an attack where a faint one may be
_SOUNDING_FRAMES = 3  # frames before an attack in which its pitch must sound for it to be "already sounding"
REBOW_SIDE = 12  # frames (140 ms) on each side of a dip in which the sound must come back
REBOW_SPACING = 20  # frames (230 ms) between attacks on one pitch for a dip to be a new one
REBOW_HARMONICS = 4  # harmonics whose sound is summed for a pitch's loudness
# How strongly each sign of a fainter bow change counts (see _bow_score): the dip of the
# weakest harmonic and of the harmonics on average (dB), the rise of their sound after it (dB),
# and the onset model's attack probability.
REBOW_WEIGHTS = (2.0, 1.0, 1.0, 5.0)
# A recording's own held notes set how clear a fainter change must be: in a room their sound
# wavers more. It must score this far above most (REBOW_LEVEL percent) of the held top line's
# frames, and at least TranscribeOptions.rebow_score.
REBOW_LEVEL = 90
REBOW_ABOVE = 16.0
# Quick notes: this many attacks in a row, each this long (seconds) after the one before, as
# sixteenths are from a quarter note of 107 to one of 214 a minute.
RUN_NOTES = 4
RUN_GAP = (0.07, 0.14)
# After the last bow stroke only the room and the strings ring on, and as they fade the note model
# hears other pitches in them. A note at the end is one of these where the sound is this far (dB)
# below the loudest of the last RING_BEFORE seconds (not of the whole recording: a piece may
# close softly), does not rise by RING_RISE at its start as an attack makes it
# do, and an earlier note sounds on through its start.
RING_RISE = 5.0
RING_OVERLAP = 0.1  # seconds
RING_BEFORE = 2.0  # seconds
# The note model knows only the pitches of A = 440. A recording this far (semitones) from them is
# played faster or slower until its notes lie on them. Nearer, it hears the notes as they are.
RETUNE_FROM = 0.2


@dataclass(frozen=True)
class TranscribeOptions:
    onset_threshold: float = 0.6  # higher = fewer, more certain notes
    frame_threshold: float = 0.3  # higher = shorter notes, fewer faint ones
    min_confidence: float = 0.43  # drop notes whose mean probability is below this
    infer_onsets: bool = False  # also start notes where energy jumps (finds more, invents more)
    reattack_threshold: float | None = 0.72  # an attack on a pitch already sounding must reach this to split it
    held: float = 0.3  # a pitch is "already sounding" if its note probability stayed this high just before
    reattack_among: float | None = None  # reattack_threshold where other notes sound too (None: the same)
    attack_floor: float | None = None  # a note found without an attack starts at a fainter one just before
    rebow_db: float | None = None  # the top note is played anew where all its harmonics dip this far (dB)
    rebow_score: float | None = None  # a fainter bow change, kept on the note (Note.changes), scores this
    ring_db: float | None = None  # leave out notes at the end this far (dB) below what came before (ringing)
    min_note_ms: float = 110.0
    min_run_ms: float | None = None  # the shortest note in a run of quick ones (None: min_note_ms, as elsewhere)
    min_pitch: int = 21
    max_pitch: int = 108


def options_for(part: str) -> TranscribeOptions:
    """The note detection for what the score is written for. A piano's notes fade as they ring,
    and an attack the note model half hears on a fading note is seldom a new one. A bowed note
    keeps its strength while it sounds, so on a violin a pitch that has faded or dipped (the
    line went elsewhere and came back) is attacked anew; but under an accompaniment, whose
    attacks stir the onset model on the held violin note, only a clear attack splits it. A bow's
    attack is soft, and in a room its sound builds up late, so a violin note heard only from its
    sound starts at the faint attack just before it. A note bowed again on the same pitch often
    has no attack the onset model hears; its sound dips for a moment as the bow turns. A
    fainter dip may be a bow change or only the room: it is kept on the note, and the score
    plays the note anew there only if it falls on a beat."""
    if part == "violin":
        return TranscribeOptions(
            held=0.45, reattack_among=0.8, attack_floor=0.2, rebow_db=7.0, rebow_score=22.0,
            ring_db=18.0, min_run_ms=70.0,
        )
    return TranscribeOptions()


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(MODEL_PATH), options, providers=["CPUExecutionProvider"])


def load_audio(path: Path, start: float | None = None, end: float | None = None) -> np.ndarray:
    import librosa
    import soundfile

    duration = None if end is None else end - (start or 0.0)
    # Opened here and not by librosa: before 1.0 it reads what is left of a damaged file and does not say so.
    with soundfile.SoundFile(str(path)) as file:
        audio, _ = librosa.load(file, sr=SAMPLE_RATE, mono=True, offset=start or 0.0, duration=duration)
    return audio.astype(np.float32)


def tuning(audio: np.ndarray) -> float:
    """How far (in semitones, -0.5 to 0.5) the recording sounds from A = 440."""
    import librosa

    if not np.any(audio):
        return 0.0
    return float(librosa.estimate_tuning(y=audio, sr=SAMPLE_RATE, n_fft=8192, resolution=0.02))


def run_model(audio: np.ndarray, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return (frames, onsets): per-frame note and onset probabilities, shape (n_frames, 88)."""
    original_length = len(audio)
    padded = np.concatenate([np.zeros(OVERLAP_SAMPLES // 2, dtype=np.float32), audio])
    windows = []
    for i in range(0, len(padded), HOP_SAMPLES):
        window = padded[i : i + WINDOW_SAMPLES]
        if len(window) < WINDOW_SAMPLES:
            window = np.pad(window, (0, WINDOW_SAMPLES - len(window)))
        windows.append(window)
    stacked = np.stack(windows)[:, :, None]

    session = _session()
    frames_out, onsets_out = [], []
    for i in range(0, len(stacked), batch_size):
        note, onset = session.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": stacked[i : i + batch_size]},
        )
        frames_out.append(note)
        onsets_out.append(onset)

    n_frames = int(np.floor(original_length * (FRAMES_PER_SECOND / SAMPLE_RATE)))

    def unwrap(chunks: list[np.ndarray]) -> np.ndarray:
        out = np.concatenate(chunks)
        trim = OVERLAP_FRAMES // 2
        out = out[:, trim:-trim, :]
        return out.reshape(-1, out.shape[2])[:n_frames]

    return unwrap(frames_out), unwrap(onsets_out)


def frame_times(n_frames: int) -> np.ndarray:
    """Time in seconds of each output frame, including Basic Pitch's window alignment fix."""
    times = np.arange(n_frames) * FFT_HOP / SAMPLE_RATE
    window_numbers = np.floor(np.arange(n_frames) / WINDOW_FRAMES)
    window_offset = (FFT_HOP / SAMPLE_RATE) * (WINDOW_FRAMES - WINDOW_SAMPLES / FFT_HOP) + 0.0018
    return times - window_offset * window_numbers


def _inferred_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    """Add onsets where the note probability jumps, for attacks the onset head missed."""
    diffs = []
    for n in range(1, n_diff + 1):
        padded = np.concatenate([np.zeros((n, frames.shape[1])), frames])
        diffs.append(padded[n:] - padded[:-n])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0
    frame_diff[:n_diff] = 0
    peak = frame_diff.max()
    if peak > 0:
        frame_diff = onsets.max() * frame_diff / peak
    return np.maximum(onsets, frame_diff)


def _faint_attack(onsets: np.ndarray, taken: np.ndarray, start: int, floor: float) -> int:
    """Where a note found from its sound alone began: the strongest attack the onset model half
    heard on its pitch just before the sound grew strong enough, if one reached the floor. In a
    reverberant room a bow's soft attack under a piano chord is heard this faintly, and the
    sound itself builds up a tenth of a second or more after it."""
    first = max(0, start - ATTACK_LOOKBACK)
    owned = np.flatnonzero(taken[first:start])
    if len(owned):
        first += int(owned[-1]) + 1
    if first >= start:
        return start
    window = onsets[first : start + 1]
    k = int(np.argmax(window))
    peak = first + k
    if window[k] < floor or peak == start:
        return start
    if 0 < peak < len(onsets) - 1 and not (onsets[peak - 1] <= onsets[peak] >= onsets[peak + 1]):
        return start
    return peak


def pitch_loudness(audio: np.ndarray, times: np.ndarray) -> np.ndarray:
    """How loud each of the first few harmonics of each of the model's pitches sounds (dB) at
    each of the given times, shape (len(times), 88, REBOW_HARMONICS)."""
    import librosa

    n_fft = 1024
    power = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=FFT_HOP)) ** 2
    columns = np.clip(np.round(times * SAMPLE_RATE / FFT_HOP).astype(int), 0, power.shape[1] - 1)
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=n_fft)
    weights = np.zeros((N_PITCHES * REBOW_HARMONICS, len(freqs)), dtype=np.float32)
    for f in range(N_PITCHES):
        f0 = float(librosa.midi_to_hz(f + MIDI_OFFSET))
        for h in range(REBOW_HARMONICS):
            centre = f0 * (h + 1)
            band = (freqs >= centre * 2 ** (-0.6 / 12)) & (freqs <= centre * 2 ** (0.6 / 12))
            band[np.argmin(np.abs(freqs - centre))] = True
            weights[f * REBOW_HARMONICS + h, band] = 1
    loudness = 10 * np.log10(weights @ power[:, columns] + 1e-10)
    return loudness.T.reshape(len(times), N_PITCHES, REBOW_HARMONICS)


def _dip_depth(loudness: np.ndarray) -> np.ndarray:
    """How far each frame's sound lies below what comes back on both sides: the lower of the
    loudest frames in the 140 ms before and after it (skipping the frame next to it)."""
    from numpy.lib.stride_tricks import sliding_window_view

    n = loudness.shape[0]
    padded = np.pad(loudness, [(REBOW_SIDE, REBOW_SIDE)] + [(0, 0)] * (loudness.ndim - 1), mode="edge")
    windows = sliding_window_view(padded, REBOW_SIDE - 1, axis=0).max(axis=-1)
    before = windows[:n]  # frames j-SIDE .. j-2
    after = windows[REBOW_SIDE + 2 : REBOW_SIDE + 2 + n]  # frames j+2 .. j+SIDE
    return np.minimum(before, after) - loudness


def _bow_score(loudness: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    """How much each frame of each pitch looks like a bow change (frames x pitches).

    As the bow turns the sound dips for a moment in every harmonic at once and comes back with
    a rise, and the onset model often half hears it. None of these is sure on its own, above all
    in a room, where the echo fills the dip, but together they rise above what a held note does."""
    from numpy.lib.stride_tricks import sliding_window_view

    dips = _dip_depth(loudness)
    total = 10 * np.log10((10 ** (loudness / 10)).sum(axis=2))
    n = total.shape[0]
    padded = np.pad(total, [(1, 9), (0, 0)], mode="edge")
    low = sliding_window_view(padded[0 : n + 2], 3, axis=0).min(axis=-1)[:n]  # frames k-1 .. k+1
    later = sliding_window_view(padded[5 : n + 10], 5, axis=0).mean(axis=-1)[:n]  # frames k+4 .. k+8
    near = np.maximum(onsets, np.maximum(np.roll(onsets, 1, axis=1), np.roll(onsets, -1, axis=1)))
    weakest, mean, rise, attack = REBOW_WEIGHTS
    return weakest * dips.min(axis=2) + mean * dips.mean(axis=2) + rise * (later - low) + attack * near


def _dips_on_top(
    depth: np.ndarray, need: float, frames: np.ndarray, taken: dict[int, list[int]], options: TranscribeOptions
) -> list[tuple[int, int]]:
    """The frames (start, pitch index) where `depth` peaks at `need` or more on a held top-line
    note, away from the attacks in `taken` (which the ones found join)."""
    n = frames.shape[0]
    peaks = np.zeros_like(depth)
    index = scipy.signal.argrelmax(depth, axis=0)
    peaks[index] = depth[index]
    ks, fs = np.where(peaks >= need)
    found = []
    for k, f in sorted(zip(ks, fs, strict=True), key=lambda kf: -depth[kf[0], kf[1]]):
        start = int(k) + 2  # the new note is heard as the sound comes back
        if k < 4 or start + 4 >= n:
            continue
        if min(frames[k - 4 : k - 1, f].min(), frames[start : start + 4, f].min()) < options.held:
            continue  # not a held note going on through the dip
        if (frames[k, f + 2 :] >= options.held).any():
            continue  # not the top line
        if any(abs(start - t) < REBOW_SPACING for t in taken.get(int(f), [])):
            continue
        taken.setdefault(int(f), []).append(start)
        found.append((start, int(f)))
    return found


def _bow_changes(
    frames: np.ndarray,
    loudness: np.ndarray,
    onsets: np.ndarray,
    onset_t: np.ndarray,
    onset_f: np.ndarray,
    options: TranscribeOptions,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Add an attack where the top line's note sounds on but all its harmonics dip together for
    a moment: the bow changing on the same pitch, which the onset model, hearing no new pitch,
    seldom marks. A room's echo makes a held note's harmonics dip too, as vibrato moves them
    through it, but one at a time. Only the top line, where a dip is the melody's own and not
    another part's under it, and only away from attacks already on that pitch.

    Also returns the fainter changes (`options.rebow_score`), which are not attacks: a room's
    echo or a fermata's swell can look like them, so the score decides (Note.changes)."""
    taken: dict[int, list[int]] = {}
    for t, f in zip(onset_t, onset_f, strict=True):
        taken.setdefault(int(f), []).append(int(t))
    added = []
    if options.rebow_db is not None:
        added = _dips_on_top(_dip_depth(loudness).min(axis=2), options.rebow_db, frames, taken, options)
    fainter = []
    if options.rebow_score is not None:
        score = _bow_score(loudness, onsets)
        sounding = frames >= options.held
        above = np.flip(np.cumsum(np.flip(sounding, axis=1), axis=1), axis=1)  # pitches sounding at or above
        steady = sounding & (np.pad(above[:, 2:], [(0, 0), (0, 2)]) == 0)  # held top line
        for shift in (-4, -2, 2, 4):
            steady &= np.roll(sounding, shift, axis=0)
        need = options.rebow_score
        if steady.sum() >= 100:
            need = max(need, float(np.percentile(score[steady], REBOW_LEVEL)) + REBOW_ABOVE)
        fainter = sorted(_dips_on_top(score, need, frames, taken, options))
    if added:
        onset_t = np.concatenate([onset_t, np.array([k for k, _ in added], dtype=onset_t.dtype)])
        onset_f = np.concatenate([onset_f, np.array([f for _, f in added], dtype=onset_f.dtype)])
        order = np.lexsort((onset_f, onset_t))
        onset_t, onset_f = onset_t[order], onset_f[order]
    return onset_t, onset_f, fainter


def decode_notes(
    frames: np.ndarray,
    onsets: np.ndarray,
    options: TranscribeOptions,
    loudness: np.ndarray | None = None,
    changes: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, int, float]]:
    """Turn probabilities into (start_frame, end_frame, midi_pitch, amplitude) events.
    `loudness` (from pitch_loudness, one row per frame) lets `options.rebow_db` find bow changes;
    the fainter ones (`options.rebow_score`) are added to `changes` as (frame, midi_pitch)."""
    n_frames = frames.shape[0]
    if n_frames < 3:
        return []
    min_len = int(round(options.min_note_ms / 1000 * (SAMPLE_RATE / FFT_HOP)))
    run_ms = options.min_note_ms if options.min_run_ms is None else options.min_run_ms
    min_in_run = int(round(run_ms / 1000 * (SAMPLE_RATE / FFT_HOP)))
    thresh = options.frame_threshold

    frames = frames.copy()
    onsets = onsets.copy()
    low = max(0, options.min_pitch - MIDI_OFFSET)
    high = min(N_PITCHES, options.max_pitch - MIDI_OFFSET + 1)
    for matrix in (frames, onsets):
        matrix[:, :low] = 0
        matrix[:, high:] = 0

    if options.infer_onsets:
        onsets = _inferred_onsets(onsets, frames)
    peaks = np.zeros_like(onsets)
    peak_idx = scipy.signal.argrelmax(onsets, axis=0)
    peaks[peak_idx] = onsets[peak_idx]
    onset_t, onset_f = np.where(peaks >= options.onset_threshold)
    if options.reattack_threshold is not None:
        # Vibrato and other instruments' attacks stir the onset head in the middle of a held
        # note; only a clear attack starts the same pitch again.
        before = np.stack([frames[np.maximum(onset_t - k, 0), onset_f] for k in range(_SOUNDING_FRAMES + 1)])
        sounding = (onset_t >= _SOUNDING_FRAMES) & (before.min(axis=0) >= options.held)
        need = np.full(len(onset_t), options.reattack_threshold)
        if options.reattack_among is not None:
            # Other instruments' attacks stir the onset head on a held pitch, so where other notes
            # sound (beyond the pitch and its neighbours, which vibrato touches) the attack must be clearer.
            now = frames[onset_t] >= thresh
            rows = np.arange(len(onset_t))
            for step in (-1, 0, 1):
                now[rows, np.clip(onset_f + step, 0, N_PITCHES - 1)] = False
            need[now.any(axis=1)] = options.reattack_among
        keep = ~sounding | (peaks[onset_t, onset_f] >= need)
        onset_t, onset_f = onset_t[keep], onset_f[keep]
    if (options.rebow_db is not None or options.rebow_score is not None) and loudness is not None:
        onset_t, onset_f, fainter = _bow_changes(frames, loudness, onsets, onset_t, onset_f, options)
        if changes is not None:
            changes.extend((k, f + MIDI_OFFSET) for k, f in fainter)

    remaining = frames.copy()
    taken = np.zeros(frames.shape, dtype=bool)
    events: list[tuple[int, int, int, float]] = []

    def clear(start: int, end: int, f: int) -> None:
        remaining[start:end, max(0, f - 1) : f + 2] = 0

    # Latest onsets first, so each note stops where the next attack on that pitch begins.
    for start, f in zip(onset_t[::-1], onset_f[::-1], strict=True):
        if start >= n_frames - 1:
            continue
        i, below = start + 1, 0
        while i < n_frames - 1 and below < ENERGY_TOLERANCE:
            below = below + 1 if remaining[i, f] < thresh else 0
            i += 1
        i -= below
        if i - start <= min_in_run:
            continue
        clear(start, i, f)
        taken[start:i, f] = True
        events.append((int(start), int(i), int(f) + MIDI_OFFSET, float(frames[start:i, f].mean())))

    # Sustained energy with no detected onset still becomes a note, grown from its strongest frame.
    while True:
        mid, f = np.unravel_index(np.argmax(remaining), remaining.shape)
        if remaining[mid, f] <= thresh:
            break
        remaining[mid, f] = 0
        i, below = mid + 1, 0
        while i < n_frames - 1 and below < ENERGY_TOLERANCE:
            below = below + 1 if remaining[i, f] < thresh else 0
            remaining[i, max(0, f - 1) : f + 2] = 0
            i += 1
        end = i - 1 - below
        i, below = mid - 1, 0
        while i > 0 and below < ENERGY_TOLERANCE:
            below = below + 1 if remaining[i, f] < thresh else 0
            remaining[i, max(0, f - 1) : f + 2] = 0
            i -= 1
        start = i + 1 + below
        if end - start <= min_len:
            continue
        amplitude = float(frames[start:end, f].mean())
        if options.attack_floor is not None:
            start = _faint_attack(onsets[:, f], taken[:, f], start, options.attack_floor)
        taken[start:end, f] = True
        events.append((int(start), int(end), int(f) + MIDI_OFFSET, amplitude))

    if min_in_run < min_len:
        in_run = _in_runs({event[0] for event in events})
        events = [e for e in events if e[1] - e[0] > min_len or e[0] in in_run]
    return events


def _in_runs(starts: set[int]) -> set[int]:
    """The attacks (frames) that are part of a run: RUN_NOTES or more in a row, each RUN_GAP after
    the one before. A single short note elsewhere is more often a bow's scrape than music."""
    shortest, longest = (seconds * SAMPLE_RATE / FFT_HOP for seconds in RUN_GAP)
    found: set[int] = set()
    run: list[int] = []
    together: list[int] = []  # the attacks heard as one with the last of the run
    for start in sorted(starts):
        gap = start - run[-1] if run else 0
        if run and gap < shortest:
            together.append(start)
            continue
        if run and gap > longest:
            run, together = [], []
        run.append(start)
        if len(run) >= RUN_NOTES:
            found.update(run, together)
    return found


def _without_ringing(
    notes: list[Note], audio: np.ndarray, offset: float, ring_db: float, speed: float = 1.0
) -> list[Note]:
    """Leave out the notes at the end that are only the last note ringing (see RING_RISE).
    `speed` is how much faster the audio is played than the notes' times say (see RETUNE_FROM)."""
    count = len(audio) // FFT_HOP
    if count < 20 or not notes:
        return notes
    power = (audio[: count * FFT_HOP].reshape(count, FFT_HOP) ** 2).mean(axis=1)
    level = 10 * np.log10(np.convolve(power, np.ones(5) / 5, "same") + 1e-12)
    reach = int(RING_BEFORE * SAMPLE_RATE / FFT_HOP)

    def quiet(frame: int) -> bool:
        return bool(level[frame : frame + 13].max() <= level[max(0, frame - reach) : max(1, frame)].max() - ring_db)

    kept = list(notes)
    while len(kept) > 1:
        last, before = kept[-1], kept[:-1]
        frame = min(int((last.start - offset) / speed * SAMPLE_RATE / FFT_HOP), count - 1)
        after = float(level[frame : frame + 13].max())
        rise = after - float(level[max(0, frame - 13) : max(1, frame - 3)].min())
        rings_on = any(
            n.end - last.start >= (-0.03 if n.pitch == last.pitch else RING_OVERLAP) for n in before[-4:]
        )
        if not quiet(frame) or rise >= RING_RISE or not rings_on:
            break
        kept = before
    # A bow change half heard while the last note rings is only the ringing wavering.
    last = kept[-1]
    frames = [min(int((t - offset) / speed * SAMPLE_RATE / FFT_HOP), count - 1) for t in last.changes]
    changes = tuple(t for t, k in zip(last.changes, frames, strict=True) if not quiet(k))
    kept[-1] = replace(last, changes=changes)
    return kept


def transcribe_general(
    path: Path,
    options: TranscribeOptions = TranscribeOptions(),
    start: float | None = None,
    end: float | None = None,
) -> list[Note]:
    """Transcribe any instrument with Basic Pitch. Times are measured from the start of the file."""
    audio = load_audio(path, start, end)
    speed = 1.0
    off = tuning(audio)
    if abs(off) >= RETUNE_FROM:
        import librosa

        speed = 2 ** (-off / 12)
        audio = librosa.resample(audio, orig_sr=SAMPLE_RATE * speed, target_sr=SAMPLE_RATE)
    frames, onsets = run_model(audio)
    times = frame_times(frames.shape[0] + 1)
    rebow = options.rebow_db is not None or options.rebow_score is not None
    loudness = pitch_loudness(audio, times[:-1]) if rebow else None
    changes: list[tuple[int, int]] = []
    events = [e for e in decode_notes(frames, onsets, options, loudness, changes) if e[3] >= options.min_confidence]
    offset = start or 0.0
    notes = [
        Note(
            start=round(float(times[s]) * speed + offset, 4),
            end=round(float(times[e]) * speed + offset, 4),
            pitch=pitch,
            velocity=int(np.clip(round(127 * amplitude), 1, 127)),
            changes=tuple(
                round(float(times[k]) * speed + offset, 4) for k, p in changes if p == pitch and s + 4 <= k <= e - 4
            ),
        )
        for s, e, pitch, amplitude in events
    ]
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    if options.ring_db is None:
        return notes
    return _without_ringing(notes, audio, offset, options.ring_db, speed)


MODELS = ("auto", "piano", "general")


def transcribe(
    path: Path,
    model: str = "auto",
    options: TranscribeOptions = TranscribeOptions(),
    start: float | None = None,
    end: float | None = None,
) -> tuple[list[Note], str]:
    """Transcribe an audio file. Returns the notes and the model that was used.

    "piano" is far more accurate on piano recordings but needs the optional
    piano extra; "general" works on any instrument and is always available;
    "auto" picks "piano" when it is installed.
    """
    from . import piano

    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, not {model!r}.")
    if start is not None or end is not None:
        import soundfile

        length = float(soundfile.info(str(path)).duration)
        if end is not None and end <= (start or 0.0):
            raise ValueError("The end time must be later than the start time.")
        if start is not None and start >= length:
            raise ValueError(
                f"The recording is {int(length // 60)}:{int(length % 60):02d} long, so there is nothing "
                f"after {int(start // 60)}:{int(start % 60):02d}."
            )
    if model == "auto":
        model = "piano" if piano.available() else "general"
    if model == "piano":
        return piano.transcribe_piano(path, start, end), "piano"
    return transcribe_general(path, options, start, end), "general"
