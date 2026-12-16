"""Audio to note events with Spotify's Basic Pitch model, run through ONNX Runtime.

The model file and the note-decoding algorithm come from Basic Pitch
(https://github.com/spotify/basic-pitch, Copyright 2022 Spotify AB, Apache-2.0;
see models/basic_pitch/LICENSE and NOTICE). The decoding here is a
reimplementation of basic_pitch.note_creation.output_to_notes_polyphonic so the
package runs without TensorFlow, which Basic Pitch pins to versions that have no
wheels for current Python releases.
"""

from __future__ import annotations

from dataclasses import dataclass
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
_SOUNDING_FRAMES = 3  # frames before an attack in which its pitch must sound for it to be "already sounding"


@dataclass(frozen=True)
class TranscribeOptions:
    onset_threshold: float = 0.6  # higher = fewer, more certain notes
    frame_threshold: float = 0.3  # higher = shorter notes, fewer faint ones
    min_confidence: float = 0.43  # drop notes whose mean probability is below this
    infer_onsets: bool = False  # also start notes where energy jumps (finds more, invents more)
    reattack_threshold: float | None = 0.72  # an attack on a pitch already sounding must reach this to split it
    held: float = 0.3  # a pitch is "already sounding" if its note probability stayed this high just before
    reattack_among: float | None = None  # reattack_threshold where other notes sound too (None: the same)
    min_note_ms: float = 110.0
    min_pitch: int = 21
    max_pitch: int = 108


def options_for(part: str) -> TranscribeOptions:
    """The note detection for what the score is written for. A piano's notes fade as they ring,
    and an attack the note model half hears on a fading note is seldom a new one. A bowed note
    keeps its strength while it sounds, so on a violin a pitch that has faded or dipped (the
    line went elsewhere and came back) is attacked anew; but under an accompaniment, whose
    attacks stir the onset model on the held violin note, only a clear attack splits it."""
    return TranscribeOptions(held=0.45, reattack_among=0.8) if part == "violin" else TranscribeOptions()


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(MODEL_PATH), options, providers=["CPUExecutionProvider"])


def load_audio(path: Path, start: float | None = None, end: float | None = None) -> np.ndarray:
    import librosa

    duration = None if end is None else end - (start or 0.0)
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, offset=start or 0.0, duration=duration)
    return audio.astype(np.float32)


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


def decode_notes(
    frames: np.ndarray, onsets: np.ndarray, options: TranscribeOptions
) -> list[tuple[int, int, int, float]]:
    """Turn probabilities into (start_frame, end_frame, midi_pitch, amplitude) events."""
    n_frames = frames.shape[0]
    if n_frames < 3:
        return []
    min_len = int(round(options.min_note_ms / 1000 * (SAMPLE_RATE / FFT_HOP)))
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

    remaining = frames.copy()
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
        if i - start <= min_len:
            continue
        clear(start, i, f)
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
        events.append((int(start), int(end), int(f) + MIDI_OFFSET, float(frames[start:end, f].mean())))

    return events


def transcribe_general(
    path: Path,
    options: TranscribeOptions = TranscribeOptions(),
    start: float | None = None,
    end: float | None = None,
) -> list[Note]:
    """Transcribe any instrument with Basic Pitch. Times are measured from the start of the file."""
    audio = load_audio(path, start, end)
    frames, onsets = run_model(audio)
    events = [e for e in decode_notes(frames, onsets, options) if e[3] >= options.min_confidence]
    times = frame_times(frames.shape[0] + 1)
    offset = start or 0.0
    notes = [
        Note(
            start=round(float(times[s]) + offset, 4),
            end=round(float(times[e]) + offset, 4),
            pitch=pitch,
            velocity=int(np.clip(round(127 * amplitude), 1, 127)),
        )
        for s, e, pitch, amplitude in events
    ]
    return sorted(notes, key=lambda n: (n.start, n.pitch))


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
        import librosa

        length = float(librosa.get_duration(path=str(path)))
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
