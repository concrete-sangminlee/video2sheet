"""A violin that sounds played, for the score's playback.

`sound.synthesize` draws each note with a few harmonics: enough to hear a wrong pitch, but
nothing like a violin. This module plays a violin part with the solo-violin model of
Magenta's DDSP (Engel et al., "DDSP: Differentiable Digital Signal Processing", ICLR 2020),
which learned from recordings of a violinist. Given how high and how loud the violin is at
each moment, it draws the violin's sound: the harmonics as the bow pulls them, the hiss of
the bow, and the room it was recorded in.

How high and how loud come from the written notes, drawn the way a player bows them
(`controls`). A note starts with the bite of the bow; a phrase grows towards its middle
and higher notes sound out more; a held note swells and eases off; the bow changes between
notes with a small dip in the sound, a deeper one when the same pitch is played again;
vibrato comes in a moment after a note starts and widens on long notes; the last note
before a rest rings off. The timing stays exactly as written, so the page's bar marks keep
step with the sound.

The model's weights are not part of video2sheet. `fetch` downloads them once from
Magenta's public storage, where the DDSP timbre-transfer notebook gets them (58 MB, most of
it training state), keeps the 4.8 million numbers that make the sound (19 MB) and throws
the rest away. Until they are downloaded, the score is played with `sound.synthesize`.
The model was trained at 16 kHz, so nothing sounds above 8 kHz: the violin as heard from a
few rows back.
"""

from __future__ import annotations

import os
import struct
import urllib.request
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np

from .home import state_home

SAMPLE_RATE = 16000
FRAME_RATE = 250  # the model reads and writes one frame every 4 ms
_HOP = SAMPLE_RATE // FRAME_RATE
CHECKPOINT = ("https://storage.googleapis.com/ddsp/models/timbre_transfer_colab/2021-07-08/"
              "solo_violin_ckpt/ckpt-40000")
MODELS_VARIABLE = "VIDEO2SHEET_MODELS"  # where model weights are kept, else ~/.video2sheet/models
_FILE = "violin-ddsp-2021-07-08.npz"
_LARGEST_DOWNLOAD = 100_000_000  # bytes; the checkpoint is 58 MB
_NEEDED = {  # weights the sound cannot be made without, and their shapes
    "decoder.rnn.rnn.cell.kernel": (1024, 1536),
    "decoder.rnn.rnn.cell.recurrent_kernel": (512, 1536),
    "decoder.rnn.rnn.cell.bias": (2, 1536),
    "decoder.dense_out.kernel": (512, 126),
    "decoder.dense_out.bias": (126,),
    "processor_group.reverb.ir": (48000,),
}

# How the model reads its two curves: MIDI pitch / 127, and loudness (dB, A-weighted, as in
# DDSP 1.x) / 120 + 1.
_PITCH_SCALE = 127.0
_LOUDNESS_RANGE = 120.0
_HARMONICS = 60  # the model's output: an amplitude, 60 harmonics' shares, 65 noise bands
_NOISE_BIAS = -5.0
_CHUNK = 2048  # frames decoded at once

# How a player bows the notes. The model sounds like a violin held at an even bow only in a
# narrow band of its loudness input, about -26 to -22 dB: below it the sound trembles, and
# across it the sound hardly gets louder anyway. So the input stays in that band, where it
# shapes how the bow takes and leaves the string, and the dynamics (phrases, swells, a note
# ringing off) are given to the sound it makes.
_BOWED = -24.0  # the model's loudness input while a note is bowed
_BRIGHTER = 0.3  # of each dB louder, the part also given to the input (a firmer bow is brighter)
_HUSHED = -120.0  # dB: the gain in a rest. The model's input stays at _BOWED there: silence in it
#                  upsets the model, whose next notes then lose their fundamental (15 to 45 dB)
_PHRASE = 4.0  # dB louder at the middle of a phrase than at its ends
_PHRASE_GAP = 0.25  # seconds of rest that end a phrase
_PITCH_TILT = 0.3  # dB louder for each semitone above the part's middle pitch
_HELD_LOUDER = 2.0  # dB louder for a note held 1.2 s or more than for a short one
_LEGATO_GAP = 0.08  # seconds: notes closer than this are joined by a change of bow
_ATTACK = (0.035, 0.06)  # seconds to reach full sound: after a change of bow, after a rest
_BITE = (1.5, 0.07)  # dB louder as the bow takes the string, fading over this many seconds
_BOW_CHANGE = ((3.0, 2.0), (10.0, 20.0), 0.06)  # dB the input and the sound dip as the bow changes:
#                                             to another pitch, to the same one; over seconds
_RING = (0.09, 0.16)  # seconds for a note before a rest to fall 30 dB: short note, long note
_SWELL = (2.5, 1.5)  # dB a note longer than half a second swells, then eases off at its end
_GLIDE = 6  # frames over which the pitch moves to the next note (24 ms)
_VIBRATO_RATE = 5.6  # times a second
_VIBRATO_DEPTH = (0.16, 0.26)  # semitones each way: a note of a quarter second, of 1.2 s or more
_VIBRATO_DELAY = 0.16  # seconds into a note before the vibrato starts (at most a quarter of it)
_VIBRATO_SHORTEST = 0.22  # seconds: shorter notes have none
_DRIFT = 0.04  # semitones of slow wandering in the pitch, as no player holds it exactly
_TAIL = 1.5  # seconds after the last note, for the room to fade
_HISS = 0.35  # of the bow's noise the model makes at that input, how much is kept: a cleaner tone
# The harmonics as a real violin has them. Measured on the Bach10 violinist (the odd pieces;
# benchmarks/violin_sound.py), the model's low notes have their second harmonic 6.5 dB above
# the fundamental where the violinist's are level, which thins the sound and makes it heard
# an octave high; and its middle harmonics are weaker, its upper ones stronger, than the violinist's.
_FUNDAMENTAL = (6.0, 66.0, 72.0)  # dB more fundamental up to MIDI 66 (F#4), none from 72 (C5), linearly between
_FAINTEST = -18.0  # dB: the fundamental against the strongest harmonic, at the least. A violin's body
#                     hardly carries the lowest notes' fundamentals, but the model's are down to 45 dB under
_HARMONIC_DB = ((4, 7, 4.0), (8, 12, -4.0))  # harmonics first to last, dB


def weights_path() -> Path:
    """Where the downloaded weights are kept: VIDEO2SHEET_MODELS, else ~/.video2sheet/models."""
    folder = os.environ.get(MODELS_VARIABLE)
    return (Path(folder) if folder else state_home() / "models") / _FILE


def available() -> bool:
    return weights_path().is_file()


# --- Downloading the weights ---------------------------------------------------------------
# A TensorFlow checkpoint is an index (a LevelDB table: tensor name -> where its bytes are)
# and a data file. Reading them directly keeps TensorFlow out of video2sheet.


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, at


def _unsnappy(data: bytes) -> bytes:
    """Undo Snappy compression (the index's blocks are compressed with it)."""
    size, at = _varint(data, 0)
    out = bytearray()
    while at < len(data):
        tag = data[at]
        at += 1
        kind = tag & 3
        if kind == 0:  # literal bytes
            length = tag >> 2
            if length >= 60:
                count = length - 59
                length = int.from_bytes(data[at:at + count], "little")
                at += count
            out += data[at:at + length + 1]
            at += length + 1
            continue
        if kind == 1:
            length, back = 4 + ((tag >> 2) & 7), ((tag >> 5) << 8) | data[at]
            at += 1
        else:
            width = 2 if kind == 2 else 4
            length, back = 1 + (tag >> 2), int.from_bytes(data[at:at + width], "little")
            at += width
        if back == 0 or back > len(out):
            raise ValueError("the checkpoint's index is damaged")
        for _ in range(length):  # a copy may overlap what it writes
            out.append(out[-back])
    if len(out) != size:
        raise ValueError("the checkpoint's index is damaged")
    return bytes(out)


def _block(table: bytes, offset: int, size: int) -> list[tuple[bytes, bytes]]:
    data = table[offset:offset + size]
    compression = table[offset + size]
    if compression == 1:
        data = _unsnappy(data)
    elif compression != 0:
        raise ValueError("the checkpoint's index is compressed in a way this cannot read")
    restarts = struct.unpack_from("<I", data, len(data) - 4)[0]
    end = len(data) - 4 - 4 * restarts
    at, key, entries = 0, b"", []
    while at < end:
        shared, at = _varint(data, at)
        own, at = _varint(data, at)
        length, at = _varint(data, at)
        key = key[:shared] + data[at:at + own]
        at += own
        entries.append((key, data[at:at + length]))
        at += length
    return entries


def _fields(message: bytes) -> dict[int, list]:
    """The fields of a protocol buffer message, by number (no schema needed for these)."""
    at, fields = 0, {}
    while at < len(message):
        tag, at = _varint(message, at)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value, at = _varint(message, at)
        elif wire == 2:
            length, at = _varint(message, at)
            value, at = message[at:at + length], at + length
        elif wire in (1, 5):
            width = 8 if wire == 1 else 4
            value, at = message[at:at + width], at + width
        else:
            raise ValueError("the checkpoint's index is damaged")
        fields.setdefault(number, []).append(value)
    return fields


def read_checkpoint(index: bytes, data: Path) -> dict[str, np.ndarray]:
    """The model's float32 weights in a TensorFlow checkpoint, by name ("decoder.rnn...")."""
    footer = index[-48:]
    _, at = _varint(footer, 0)  # the metaindex block, not needed
    _, at = _varint(footer, at)
    offset, at = _varint(footer, at)
    size, at = _varint(footer, at)
    entries = []
    for _, handle in _block(index, offset, size):
        where, at = _varint(handle, 0)
        length, _ = _varint(handle, at)
        entries += _block(index, where, length)
    weights = {}
    for key, value in entries:
        name = key.decode("utf-8", "replace")
        if (not name.startswith("model/") or not name.endswith("/.ATTRIBUTES/VARIABLE_VALUE")
                or "OPTIMIZER_SLOT" in name):
            continue  # the header, the training state
        entry = _fields(value)
        if entry.get(1, [0])[0] != 1:  # DT_FLOAT
            continue
        shape = [_fields(dim).get(1, [0])[0] for dim in _fields(entry[2][0]).get(2, [])] if 2 in entry else []
        start, length = entry.get(4, [0])[0], entry.get(5, [0])[0]
        values = np.fromfile(data, dtype="<f4", count=length // 4, offset=start)
        if values.size * 4 != length or values.size != int(np.prod(shape)):
            raise ValueError("the checkpoint's data file is shorter than its index says")
        name = name[len("model/"):-len("/.ATTRIBUTES/VARIABLE_VALUE")].replace("/", ".")
        weights[name] = values.reshape(shape)
    return weights


def _download(url: str, path: Path, opener: Callable) -> None:
    with opener(url, timeout=60) as response, path.open("wb") as out:
        size = 0
        while chunk := response.read(1 << 20):
            size += len(chunk)
            if size > _LARGEST_DOWNLOAD:
                raise ValueError("the download is much larger than the violin model should be")
            out.write(chunk)


def fetch(url: str = CHECKPOINT, opener: Callable = urllib.request.urlopen) -> Path:
    """Download the violin model's weights once and keep what makes the sound."""
    target = weights_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    index, data = target.with_name(target.name + ".index.part"), target.with_name(target.name + ".data.part")
    part = target.with_name(target.name + ".part.npz")
    try:
        try:
            _download(url + ".index", index, opener)
            _download(url + ".data-00000-of-00001", data, opener)
        except OSError as error:
            raise RuntimeError(f"Could not download the violin sound ({error}). Check the internet connection "
                               "and run `video2sheet get-violin` again.") from error
        try:
            weights = read_checkpoint(index.read_bytes(), data)
        except (ValueError, IndexError, struct.error) as error:
            raise RuntimeError(f"The downloaded violin sound could not be read ({error}). "
                               "Run `video2sheet get-violin` again.") from error
        for name, shape in _NEEDED.items():
            if name not in weights or weights[name].shape != shape:
                raise RuntimeError("The downloaded violin model is not the one expected; "
                                   "video2sheet may need an update.")
        np.savez(part, **weights)
        part.replace(target)
    finally:
        for leftover in (index, data, part):
            leftover.unlink(missing_ok=True)
    _model.cache_clear()
    return target


# --- The model -----------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _model() -> dict[str, np.ndarray]:
    with np.load(weights_path()) as saved:
        return {name: saved[name].astype(np.float32) for name in saved.files}


def _stack(weights: dict[str, np.ndarray], name: str, x: np.ndarray) -> np.ndarray:
    """Three times: dense layer, layer norm, leaky ReLU."""
    for layer in range(3):
        prefix = f"{name}.layer_with_weights-{layer}"
        x = x @ weights[f"{prefix}.layer_with_weights-0.kernel"] + weights[f"{prefix}.layer_with_weights-0.bias"]
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-3)
        x = x * weights[f"{prefix}.layer_with_weights-1.gamma"] + weights[f"{prefix}.layer_with_weights-1.beta"]
        x = np.where(x > 0, x, 0.2 * x)
    return x


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _gru(weights: dict[str, np.ndarray], x: np.ndarray, state: np.ndarray) -> np.ndarray:
    """The recurrent layer over x's frames, from `state` (updated in place to the last one)."""
    kernel, recurrent = weights["decoder.rnn.rnn.cell.kernel"], weights["decoder.rnn.rnn.cell.recurrent_kernel"]
    bias = weights["decoder.rnn.rnn.cell.bias"]
    width = recurrent.shape[0]
    inputs = x @ kernel + bias[0]
    out = np.empty((len(x), width), np.float32)
    for frame, given in enumerate(inputs):
        inner = state @ recurrent + bias[1]
        update = _sigmoid(given[:width] + inner[:width])
        reset = _sigmoid(given[width:2 * width] + inner[width:2 * width])
        candidate = np.tanh(given[2 * width:] + reset * inner[2 * width:])
        state[:] = update * state + (1 - update) * candidate
        out[frame] = state
    return out


def _scaled(x: np.ndarray) -> np.ndarray:
    """DDSP's exp_sigmoid: 2 * sigmoid(x) ** ln(10) + 1e-7."""
    return 2.0 * _sigmoid(x) ** np.log(10.0) + 1e-7


def decode(weights: dict[str, np.ndarray], f0_hz: np.ndarray, loudness_db: np.ndarray):
    """The model's synthesizer settings for each frame: overall amplitude, the share of each
    harmonic, and the loudness of the bow's noise in each band."""
    pitch = (12 * np.log2(np.maximum(f0_hz, 1e-5) / 440.0) + 69)[:, None].astype(np.float32) / _PITCH_SCALE
    loudness = (loudness_db / _LOUDNESS_RANGE + 1.0)[:, None].astype(np.float32)
    state = np.zeros(weights["decoder.rnn.rnn.cell.recurrent_kernel"].shape[0], np.float32)
    out = np.empty((len(pitch), weights["decoder.dense_out.bias"].shape[0]), np.float32)
    for first in range(0, len(pitch), _CHUNK):  # a few thousand frames at a time, to keep memory small
        last = first + _CHUNK
        heard = _stack(weights, "decoder.input_stacks.0", loudness[first:last])
        sung = _stack(weights, "decoder.input_stacks.1", pitch[first:last])
        memory = _gru(weights, np.concatenate([heard, sung], -1), state)
        chunk = _stack(weights, "decoder.out_stack", np.concatenate([heard, sung, memory], -1))
        out[first:last] = chunk @ weights["decoder.dense_out.kernel"] + weights["decoder.dense_out.bias"]
    return (_scaled(out[:, 0]), _scaled(out[:, 1:1 + _HARMONICS]),
            _scaled(out[:, 1 + _HARMONICS:] + _NOISE_BIAS))


def _harmonic(f0_hz: np.ndarray, amplitude: np.ndarray, shares: np.ndarray) -> np.ndarray:
    frames, count = shares.shape
    numbers = np.arange(1, count + 1)
    audible = f0_hz[:, None] * numbers < SAMPLE_RATE / 2
    shares = np.where(audible, shares, 0.0)
    shares = shares / np.maximum(shares.sum(-1, keepdims=True), 1e-7)
    envelopes = amplitude[:, None] * shares
    at_frames, at_samples = np.arange(frames) * _HOP, np.arange(frames * _HOP)
    f0 = np.interp(at_samples, at_frames, f0_hz)
    phase = np.mod(2 * np.pi * np.cumsum(f0) / SAMPLE_RATE, 2 * np.pi)
    out = np.zeros(len(at_samples), np.float32)
    for index in range(count):
        if not audible[:, index].any():
            break
        number = index + 1
        level = np.interp(at_samples, at_frames, envelopes[:, index]).astype(np.float32)
        level[f0 * number >= SAMPLE_RATE / 2] = 0.0
        out += level * np.sin(number * phase).astype(np.float32)
    return out


def _noise(bands: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """White noise shaped, frame by frame, by the model's band loudnesses (DDSP's
    FilteredNoise: a zero-phase filter, Hann-windowed, applied by overlap-add)."""
    frames, count = bands.shape
    taps = 2 * (count - 1)
    window = np.fft.fftshift(np.hanning(taps + 1)[:-1])
    responses = np.fft.fftshift(np.fft.irfft(bands, axis=-1) * window, axes=-1)
    size = 1 << int(np.ceil(np.log2(_HOP + taps - 1)))
    spread = size // _HOP
    out = np.zeros((frames + spread, _HOP))
    for first in range(0, frames, 4096):
        last = min(frames, first + 4096)
        chunk = rng.uniform(-1, 1, (last - first, _HOP))
        heard = np.fft.irfft(np.fft.rfft(chunk, size) * np.fft.rfft(responses[first:last], size), size)
        for part in range(spread):
            out[first + part:last + part] += heard[:, part * _HOP:(part + 1) * _HOP]
    delay = (taps - 1) // 2 - 1
    return out.reshape(-1)[delay:delay + frames * _HOP]


def _body(f0_hz: np.ndarray) -> np.ndarray:
    """Each harmonic's gain, frame by frame, that gives the model's violin a real one's balance
    (`_FUNDAMENTAL`, `_HARMONIC_DB`); the harmonics are shared out anew afterwards, so the
    sound is as loud as before."""
    db = np.zeros((len(f0_hz), _HARMONICS), np.float32)
    for first, last, gain in _HARMONIC_DB:
        db[:, first - 1:last] = gain
    boost, full, none = _FUNDAMENTAL
    midi = 69 + 12 * np.log2(np.maximum(f0_hz, 1.0) / 440)
    db[:, 0] += boost * np.clip((none - midi) / (none - full), 0, 1)
    return 10 ** (db / 20)


def sound_of(weights: dict[str, np.ndarray], f0_hz: np.ndarray, loudness_db: np.ndarray,
             gain_db: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """The violin's sound for the curves (FRAME_RATE frames each), at SAMPLE_RATE: pitch and
    loudness for the model, and a gain for what it plays, before the room."""
    from scipy.signal import fftconvolve

    amplitude, shares, bands = decode(weights, f0_hz, loudness_db)
    shares = shares * _body(f0_hz)
    shares[:, 0] = np.maximum(shares[:, 0], 10 ** (_FAINTEST / 20) * shares.max(axis=1))
    dry = _harmonic(f0_hz, amplitude, shares) + _HISS * _noise(bands, np.random.default_rng(seed))
    if gain_db is not None:
        at_frames = np.arange(len(gain_db)) * _HOP
        dry = dry * 10 ** (np.interp(np.arange(len(dry)), at_frames, gain_db) / 20)
    room = weights["processor_group.reverb.ir"].astype(np.float64).copy()
    room[0] = 0.0  # the dry sound is added as it is
    return (dry + fftconvolve(dry, room)[: len(dry)]).astype(np.float32)


# --- Playing the notes ---------------------------------------------------------------------


def _line(notes: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    """One note at a time, as a violin plays a single line: in a chord the highest note, and
    a note cut short where the next one starts."""
    out: list[tuple[float, float, int]] = []
    for start, end, pitch in sorted(notes, key=lambda note: (note[0], -note[2])):
        if out and start < out[-1][1]:
            first, _, held = out[-1]
            if start - first < 0.02:
                continue  # the rest of a chord, under its top note
            out[-1] = (first, start, held)
        out.append((start, end, pitch))
    return [note for note in out if note[1] - note[0] > 0.02]


def _smooth(values: np.ndarray, frames: int) -> np.ndarray:
    kernel = np.hanning(frames + 2)[1:-1]
    padded = np.pad(values, frames, mode="edge")
    return np.convolve(padded, kernel / kernel.sum(), mode="same")[frames:-frames]


def _phrases(notes: list[tuple[float, float, int]]) -> np.ndarray:
    """For each note, how near the middle of its phrase it is: 0 at the ends, 1 in the middle."""
    shape = np.full(len(notes), 0.5)
    first = 0
    while first < len(notes):
        last = first
        while last + 1 < len(notes) and notes[last + 1][0] - notes[last][1] < _PHRASE_GAP:
            last += 1
        count = last - first + 1
        if count > 2:
            places = (np.arange(count) + 0.5) / count
            shape[first:last + 1] = np.sin(np.pi * places) ** 1.2
        first = last + 1
    return shape


def controls(notes: list[tuple[float, float, int]],
             seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For (start s, end s, MIDI pitch) notes, bowed as a player would, frame by frame: how
    high the violin is (Hz), the model's loudness input (dB) and the gain for its sound (dB).
    Nothing before 0 s is played."""
    notes = _line([(max(0.0, start), end, pitch) for start, end, pitch in notes if end > 0])
    if not notes:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    rng = np.random.default_rng(seed)
    count = int((notes[-1][1] + _TAIL) * FRAME_RATE) + 1
    times = np.arange(count) / FRAME_RATE
    pitch, loudness, gain = np.full(count, float(notes[0][2])), np.full(count, _BOWED), np.full(count, _HUSHED)
    middle = float(np.median([note[2] for note in notes]))
    phrase = _phrases(notes)
    for index, (start, end, midi) in enumerate(notes):
        first = int(round(start * FRAME_RATE))
        last = min(count, max(first + 2, int(round(end * FRAME_RATE))))
        following = notes[index + 1] if index + 1 < len(notes) else None
        pitch[first:] = midi  # until the next note, or the end of this one's ring in a rest
        length = end - start
        before = start - notes[index - 1][1] if index else float("inf")
        after = following[0] - end if following else float("inf")
        louder = (_PHRASE * (phrase[index] - 0.5) + _PITCH_TILT * (midi - middle)
                  + _HELD_LOUDER * (min(1.0, length / 1.2) - 0.5) + rng.normal(0, 0.6))
        joined = before < _LEGATO_GAP
        attack = _ATTACK[0] if joined else _ATTACK[1]
        into = times[first:last] - start
        bite = np.exp(-into / _BITE[1]) * (into > attack / 2)
        bowed = _BOWED + _BRIGHTER * louder
        taken = bowed - 6.0  # where the input starts, as the bow takes the string
        heard = taken + (bowed - taken) * (1 - np.exp(-3 * into / attack)) + _BITE[0] * bite
        sound = louder + _BITE[0] * bite
        if not joined:  # out of silence
            sound = sound - 60 * np.exp(-5 * into / attack)
        if length > 0.5:
            through = into / length
            sound += _SWELL[0] * np.sin(np.pi * np.clip(through / 0.85, 0, 1))
            sound -= _SWELL[1] * np.clip((through - 0.75) / 0.25, 0, 1)
        if after < _LEGATO_GAP:  # change of bow into the next note
            (into_dip, sound_dip), width = _BOW_CHANGE[1 if following[2] == midi else 0], _BOW_CHANGE[2]
            towards = np.clip((into - (length - width)) / width, 0, 1) ** 1.5
            heard -= into_dip * towards
            sound -= sound_dip * towards
        loudness[first:last], gain[first:last] = heard[: last - first], sound[: last - first]
        if after >= _LEGATO_GAP:  # the string rings off into the rest, still bowed evenly
            ring = _RING[1] if length > 0.25 else _RING[0]
            stop = min(count, last + int(2 * ring * FRAME_RATE))
            if following:
                stop = min(stop, int(round(following[0] * FRAME_RATE)))
            fade = (np.arange(last, stop) - last) / FRAME_RATE
            loudness[last:stop] = heard[last - first - 1]
            gain[last:stop] = sound[last - first - 1] - 30 * fade / ring
            if stop > last:  # and stays quiet until the next note
                gain[stop:int(round(following[0] * FRAME_RATE)) if following else count] = _HUSHED
            if following:  # the left hand is ready on the next note before the bow is
                pitch[stop:] = following[2]
    loudness = _smooth(loudness, 3)
    gain = _smooth(gain, 3)
    pitch = _smooth(pitch, _GLIDE)
    drift = _smooth(rng.normal(0, 1, count), 60)
    vibrato = np.zeros(count)
    rate = _VIBRATO_RATE + rng.normal(0, 0.15)
    for start, end, _ in notes:
        length = end - start
        if length < _VIBRATO_SHORTEST:
            continue
        first, last = int(round(start * FRAME_RATE)), min(count, int(round(end * FRAME_RATE)))
        into = times[first:last] - start
        grown = np.clip((into - min(_VIBRATO_DELAY, length / 4)) / 0.3, 0, 1) ** 1.5
        depth = _VIBRATO_DEPTH[0] + (_VIBRATO_DEPTH[1] - _VIBRATO_DEPTH[0]) * min(1.0, (length - 0.22) / 1.0)
        speed = rate * (1 + 0.04 * drift[first:last]) * (1 + 0.04 * grown)
        swing = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.cumsum(speed) / FRAME_RATE
        vibrato[first:last] = depth * grown * np.sin(swing)
    pitch = pitch + vibrato + _DRIFT * drift
    return 440.0 * 2 ** ((pitch - 69) / 12), loudness, gain


def render(notes: list[tuple[float, float, int]], seed: int = 0) -> np.ndarray:
    """The notes played on the violin, at SAMPLE_RATE. Needs the downloaded weights (`fetch`)."""
    f0_hz, loudness, gain = controls(notes, seed)
    if not len(f0_hz):
        return np.zeros(int(0.5 * SAMPLE_RATE), np.float32)
    return sound_of(_model(), f0_hz, loudness, gain, seed)
