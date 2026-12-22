"""The violin voice: reading the model's checkpoint, the model, and how the notes are bowed."""

import struct
import urllib.error

import numpy as np
import pytest

from video2sheet import cli, sound, voice

# --- A tiny TensorFlow checkpoint, written the way TensorFlow writes one ---------------------


def varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def field(number, value):
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    return varint(number << 3 | 2) + varint(len(value)) + value


def snappy(data):
    """Snappy with a literal and, where the data repeats, one copy (enough to exercise both)."""
    half = len(data) // 2
    if len(data) >= 8 and data[:half] == data[half:2 * half] and 4 <= half <= 64:
        literal = data[:half]
        copy = bytes([(half - 1) << 2 | 2]) + half.to_bytes(2, "little")
        rest = data[2 * half:]
        out = varint(len(data)) + bytes([(len(literal) - 1) << 2]) + literal + copy
        return out + (bytes([(len(rest) - 1) << 2]) + rest if rest else b"")
    return varint(len(data)) + bytes([61 << 2]) + (len(data) - 1).to_bytes(2, "little") + data


def block(entries, compress=False):
    body = b"".join(varint(0) + varint(len(key)) + varint(len(value)) + key + value for key, value in entries)
    body += struct.pack("<I", 0) + struct.pack("<I", 1)  # one restart point
    if compress:
        return snappy(body), 1
    return body, 0


def table(entries, compress=False):
    out = bytearray()

    def put(entries, compress):
        body, kind = block(entries, compress)
        handle = varint(len(out)) + varint(len(body))
        out.extend(body + bytes([kind]) + b"\0\0\0\0")
        return handle

    data = put(entries, compress)
    meta = put([], False)
    index = put([(entries[-1][0], data)], False)
    footer = meta + index
    out.extend(footer + b"\0" * (40 - len(footer)) + struct.pack("<Q", 0xDB4775248B80FB57))
    return bytes(out)


def checkpoint(tensors, extra=()):
    """(index bytes, data bytes) for named float32 arrays, plus other (name, entry) pairs."""
    data, entries = bytearray(), [(b"", field(1, 1))]  # the bundle header
    for name, array in tensors.items():
        raw = np.asarray(array, "<f4").tobytes()
        shape = b"".join(field(2, field(1, size)) for size in np.shape(array))
        entry = field(1, 1) + field(2, shape) + field(4, len(data)) + field(5, len(raw))
        entries.append((name.encode(), entry))
        data.extend(raw)
    entries.extend(extra)
    return sorted(entries), bytes(data)


def variable(name):
    return f"model/{name}/.ATTRIBUTES/VARIABLE_VALUE"


@pytest.mark.parametrize("compress", [False, True])
def test_a_checkpoint_is_read_without_tensorflow(tmp_path, compress):
    kernel = np.arange(6, dtype=np.float32).reshape(2, 3)
    entries, data = checkpoint({
        variable("decoder/dense_out/kernel"): kernel,
        variable("processor_group/reverb/ir"): np.array([0.5, -0.25], np.float32),
        "model/decoder/dense_out/kernel/.OPTIMIZER_SLOT/optimizer/m/.ATTRIBUTES/VARIABLE_VALUE": kernel,
        "optimizer/beta_1/.ATTRIBUTES/VARIABLE_VALUE": np.float32(0.9),
    }, extra=[(variable("step").encode(), field(1, 9) + field(4, 0) + field(5, 8))])  # an int64: skipped
    (tmp_path / "data").write_bytes(data)
    weights = voice.read_checkpoint(table(entries, compress), tmp_path / "data")
    assert set(weights) == {"decoder.dense_out.kernel", "processor_group.reverb.ir"}
    assert np.array_equal(weights["decoder.dense_out.kernel"], kernel)
    assert weights["processor_group.reverb.ir"].tolist() == [0.5, -0.25]
    with pytest.raises(ValueError, match="shorter"):
        (tmp_path / "data").write_bytes(data[:10])
        voice.read_checkpoint(table(entries, compress), tmp_path / "data")


def serve(files):
    class Response:
        def __init__(self, data):
            self.data, self.at = data, 0

        def read(self, size):
            chunk = self.data[self.at:self.at + size]
            self.at += size
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def opener(url, timeout):
        if url not in files:
            raise urllib.error.URLError("no route to host")
        return Response(files[url])

    return opener


def test_the_violin_is_downloaded_once_and_only_its_sound_is_kept(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(voice, "_NEEDED", {"decoder.dense_out.kernel": (2, 3)})
    kernel = np.ones((2, 3), np.float32)
    entries, data = checkpoint({
        variable("decoder/dense_out/kernel"): kernel,
        "model/decoder/dense_out/kernel/.OPTIMIZER_SLOT/optimizer/v/.ATTRIBUTES/VARIABLE_VALUE": kernel,
    })
    files = {"https://x/ckpt.index": table(entries, True), "https://x/ckpt.data-00000-of-00001": data}
    assert not voice.available()
    path = voice.fetch("https://x/ckpt", opener=serve(files))
    assert voice.available() and path == voice.weights_path()
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # nothing left over
    with np.load(path) as kept:
        assert kept.files == ["decoder.dense_out.kernel"]

    # the command says where it is, and does not download it again
    monkeypatch.setattr(voice, "fetch", lambda: pytest.fail("downloaded again"))
    assert cli.main(["get-violin"]) == 0
    assert "already here" in capsys.readouterr().out


def test_a_failed_or_wrong_download_says_what_to_do_and_leaves_nothing(monkeypatch):
    with pytest.raises(RuntimeError, match=r"Could not download the violin sound.*get-violin` again"):
        voice.fetch("https://x/ckpt", opener=serve({}))
    entries, data = checkpoint({variable("something/else"): np.zeros(2, np.float32)})
    files = {"https://x/ckpt.index": table(entries), "https://x/ckpt.data-00000-of-00001": data}
    with pytest.raises(RuntimeError, match="not the one expected"):
        voice.fetch("https://x/ckpt", opener=serve(files))
    files["https://x/ckpt.index"] = b"not a checkpoint at all" * 3
    with pytest.raises(RuntimeError, match="could not be read"):
        voice.fetch("https://x/ckpt", opener=serve(files))
    assert not voice.available() and not any(voice.weights_path().parent.iterdir())


def test_the_command_downloads_the_violin(monkeypatch, capsys):
    monkeypatch.setattr(voice, "fetch", lambda: voice.weights_path())
    assert cli.main(["get-violin"]) == 0
    assert "58 MB" in capsys.readouterr().out
    monkeypatch.setattr(voice, "fetch", lambda: (_ for _ in ()).throw(RuntimeError("Could not download it.")))
    assert cli.main(["get-violin"]) == 1
    assert "Could not download it." in capsys.readouterr().err


# --- The model ------------------------------------------------------------------------------


def tiny_model(width=8, memory=4, seed=0):
    """Weights shaped like the violin model's, only narrower."""
    rng = np.random.default_rng(seed)
    weights = {}
    for stack, inputs in (("input_stacks.0", 1), ("input_stacks.1", 1), ("out_stack", 2 * width + memory)):
        for layer in range(3):
            prefix = f"decoder.{stack}.layer_with_weights-{layer}"
            weights[f"{prefix}.layer_with_weights-0.kernel"] = rng.normal(0, 0.5, (inputs if layer == 0 else width,
                                                                                   width))
            weights[f"{prefix}.layer_with_weights-0.bias"] = rng.normal(0, 0.1, width)
            weights[f"{prefix}.layer_with_weights-1.gamma"] = np.ones(width)
            weights[f"{prefix}.layer_with_weights-1.beta"] = np.zeros(width)
    weights["decoder.rnn.rnn.cell.kernel"] = rng.normal(0, 0.5, (2 * width, 3 * memory))
    weights["decoder.rnn.rnn.cell.recurrent_kernel"] = rng.normal(0, 0.5, (memory, 3 * memory))
    weights["decoder.rnn.rnn.cell.bias"] = rng.normal(0, 0.1, (2, 3 * memory))
    weights["decoder.dense_out.kernel"] = rng.normal(0, 0.5, (width, 126))
    weights["decoder.dense_out.bias"] = np.zeros(126)
    weights["processor_group.reverb.ir"] = rng.normal(0, 0.01, 200)
    return {name: np.asarray(value, np.float32) for name, value in weights.items()}


def test_the_model_reads_long_pieces_a_chunk_at_a_time_without_losing_its_place(monkeypatch):
    weights = tiny_model()
    frames = 50
    f0 = np.linspace(300, 600, frames)
    loudness = np.linspace(-60, -24, frames)
    whole = voice.decode(weights, f0, loudness)
    monkeypatch.setattr(voice, "_CHUNK", 7)
    pieces = voice.decode(weights, f0, loudness)
    for a, b in zip(whole, pieces, strict=True):
        assert np.allclose(a, b, atol=1e-6)
    amplitude, shares, bands = whole
    assert amplitude.shape == (frames,) and shares.shape == (frames, 60) and bands.shape == (frames, 65)
    assert (amplitude > 0).all() and (amplitude < 2.0 + 1e-6).all()

    samples = voice.sound_of(weights, f0, loudness, gain_db=np.zeros(frames))
    assert samples.dtype == np.float32 and len(samples) == frames * voice.SAMPLE_RATE // voice.FRAME_RATE
    assert np.isfinite(samples).all() and np.abs(samples).max() > 0


def test_the_harmonics_sound_at_the_pitch_and_none_above_what_can_be_heard():
    frames = 250
    rate = voice.SAMPLE_RATE

    def loudest(f0, number):
        shares = np.zeros((frames, 60))
        shares[:, number - 1] = 1.0
        samples = voice._harmonic(np.full(frames, f0), np.ones(frames), shares)
        spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
        return np.fft.rfftfreq(len(samples), 1 / rate)[np.argmax(spectrum)], np.abs(samples).max()

    frequency, _ = loudest(440.0, 1)
    assert frequency == pytest.approx(440, rel=0.01)
    frequency, _ = loudest(440.0, 3)
    assert frequency == pytest.approx(1320, rel=0.01)
    _, level = loudest(3000.0, 3)  # 9 kHz cannot be played at 16 kHz
    assert level == 0


def test_the_harmonics_are_balanced_as_a_real_violin_has_them():
    """Low notes get more fundamental (the model's are thin), fading out by C5; the middle
    harmonics a little more, the upper ones a little less, at every pitch."""
    pitches = np.array([60.0, 66.0, 69.0, 72.0, 84.0])
    gains = 20 * np.log10(voice._body(440 * 2 ** ((pitches - 69) / 12)))
    boost = voice._FUNDAMENTAL[0]
    assert gains[:, 0] == pytest.approx([boost, boost, boost / 2, 0, 0], abs=0.01)
    assert gains[:, 4] == pytest.approx(4.0) and gains[:, 9] == pytest.approx(-4.0)
    assert gains[:, 1] == pytest.approx(0.0) and gains[:, 20] == pytest.approx(0.0)
    assert gains.shape == (5, 60)


# --- How the notes are bowed ----------------------------------------------------------------


def test_notes_are_bowed_as_a_player_would():
    notes = [(0.0, 1.0, 69), (1.0, 1.5, 69), (2.5, 4.0, 76)]
    f0, loudness, gain = voice.controls(notes, seed=1)
    frames = lambda a, b: slice(int(a * voice.FRAME_RATE), int(b * voice.FRAME_RATE))  # noqa: E731
    semitones = 12 * np.log2(f0 / 440.0) + 69

    # each note at its pitch, the pitch held through the rest, vibrato only after a moment
    assert np.median(semitones[frames(0.2, 0.9)]) == pytest.approx(69, abs=0.1)
    assert np.median(semitones[frames(2.7, 3.9)]) == pytest.approx(76, abs=0.1)
    assert np.ptp(semitones[frames(0.02, 0.1)]) < 0.15
    assert 0.2 < np.ptp(semitones[frames(0.5, 0.9)]) < 0.7
    assert np.median(semitones[frames(2.0, 2.4)]) == pytest.approx(76, abs=0.1)

    # the model is bowed in the band where it sounds steady, in the rest too: silence there upsets
    # it, and the notes after it lose their fundamental. The gain makes the rest silent.
    assert (np.abs(loudness[frames(0.15, 0.85)] - voice._BOWED) < 3.5).all()
    assert (np.abs(loudness[1:] - voice._BOWED) < 12).all()
    assert (gain[frames(2.1, 2.45)] < -40).all() and gain[0] < -40
    assert gain[frames(2.6, 2.7)].min() > -10  # and the next note speaks at once

    # the same pitch again: a clear new stroke of the bow
    assert gain[frames(0.95, 1.02)].min() < gain[frames(0.5, 0.8)].mean() - 10
    # the long note swells, and the last note rings off before the room fades
    assert gain[frames(3.0, 3.4)].mean() > gain[frames(2.6, 2.7)].mean()
    assert gain[frames(4.25, 4.3)].mean() < gain[frames(3.5, 3.8)].mean() - 25
    assert len(f0) == int((4.0 + voice._TAIL) * voice.FRAME_RATE) + 1


def test_a_violin_plays_one_line_at_a_time():
    assert voice._line([(0.0, 1.0, 60), (0.0, 1.0, 67), (0.5, 1.5, 64), (2.0, 2.01, 70)]) == [
        (0.0, 0.5, 67), (0.5, 1.5, 64)]
    assert voice.controls([]) [0].size == 0


# --- Played back ----------------------------------------------------------------------------


def test_a_violin_part_is_played_on_the_violin_once_it_is_downloaded(monkeypatch, capsys):
    notes = [(0.0, 1.0, 69)]
    samples, rate = sound.play(notes, "violin")  # nothing downloaded: the plain tone
    assert rate == sound.SAMPLE_RATE

    tone = np.sin(2 * np.pi * 440 * np.arange(voice.SAMPLE_RATE) / voice.SAMPLE_RATE).astype(np.float32) * 0.1
    monkeypatch.setattr(voice, "available", lambda: True)
    monkeypatch.setattr(voice, "render", lambda notes: tone)
    samples, rate = sound.play(notes, "violin")
    assert rate == voice.SAMPLE_RATE and np.max(np.abs(samples)) == pytest.approx(0.8)
    assert sound.play(notes, "piano")[1] == sound.SAMPLE_RATE  # piano keeps its own sound

    def broken(notes):
        raise ValueError("bad weights")

    monkeypatch.setattr(voice, "render", broken)
    assert sound.play(notes, "violin")[1] == sound.SAMPLE_RATE
    assert "get-violin` again" in capsys.readouterr().err
