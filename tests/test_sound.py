"""The written score played back as sound."""

import numpy as np
import pytest
import soundfile

from video2sheet import sound
from video2sheet.sound import SAMPLE_RATE


def loudest_frequency(samples):
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)[np.argmax(spectrum)]


@pytest.mark.parametrize("instrument", ["violin", "piano"])
def test_each_note_sounds_at_its_pitch_and_time(instrument):
    samples = sound.synthesize([(0.5, 1.5, 69), (1.5, 2.5, 76)], instrument)
    assert samples.dtype == np.float32
    assert len(samples) / SAMPLE_RATE == pytest.approx(2.5 + 0.06 + 0.5, abs=0.01)  # ends after its last note
    assert np.max(np.abs(samples)) == pytest.approx(0.8)
    assert np.max(np.abs(samples[: int(0.5 * SAMPLE_RATE)])) == 0  # quiet before the first note
    first, second = samples[int(0.6 * SAMPLE_RATE) : int(1.4 * SAMPLE_RATE)], samples[int(1.6 * SAMPLE_RATE) :
                                                                                       int(2.4 * SAMPLE_RATE)]
    assert loudest_frequency(first) == pytest.approx(440, rel=0.02)
    assert loudest_frequency(second) == pytest.approx(659.3, rel=0.02)


def test_a_struck_note_dies_away_and_a_bowed_one_holds():
    def held(instrument):
        samples = sound.synthesize([(0.0, 2.0, 60)], instrument)
        early, late = samples[int(0.2 * SAMPLE_RATE) : int(0.4 * SAMPLE_RATE)], samples[int(1.6 * SAMPLE_RATE) :
                                                                                        int(1.8 * SAMPLE_RATE)]
        return np.sqrt(np.mean(late**2) / np.mean(early**2))

    assert held("piano") < 0.3
    assert held("violin") > 0.8


def test_nothing_to_play_is_a_moment_of_quiet():
    samples = sound.synthesize([])
    assert len(samples) > 0 and not np.any(samples)


def test_written_as_mp3_or_as_wav_without_ffmpeg(tmp_path, monkeypatch):
    samples = sound.synthesize([(0.0, 1.0, 69)])
    if sound.shutil.which("ffmpeg"):
        mp3 = sound.write(samples, tmp_path / "score.mp3")
        assert mp3.name == "score.mp3" and mp3.stat().st_size > 1000
    monkeypatch.setattr(sound.shutil, "which", lambda name: None)
    wav = sound.write(samples, tmp_path / "score.mp3")
    assert wav.name == "score.wav"
    back, rate = soundfile.read(wav)
    assert rate == SAMPLE_RATE and len(back) == len(samples)
    assert loudest_frequency(back[: SAMPLE_RATE // 2]) == pytest.approx(440, rel=0.02)


def test_a_small_copy_of_the_recording_is_kept_to_hear_beside_the_score(tmp_path, monkeypatch):
    """A stereo recording becomes a small mono MP3 of the same length; nothing is left behind
    where ffmpeg is missing or cannot read the file."""
    seconds = 3.0
    t = np.arange(int(seconds * 44100)) / 44100
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)], axis=1) * 0.3
    soundfile.write(str(tmp_path / "audio.wav"), stereo, 44100)
    if sound.shutil.which("ffmpeg"):
        import librosa

        copy = sound.listening_copy(tmp_path / "audio.wav", tmp_path / "original.mp3")
        assert copy == tmp_path / "original.mp3"
        assert copy.stat().st_size < (tmp_path / "audio.wav").stat().st_size / 10
        back, rate = librosa.load(str(copy), sr=None, mono=False)
        assert back.ndim == 1 and abs(len(back) / rate - seconds) < 0.1
        (tmp_path / "notes.txt").write_text("not a recording")
        assert sound.listening_copy(tmp_path / "notes.txt", tmp_path / "bad.mp3") is None
        assert sorted(p.name for p in tmp_path.iterdir()) == ["audio.wav", "notes.txt", "original.mp3"]
    monkeypatch.setattr(sound.shutil, "which", lambda name: None)
    assert sound.listening_copy(tmp_path / "audio.wav", tmp_path / "other.mp3") is None
    assert not (tmp_path / "other.mp3").exists()
