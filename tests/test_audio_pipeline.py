import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import synth
from pieces import BY_NAME
from video2sheet import audio, cli, render, sound
from video2sheet.audio import AudioError, is_url, local_audio, parse_time
from video2sheet.harmony import parse_key
from video2sheet.notation import ScoreOptions, build_score
from video2sheet.pipeline import DAMAGED, Choices, analyze, model_for, rewrite, run
from video2sheet.rhythm import constant_meter
from video2sheet.transcribe import transcribe, transcribe_general


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "twinkle_twinkle.wav"
    synth.render(synth.twinkle(bpm=100), path)
    return path


def test_times_and_links_are_read():
    assert parse_time("90") == 90
    assert parse_time("1:30") == 90
    assert parse_time("1:02:03") == 3723
    assert parse_time(None) is None
    for text in ("1분 30초", "1분 30", "1m30s", "1M30", "\uff11\uff1a\uff13\uff10", "90초", " 90 "):
        assert parse_time(text) == 90, text
    assert parse_time("1시간 2분") == 3720
    began = time.monotonic()
    with pytest.raises(AudioError):
        parse_time("1h" + " " * 50000 + "1x")  # must not take the time to try every way to split the spaces
    assert time.monotonic() - began < 1
    with pytest.raises(AudioError):
        parse_time("soon")
    assert is_url("https://www.youtube.com/watch?v=abc")
    assert not is_url("song.mp3")


def test_download_problems_are_explained():
    blocked = audio._explain(Exception("ERROR: [youtube] abc: Sign in to confirm you're not a bot."))
    assert "--cookies-from-browser" in str(blocked)
    assert "ffmpeg" in str(audio._explain(Exception("ERROR: ffprobe and ffmpeg not found")))
    assert "private" in str(audio._explain(Exception("ERROR: Private video"))).lower()
    assert isinstance(blocked, audio.Refused)
    assert "disk" in str(audio._explain(Exception("ERROR: [Errno 28] No space left on device")))
    silent = "ERROR: Postprocessing: WARNING: unable to obtain file audio codec with ffprobe"
    assert "no audio" in str(audio._explain(Exception(silent)))


def test_only_the_part_asked_for_counts_towards_the_limit():
    audio.check_length(7200, 15, start=600, end=900)
    for part, said in (({}, "120 minutes"), ({"start": 600}, "limit is 15"), ({"start": 90, "end": 60}, "later than"),
                       ({"start": 8000}, "2:00:00|120:00 long")):
        with pytest.raises(AudioError, match=said):
            audio.check_length(7200, 15, **part)


def test_korean_file_names_get_their_own_folders():
    assert cli._folder_name("비발디 겨울.m4a") == "비발디-겨울"
    assert cli._folder_name("My_Song (1).mp3") == "my-song-1" and cli._folder_name("--.mp3") == "score"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_recording_that_breaks_off_is_still_heard(recording, tmp_path):
    whole = tmp_path / "whole.flac"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(recording), str(whole)], check=True)
    cut = tmp_path / "10:30.flac"
    cut.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    said = []
    result = run(str(cut), tmp_path / "job", Choices(arrangement="violin"), log=said.append)
    assert DAMAGED in said and result.summary["damaged"]


def test_missing_or_unreadable_files_are_explained(tmp_path, monkeypatch):
    with pytest.raises(AudioError, match="no file"):
        local_audio(str(tmp_path / "nothing.wav"), tmp_path)
    text = tmp_path / "notes.txt"
    text.write_text("not audio")
    if shutil.which("ffmpeg"):
        with pytest.raises(AudioError, match="could not be read"):
            local_audio(str(text), tmp_path)
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    with pytest.raises(AudioError, match="ffmpeg is needed"):
        local_audio(str(text), tmp_path)


def test_general_model_hears_the_tune(recording):
    truth = synth.twinkle(bpm=100)
    notes = transcribe_general(recording)
    found = sum(any(n.pitch == t.pitch and abs(n.start - t.start) < 0.06 for n in notes) for t in truth)
    assert found / len(truth) > 0.85
    trimmed, model = transcribe(recording, "general", start=5.0, end=10.0)
    assert model == "general"
    assert trimmed and all(4.9 <= n.start <= 10.1 for n in trimmed)
    with pytest.raises(ValueError):
        transcribe(recording, "banjo")


def test_score_is_engraved(tmp_path):
    piece = BY_NAME["minuet_in_g"]
    notes = piece.perform()
    meter = constant_meter(notes, 120, "3/4", 0.6)
    score = build_score(notes, meter, parse_key("G major"), ScoreOptions(title="Minuet"))
    xml_path = score.write_musicxml(tmp_path / "s.musicxml")
    svgs = render.render_svg(xml_path, title="Minuet & Trio", subtitle="J. S. Bach")
    assert len(svgs) == 1 and "Minuet &amp; Trio" in svgs[0] and "J. S. Bach" in svgs[0]
    assert render.svg_to_png(svgs[0], width=600)[:8] == b"\x89PNG\r\n\x1a\n"
    assert render.write_pdf(svgs, tmp_path / "s.pdf").read_bytes()[:4] == b"%PDF"
    assert "<svg" in render.write_html(svgs, tmp_path / "s.html", "Minuet").read_text()


def test_bad_options_are_explained(recording, tmp_path, capsys):
    out = str(tmp_path / "out")
    for arguments, expected in [
        (["--start", "9:00"], "nothing after 9:00"),
        (["--start", "0:05", "--end", "0:02"], "end time must be later"),
        (["--bpm", "900"], "between 30 and 300"),
        (["--time", "7/8"], "Use one of: 2/4, 3/4"),
        (["--key", "H major"], "Cannot read the key"),
    ]:
        assert cli.main(["quick", str(recording), "--model", "general", "-o", out, *arguments]) == 1
        assert expected in capsys.readouterr().err


def test_the_downloader_stays_quiet():
    options = audio._options(None, None)
    assert options["quiet"] and hasattr(options["logger"], "error")
    assert "Check the address" in str(audio._explain(Exception("ERROR: Unable to download webpage: HTTP Error 404")))


def test_a_pickup_bar_is_not_numbered(tmp_path):
    from test_notation import true_meter

    piece = BY_NAME["greensleeves"]
    notes = piece.perform()
    score = build_score(notes, true_meter(piece, notes), parse_key(piece.key), ScoreOptions(title="Greensleeves"))
    page = render.render_svg(score.write_musicxml(tmp_path / "score.musicxml"), title="Greensleeves")[0]
    numbers = re.findall(r'class="mNum[^"]*">\s*<text[^>]*>\s*<tspan[^>]*>\s*<tspan[^>]*>(\d+)<', page)
    assert numbers and "0" not in numbers and "1" not in numbers  # the tempo mark sits where bar 1's number would


def test_unusual_time_signatures_reuse_the_search(recording):
    notes = BY_NAME["fur_elise"].perform(humanize=1.0)
    analysis = analyze(notes, time_signature="3/8")
    assert analysis.meters[0].time_signature == "3/8"
    assert analysis.meters[0].bpm == pytest.approx(120, rel=0.03)
    with pytest.raises(ValueError):
        analyze(notes, time_signature="7/8")


def test_whole_job_writes_every_file(recording, tmp_path):
    messages = []
    result = run(str(recording), tmp_path / "out", Choices(model="general", key="C major"), log=messages.append)
    for name in ("musicxml", "midi", "audio", "pdf", "html", "notes", "performance_midi", "summary"):
        assert result.files[name].stat().st_size > 0
    assert result.pages and all(page.exists() for page in result.pages)
    summary = json.loads(result.files["summary"].read_text())
    # The page marks the bar being played: one start time in the sound for each bar drawn.
    starts = json.loads(sound.bars_file(result.files["audio"]).read_text())["bar_starts_s"]
    drawn = result.files["html"].read_text().count('class="measure"')
    assert 2 * len(starts) == drawn == 2 * summary["score"]["measures"] and starts == sorted(starts) and starts[0] == 0
    assert summary["title"] == "Twinkle Twinkle"
    assert summary["key"] == "C major"
    assert summary["meter"]["time_signature"] in ("4/4", "2/4")
    assert summary["meter"]["bpm"] == pytest.approx(100, rel=0.05)
    assert messages


def test_a_score_is_written_again_from_its_notes_with_other_bar_lines(recording, tmp_path, monkeypatch):
    first = run(str(recording), tmp_path / "first", Choices(model="general", time_signature="4/4", bpm=100))
    others = first.summary["other_meters"]
    assert others and len({o["label"] for o in others}) == len(others)
    later = next(o for o in others if o["label"] == "Bar lines one beat later")

    def no_listening(*args, **kwargs):
        raise AssertionError("the audio must not be fetched or transcribed again")

    monkeypatch.setattr("video2sheet.pipeline.transcribe", no_listening)
    monkeypatch.setattr("video2sheet.pipeline.audio_module.get_audio", no_listening)
    choices = Choices(time_signature="4/4", bpm=100, reading=later["reading"], move=later["move"])
    again = rewrite(first.directory, tmp_path / "again", choices)
    assert again.summary["title"] == first.summary["title"] and again.files["pdf"].stat().st_size > 0
    assert again.summary["meter"]["first_bar_line_s"] == pytest.approx(later["first_bar_line_s"])
    assert again.summary["meter"]["first_bar_line_s"] != first.summary["meter"]["first_bar_line_s"]
    assert (tmp_path / "again" / "notes.json").read_text() == (tmp_path / "first" / "notes.json").read_text()
    back = next(o for o in again.summary["other_meters"] if o["label"] == "Bar lines one beat earlier")
    assert back["first_bar_line_s"] == pytest.approx(first.summary["meter"]["first_bar_line_s"], abs=0.08)
    with pytest.raises(ValueError, match="readings"):
        rewrite(first.directory, tmp_path / "bad", Choices(time_signature="4/4", bpm=100, reading=9))

    # From bar 3 on, a beat later: the bars before stay, every later one starts a beat (0.6 s) later.
    bars = dict(first.summary["bar_starts_s"])
    at = bars[3]
    realigned = rewrite(first.directory, tmp_path / "realigned", Choices(time_signature="4/4", bpm=100,
                                                                         realign=[(at, 1)]))
    assert realigned.summary["meter"]["realign"] == [[pytest.approx(at, abs=1e-3), 1]]
    moved = dict(realigned.summary["bar_starts_s"])
    assert moved[1] == pytest.approx(bars[1]) and moved[2] == pytest.approx(bars[2])
    assert moved[3] == pytest.approx(bars[3] + 0.6, abs=0.05) and moved[4] == pytest.approx(bars[4] + 0.6, abs=0.05)
    with pytest.raises(ValueError, match="make it again"):
        rewrite(tmp_path / "missing", tmp_path / "bad", Choices())


def test_command_line(recording, tmp_path, capsys):
    code = cli.main(
        ["quick", str(recording), "-o", str(tmp_path / "cli"), "--model", "general", "--time", "4/4", "--bpm", "100"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "4/4" in out and "Bar lines one beat later" in out
    assert (tmp_path / "cli" / "score.pdf").exists()
    first = json.loads((tmp_path / "cli" / "summary.json").read_text())["meter"]
    code = cli.main(["quick", str(recording), "-o", str(tmp_path / "moved"), "--model", "general", "--time", "4/4",
                     "--bpm", "100", "--move-bars", "-1"])
    assert code == 0
    moved = json.loads((tmp_path / "moved" / "summary.json").read_text())["meter"]
    assert moved["first_bar_line_s"] != first["first_bar_line_s"] and moved["move"] == -1
    assert cli.main(["quick", str(tmp_path / "missing.wav")]) == 1
    assert "no file" in capsys.readouterr().err


def test_a_violin_part_listens_for_a_violin(recording, tmp_path, monkeypatch):
    from video2sheet import pipeline
    from video2sheet.transcribe import options_for

    class Heard(Exception):
        pass

    def listen(path, model, options, **_):
        raise Heard(model, options)

    monkeypatch.setattr(pipeline, "transcribe", listen)
    with pytest.raises(Heard) as heard:
        run(str(recording), tmp_path / "out", Choices(arrangement="violin"))
    assert heard.value.args == ("general", options_for("violin"))


def test_a_violin_part_listens_with_the_general_model():
    assert model_for(Choices(arrangement="violin")) == "general"
    assert model_for(Choices(arrangement="violin", model="piano")) == "piano"  # unless asked
    assert model_for(Choices()) == "auto"
    assert model_for(Choices(arrangement="melody")) == "auto"


def test_the_instrument_is_chosen_on_the_command_line(capsys):
    parser = cli.build_parser()
    assert parser.parse_args(["quick", "a.wav"]).arrangement == "piano"
    assert parser.parse_args(["quick", "a.wav", "--violin"]).arrangement == "violin"
    assert parser.parse_args(["make", "a.wav", "--melody"]).arrangement == "melody"
    with pytest.raises(SystemExit):
        parser.parse_args(["quick", "a.wav", "--violin", "--melody"])
    assert "not allowed with" in capsys.readouterr().err
    assert parser.parse_args(["serve"]).instrument == "piano"
    assert parser.parse_args(["serve", "--instrument", "violin"]).instrument == "violin"


def test_a_held_note_is_not_split_by_a_weak_attack():
    """Vibrato and other instruments stir the onset head mid-note; only a clear attack restarts the pitch."""
    import numpy as np

    from video2sheet.transcribe import MIDI_OFFSET, N_PITCHES, TranscribeOptions, decode_notes

    def held_note(second_attack: float) -> np.ndarray:
        frames = np.full((200, N_PITCHES), 0.02)
        onsets = np.full((200, N_PITCHES), 0.05)
        frames[10:150, 69 - MIDI_OFFSET] = 0.8
        onsets[10, 69 - MIDI_OFFSET] = 0.9
        onsets[80, 69 - MIDI_OFFSET] = second_attack
        return frames, onsets

    def starts(second_attack, **options):
        events = decode_notes(*held_note(second_attack), TranscribeOptions(**options))
        return sorted(start for start, _, pitch, _ in events if pitch == 69)

    assert starts(0.65) == [10]  # a stir in the middle of the note
    assert starts(0.85) == [10, 80]  # a real second attack on the same pitch
    assert starts(0.65, reattack_threshold=None) == [10, 80]  # as before the threshold existed


def test_a_violin_note_that_dips_and_is_bowed_again_is_a_new_note():
    """A violin leaving a pitch and coming back to it: the pitch dips without falling silent,
    and the new attack is only half heard. On a violin that is a new note; a piano's fading
    note is held through such an attack."""
    import numpy as np

    from video2sheet.transcribe import MIDI_OFFSET, N_PITCHES, TranscribeOptions, decode_notes, options_for

    frames = np.full((200, N_PITCHES), 0.02)
    onsets = np.full((200, N_PITCHES), 0.05)
    a = 72 - MIDI_OFFSET
    frames[10:150, a] = 0.8
    frames[76:81, a] = 0.4  # the line went to another note for a moment
    onsets[10, a] = 0.9
    onsets[80, a] = 0.67

    def starts(options):
        return sorted(start for start, _, pitch, _ in decode_notes(frames, onsets, options) if pitch == 72)

    assert starts(options_for("violin")) == [10, 80]
    assert starts(options_for("piano")) == [10]
    assert options_for("piano") == options_for("melody") == TranscribeOptions()


def test_a_held_violin_note_is_split_only_by_a_clear_attack_under_an_accompaniment():
    """Under a piano, the piano's attacks stir the onset model on the held violin note, so a
    middling attack there is not a new note; alone, the same attack on a held note is one."""
    import numpy as np

    from video2sheet.transcribe import MIDI_OFFSET, N_PITCHES, decode_notes, options_for

    def starts(accompanied: bool, height: float) -> list[int]:
        frames = np.full((200, N_PITCHES), 0.02)
        onsets = np.full((200, N_PITCHES), 0.05)
        a = 76 - MIDI_OFFSET
        frames[10:150, a] = 0.8
        onsets[10, a] = 0.9
        onsets[80, a] = height
        if accompanied:
            frames[60:120, 60 - MIDI_OFFSET] = 0.7  # a piano chord sounding under the held note
            onsets[60, 60 - MIDI_OFFSET] = 0.9
        notes = decode_notes(frames, onsets, options_for("violin"))
        return sorted(start for start, _, pitch, _ in notes if pitch == 76)

    assert starts(accompanied=False, height=0.76) == [10, 80]
    assert starts(accompanied=True, height=0.76) == [10]
    assert starts(accompanied=True, height=0.85) == [10, 80]


def test_a_violin_note_heard_late_in_a_room_starts_at_its_faint_attack():
    """In a room a bow's soft attack under a piano chord is only half heard, and the note's
    sound grows strong a tenth of a second later. On a violin the note starts at that faint
    attack, though never inside an earlier note on the same pitch; a piano's note is left
    where its sound is."""
    import numpy as np

    from video2sheet.transcribe import MIDI_OFFSET, N_PITCHES, decode_notes, options_for

    a = 74 - MIDI_OFFSET

    def found(part: str, earlier_note: bool = False) -> list[tuple[int, float]]:
        frames = np.full((200, N_PITCHES), 0.02)
        onsets = np.full((200, N_PITCHES), 0.05)
        frames[57:69, a] = np.linspace(0.1, 0.29, 12)  # the sound builds up after a faint attack
        frames[69:150, a] = 0.6
        onsets[57, a] = 0.3
        if earlier_note:  # one that is still sounding at that attack
            frames[20:58, a] = 0.8
            onsets[20, a] = 0.9
        notes = decode_notes(frames, onsets, options_for(part))
        return sorted((start, round(amplitude, 3)) for start, _, pitch, amplitude in notes if pitch == 74)

    violin, piano = found("violin"), found("piano")
    assert [start for start, _ in piano] == [69]
    assert [start for start, _ in violin] == [57]
    assert violin[0][1] == piano[0][1]  # how sure the note is still comes from its sound
    assert [start for start, _ in found("violin", earlier_note=True)] == [20, 69]


def test_a_violin_note_bowed_again_on_the_same_pitch_is_a_new_note(monkeypatch):
    """The bow turning on a held pitch: the note model hears one long note and no attack, but
    the sound of every harmonic dips for a moment. In a room a held note's harmonics dip too,
    as vibrato moves them through the room's echo, but one at a time: that is no new note.
    Nor is a dip under a higher line, which may be another part's."""
    import numpy as np

    from video2sheet.transcribe import (
        FRAMES_PER_SECOND,
        MIDI_OFFSET,
        N_PITCHES,
        SAMPLE_RATE,
        decode_notes,
        frame_times,
        options_for,
        pitch_loudness,
    )

    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    vibrato = 440 * 2 ** (0.3 / 12 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(vibrato) / SAMPLE_RATE

    def a4(bowed_again: bool = False, one_harmonic_dips: bool = False, dip: float = 0.97) -> np.ndarray:
        audio = np.zeros_like(t)
        for h in range(1, 7):
            level = np.full_like(t, 1 / h)
            if one_harmonic_dips and h == 2:
                level *= 0.02 + 0.98 * (0.5 + 0.5 * np.cos(2 * np.pi * 5.5 * t)) ** 4
            audio += level * np.sin(h * phase)
        if bowed_again:
            audio *= 1 - dip * np.exp(-(((t - 1.0) / 0.015) ** 2))  # the bow turns at 1.0 s
        return (0.3 * audio / np.abs(audio).max()).astype(np.float32)

    n = int(len(t) * FRAMES_PER_SECOND / SAMPLE_RATE)
    times = frame_times(n + 1)[:-1]
    a = 69 - MIDI_OFFSET

    def starts(
        audio: np.ndarray, part: str = "violin", higher_line: bool = False, changes: list | None = None
    ) -> list[int]:
        frames = np.full((n, N_PITCHES), 0.02)
        onsets = np.full((n, N_PITCHES), 0.05)
        frames[10 : n - 10, a] = 0.8  # one long note, as the note model hears it
        onsets[10, a] = 0.9
        if higher_line:
            frames[60:120, 76 - MIDI_OFFSET] = 0.7
            onsets[60, 76 - MIDI_OFFSET] = 0.9
        notes = decode_notes(frames, onsets, options_for(part), pitch_loudness(audio, times), changes)
        return sorted(start for start, _, pitch, _ in notes if pitch == 69)

    changes: list = []
    bowed = starts(a4(bowed_again=True), changes=changes)
    assert len(bowed) == 2 and bowed[0] == 10
    assert abs(times[bowed[1]] - 1.0) < 0.05 and changes == []
    assert starts(a4(bowed_again=True), part="piano") == [10]
    assert starts(a4(one_harmonic_dips=True), changes=changes) == [10] and changes == []
    assert starts(a4(bowed_again=True), higher_line=True) == [10]

    # A shallower dip (about 6 dB) may be the bow or only the room: the note is not split, but
    # the change is kept on it for the score to judge by the beat.
    assert starts(a4(bowed_again=True, dip=0.6), changes=changes) == [10]
    assert len(changes) == 1 and changes[0][1] == 69 and abs(times[changes[0][0]] - 1.0) < 0.05
    changes.clear()
    assert starts(a4(bowed_again=True, dip=0.6), part="piano", changes=changes) == [10] and changes == []

    # Transcription keeps it on the note it falls in, in seconds from the start of the file.
    from video2sheet import transcribe as module

    frames = np.full((n, N_PITCHES), 0.02)
    onsets = np.full((n, N_PITCHES), 0.05)
    frames[10 : n - 10, a] = 0.8
    onsets[10, a] = 0.9
    monkeypatch.setattr(module, "load_audio", lambda path, start=None, end=None: a4(bowed_again=True, dip=0.6))
    monkeypatch.setattr(module, "run_model", lambda audio, batch_size=16: (frames, onsets))
    (note,) = module.transcribe_general(Path("violin.wav"), options_for("violin"), start=5.0)
    assert note.pitch == 69 and len(note.changes) == 1 and abs(note.changes[0] - 6.0) < 0.05
    assert note.start < note.changes[0] < note.end


def test_the_last_notes_ringing_is_not_written_as_notes():
    """The strings and the room ring on after the last bow stroke, and other pitches are heard in
    it. A soft last note that is really played is kept."""
    import numpy as np

    from video2sheet.notes import Note
    from video2sheet.transcribe import SAMPLE_RATE, _without_ringing

    t = np.arange(5 * SAMPLE_RATE) / SAMPLE_RATE
    level = np.where(t < 2.5, 0.3, 0.3 * 10 ** (-(t - 2.5) * 25 / 20))
    audio = (level * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    notes = [Note(0.5, 1.5, 71, 90), Note(1.5, 4.0, 69, 90, changes=(3.7,)), Note(3.6, 4.1, 71, 40)]
    kept = _without_ringing(notes, audio, 0.0, 18.0)
    assert [(n.start, n.changes) for n in kept] == [(0.5, ()), (1.5, ())]

    struck = audio + np.where(t > 3.6, 0.05 * np.sin(2 * np.pi * 494 * t), 0).astype(np.float32)
    assert len(_without_ringing(notes, struck, 0.0, 18.0)) == 3
    assert _without_ringing([], np.zeros(5 * SAMPLE_RATE, dtype=np.float32), 0.0, 18.0) == []


def test_a_recording_tuned_low_is_heard_in_tune(recording, tmp_path):
    """An old recording or a flat piano: 40 cents below A = 440, the notes are the same ones at
    the same times."""
    import librosa
    import soundfile as sf

    from video2sheet.transcribe import tuning

    samples, rate = librosa.load(recording, sr=None)
    slower = 2 ** (-0.4 / 12)
    low = tmp_path / "low.wav"
    sf.write(low, librosa.resample(samples, orig_sr=rate * slower, target_sr=rate), rate)
    assert tuning(librosa.load(low, sr=22050)[0]) == pytest.approx(-0.4, abs=0.08)
    truth, notes = synth.twinkle(bpm=100), transcribe_general(low)
    found = sum(any(n.pitch == t.pitch and abs(n.start - t.start / slower) < 0.07 for n in notes) for t in truth)
    assert found / len(truth) > 0.85


def test_a_quick_violin_note_that_is_clearly_attacked_is_kept():
    import numpy as np

    from video2sheet.transcribe import MIDI_OFFSET, N_PITCHES, decode_notes, options_for

    frames = np.full((100, N_PITCHES), 0.02)
    onsets = np.full((100, N_PITCHES), 0.05)
    for i, pitch in enumerate((69, 71, 73, 74)):  # sixteenths at 160 a minute: eight frames each
        frames[20 + 8 * i : 28 + 8 * i, pitch - MIDI_OFFSET] = 0.8
        onsets[20 + 8 * i, pitch - MIDI_OFFSET] = 0.9
    assert len(decode_notes(frames, onsets, options_for("violin"))) == 4


@pytest.mark.parametrize("title", [
    "Vivaldi: Violin Concerto in A minor, Op. 3 No. 6, RV 356 - I. Allegro (Suzuki Violin Book 4) - Full Performance",
    "비발디 바이올린 협주곡 가단조 작품번호 삼의 육 제일악장 알레그로 스즈키 바이올린 교본 사권 전체 연주",
    "Twinkle",
])
def test_a_long_title_stays_on_the_page(title):
    lines, size = render._title_lines(title)
    assert " ".join(lines) == title
    assert len(lines) == (1 if title == "Twinkle" else 2) and size >= 430
    assert all(render._width(line) * size <= 19000 for line in lines)
    assert render._title_lines("word " * 200)[0][1].endswith("…")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("name", ["memo.m4a", "clip.mov", "clip.webm"])
def test_a_phones_recordings_are_read(recording, tmp_path, name):
    phone = tmp_path / name
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(recording), str(phone)], check=True)
    path, info = local_audio(str(phone), tmp_path / "job")
    assert path.name == "audio.decoded.wav" and path.parent == tmp_path / "job"
    assert info.title == phone.stem.title()
    assert info.duration == pytest.approx(local_audio(str(recording), tmp_path)[1].duration, abs=0.2)
