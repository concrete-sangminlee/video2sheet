"""The whole job in one call: audio in, sheet music files out."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio as audio_module
from . import notation, render, sound
from .harmony import Key, estimate_keys, parse_key
from .notes import Note, load_notes, save_notes, summarize_notes, write_midi
from .rhythm import METERS, Meter, attacks, estimate_meters
from .transcribe import options_for, transcribe

READINGS = 5  # how many readings of the rhythm are considered
OTHERS = 5  # how many other ways to place the beats and bar lines are offered


@dataclass
class Choices:
    """What to override. Anything left as None is worked out from the music."""

    title: str | None = None
    model: str = "auto"
    start: float | None = None
    end: float | None = None
    key: str | None = None
    time_signature: str | None = None
    bpm: float | None = None
    finest: str = "16th"
    triplets: bool = True
    arrangement: str = "piano"  # "piano", "melody" or "violin"
    split_pitch: int | None = None
    voices: int = 2
    cookies_from_browser: str | None = None
    cookies: str | None = None
    max_minutes: float = audio_module.MAX_MINUTES
    reading: int = 0  # which reading of the rhythm to write: 0 is the best, 1 the next...
    move: int = 0  # then move every bar line this many beats later (earlier if negative)
    # then, for each (seconds, beats) in turn, move the bar line at that time and every later one
    # that many beats later (earlier if negative), where a held note put them out of step
    realign: list[tuple[float, int]] = field(default_factory=list)


@dataclass
class Analysis:
    meters: list[Meter]
    keys: list[tuple[Key, float]]


@dataclass
class Result:
    directory: Path
    files: dict[str, Path]
    pages: list[Path]
    summary: dict = field(default_factory=dict)


def analyze(notes: list[Note], time_signature: str | None = None, bpm: float | None = None) -> Analysis:
    """Rank the possible meters and keys for these notes."""
    wanted = time_signature
    search = time_signature
    if time_signature and time_signature not in ("2/4", "3/4", "4/4", "6/8", "9/8", "12/8", "2/2"):
        if time_signature not in METERS:
            raise ValueError(f"The time signature {time_signature} is not supported. Use one of: {', '.join(METERS)}.")
        per_bar, _, compound = METERS[time_signature]
        search = {2: "2/4", 3: "3/4", 4: "4/4", 5: "5/4", 6: "6/4"}[per_bar] if not compound else time_signature
    meters = estimate_meters(notes, bpm_hint=bpm, time_signature=search)
    if wanted and wanted != search:
        meters = [m.written_as(wanted) for m in meters]
    return Analysis(meters=meters, keys=estimate_keys(notes))


def export(
    score: notation.WrittenScore, directory: Path, title: str, subtitle: str, check=lambda: None
) -> tuple[dict[str, Path], list[Path]]:
    """Write MusicXML, MIDI, the score played as sound, PDF, a web page and page images for a score.

    Next to the sound, `sound.bars_file` keeps when each written bar starts in it and in the
    recording, for the web page to follow the score while either plays. `check` is called
    between the steps and may raise to stop."""
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "musicxml": score.write_musicxml(directory / "score.musicxml"),
        "midi": score.write_midi(directory / "score.mid"),
        "audio": score.write_audio(directory / "score.mp3"),
    }
    sound.bars_file(files["audio"]).write_text(
        json.dumps({
            "bar_starts_s": [round(start, 3) for start in score.bar_times()],
            "recording_s": [round(max(0.0, at), 3) for _, at in score.bar_starts()],
        }),
        encoding="utf-8",
    )
    check()
    svgs = render.render_svg(files["musicxml"], title=title, subtitle=subtitle)
    pages = render.write_pages(svgs, directory / "pages")
    files["pdf"] = render.write_pdf(svgs, directory / "score.pdf")
    check()
    phone = render.render_svg(files["musicxml"], phone=True)
    files["html"] = render.write_html(svgs, directory / "score.html", title, phone)
    return files, pages


def model_for(choices: Choices) -> str:
    """The note model to use: a violin part is usually heard among other instruments, which
    the piano model would hear as piano, so "auto" means the general model there."""
    if choices.model == "auto" and choices.arrangement == "violin":
        return "general"
    return choices.model


DAMAGED = "The recording is damaged or breaks off, so part of the music may be missing."


def hear(audio_path: Path, directory: Path, model: str, options, start: float | None = None,
         end: float | None = None, damaged=lambda: None) -> tuple[list[Note], str]:
    """The notes of a recording. One that breaks off or is damaged is mended by ffmpeg as far as it
    goes, and `damaged` is called."""
    import soundfile
    from librosa.util.exceptions import ParameterError

    try:
        try:
            return transcribe(audio_path, model, options, start=start, end=end)
        except soundfile.SoundFileError:
            mended = audio_module.decoded(audio_path, directory)
            if mended is not None:
                damaged()
                return transcribe(mended, model, options, start=start, end=end)
    except (ParameterError, soundfile.SoundFileError):  # samples that are not numbers, or no sense at all
        pass
    raise audio_module.AudioError("This recording is damaged and cannot be read. Save it again as MP3.")


def run(source: str, directory: Path, choices: Choices | None = None, log=lambda message: None,
        check=lambda: None) -> Result:
    """Transcribe a video link or audio file into sheet music, without any AI review."""
    choices = choices if choices is not None else Choices()
    directory.mkdir(parents=True, exist_ok=True)
    log("Getting the audio...")
    audio_path, info = audio_module.get_audio(
        source, directory, choices.cookies_from_browser, choices.cookies, choices.max_minutes,
        choices.start, choices.end, check
    )
    title = choices.title or info.title
    log(f'Listening to "{title}" ({info.duration / 60:.1f} min)...')
    broken: list[str] = []
    notes, model = hear(audio_path, directory, model_for(choices), options_for(choices.arrangement),
                        choices.start, choices.end, lambda: broken.append(DAMAGED))
    for warning in broken:
        log(warning)
    if len(notes) < 8:
        raise audio_module.AudioError(
            "Almost no notes were found in this audio. It may be silent, speech, or percussion only."
        )
    save_notes(notes, directory / "notes.json")
    write_midi(notes, directory / "performance.mid")

    log(f"Found {len(notes)} notes with the {model} model. Working out the beat and key...")
    heard = {"title": title, "uploader": info.uploader, "source": info.url, "model": model,
             "damaged": bool(broken)}
    return _write(notes, heard, directory, choices, log, check)


def rewrite(previous: Path, directory: Path, choices: Choices, log=lambda message: None,
            check=lambda: None) -> Result:
    """Write the score of an earlier `run` again from the notes it heard, with other choices
    (another reading of the rhythm, a key, a time signature): nothing is downloaded or
    listened to again, so it takes seconds."""
    try:
        summary = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
        notes = load_notes(previous / "notes.json")
    except (OSError, ValueError) as error:
        raise ValueError("The notes of that score are gone; make it again from the start.") from error
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("notes.json", "performance.mid"):
        if (previous / name).is_file() and previous.resolve() != directory.resolve():
            shutil.copyfile(previous / name, directory / name)
    heard = {key: summary.get(key) for key in ("title", "uploader", "source", "model", "damaged")}
    if choices.title:
        heard["title"] = choices.title
    log(f"Writing the score again from the {len(notes)} notes heard before...")
    return _write(notes, heard, directory, choices, log, check)


def other_readings(readings: list[Meter], reading: int, move: int, first_note: float) -> list[dict]:
    """Other ways to place the beats and bar lines than reading `reading` moved by `move` beats,
    most likely first, each with what would change on the page ("Bar lines one beat later"):
    the next two readings, the same beats with the bar lines moved, then the rest."""
    shown = readings[reading].moved(move)
    ranked = [(index, 0) for index in range(len(readings)) if index != reading]
    moved_lines = [(reading, (move + step) % shown.beats_per_bar) for step in range(1, shown.beats_per_bar)]
    candidates = ranked[:2] + moved_lines + ranked[2:]
    others: list[dict] = []
    for index, moved in candidates:
        other = readings[index].moved(moved)
        label = other.compared_with(shown)
        if label in [o["label"] for o in others] or label.startswith("The same bar lines"):
            continue
        others.append({"reading": index, "move": moved, "label": label, **other.summary(first_note)})
    return others[:OTHERS]


def _write(notes: list[Note], heard: dict, directory: Path, choices: Choices, log, check) -> Result:
    """Rank the readings of the rhythm, and write and engrave the score with the chosen one."""
    analysis = analyze(notes, choices.time_signature, choices.bpm)
    readings = analysis.meters[:READINGS]
    if not 0 <= choices.reading < len(readings):
        raise ValueError(f"There are only {len(readings)} readings of the rhythm to choose from.")
    meter = readings[choices.reading].moved(choices.move)
    if choices.realign:
        struck = np.array([a.time for a in attacks(notes)])
        for at, beats in choices.realign:
            meter = meter.realigned(float(at), int(beats), struck)
    key = parse_key(choices.key) if choices.key else analysis.keys[0][0]

    log(f"Writing the score: {meter.time_signature}, {key.name}, {meter.bpm:.0f} beats per minute...")
    title, uploader = heard["title"], heard.get("uploader")
    subtitle = f"{uploader} · transcribed by video2sheet" if uploader else "Transcribed by video2sheet"
    options = notation.ScoreOptions(
        title=title,
        composer=subtitle,
        finest=choices.finest,
        triplets=choices.triplets,
        arrangement=choices.arrangement,
        split_pitch=choices.split_pitch,
        voices=choices.voices,
    )
    score = notation.build_score(notes, meter, key, options)
    check()
    files, pages = export(score, directory, title, subtitle, check)
    files["notes"] = directory / "notes.json"
    files["performance_midi"] = directory / "performance.mid"

    summary = {
        **heard,
        "notes": summarize_notes(notes),
        "meter": {
            "reading": choices.reading,
            "move": choices.move,
            "realign": [[round(float(at), 3), int(beats)] for at, beats in choices.realign],
            **meter.summary(notes[0].start),
        },
        "bar_starts_s": [[number, round(at, 3)] for number, at in score.bar_starts()],
        "other_meters": other_readings(readings, choices.reading, choices.move, notes[0].start),
        "key": key.name,
        "other_keys": [f"{k.name} ({score_:.2f})" for k, score_ in analysis.keys[1:3]],
        "score": score.stats,
        "pages": len(pages),
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    files["summary"] = directory / "summary.json"
    return Result(directory=directory, files=files, pages=pages, summary=summary)
