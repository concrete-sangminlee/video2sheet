"""The whole job in one call: audio in, sheet music files out."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import audio as audio_module
from . import notation, render
from .harmony import Key, estimate_keys, parse_key
from .notes import Note, save_notes, summarize_notes, write_midi
from .rhythm import METERS, Meter, estimate_meters
from .transcribe import options_for, transcribe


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
    if time_signature and time_signature not in ("2/4", "3/4", "4/4", "6/8", "9/8", "12/8"):
        if time_signature not in METERS:
            raise ValueError(f"The time signature {time_signature} is not supported. Use one of: {', '.join(METERS)}.")
        per_bar, _, compound = METERS[time_signature]
        search = {2: "2/4", 3: "3/4", 4: "4/4", 5: "5/4", 6: "6/4"}[per_bar] if not compound else time_signature
    meters = estimate_meters(notes, bpm_hint=bpm, time_signature=search)
    if wanted and wanted != search:
        meters = [m.written_as(wanted) for m in meters]
    return Analysis(meters=meters, keys=estimate_keys(notes))


def export(
    score: notation.WrittenScore, directory: Path, title: str, subtitle: str
) -> tuple[dict[str, Path], list[Path]]:
    """Write MusicXML, MIDI, PDF, a web page and page images for a score."""
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "musicxml": score.write_musicxml(directory / "score.musicxml"),
        "midi": score.write_midi(directory / "score.mid"),
    }
    svgs = render.render_svg(files["musicxml"], title=title, subtitle=subtitle)
    pages = render.write_pages(svgs, directory / "pages")
    files["pdf"] = render.write_pdf(svgs, directory / "score.pdf")
    files["html"] = render.write_html(svgs, directory / "score.html", title)
    return files, pages


def model_for(choices: Choices) -> str:
    """The note model to use: a violin part is usually heard among other instruments, which
    the piano model would hear as piano, so "auto" means the general model there."""
    if choices.model == "auto" and choices.arrangement == "violin":
        return "general"
    return choices.model


def run(source: str, directory: Path, choices: Choices | None = None, log=lambda message: None) -> Result:
    """Transcribe a video link or audio file into sheet music, without any AI review."""
    choices = choices if choices is not None else Choices()
    directory.mkdir(parents=True, exist_ok=True)
    log("Getting the audio...")
    audio_path, info = audio_module.get_audio(
        source, directory, choices.cookies_from_browser, choices.cookies, choices.max_minutes
    )
    title = choices.title or info.title
    log(f'Listening to "{title}" ({info.duration / 60:.1f} min)...')
    notes, model = transcribe(
        audio_path, model_for(choices), options_for(choices.arrangement), start=choices.start, end=choices.end
    )
    if len(notes) < 8:
        raise audio_module.AudioError(
            "Almost no notes were found in this audio. It may be silent, speech, or percussion only."
        )
    save_notes(notes, directory / "notes.json")
    write_midi(notes, directory / "performance.mid")

    log(f"Found {len(notes)} notes with the {model} model. Working out the beat and key...")
    analysis = analyze(notes, choices.time_signature, choices.bpm)
    meter = analysis.meters[0]
    key = parse_key(choices.key) if choices.key else analysis.keys[0][0]

    log(f"Writing the score: {meter.time_signature}, {key.name}, {meter.bpm:.0f} beats per minute...")
    subtitle = f"{info.uploader} · transcribed by video2sheet" if info.uploader else "Transcribed by video2sheet"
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
    files, pages = export(score, directory, title, subtitle)
    files["notes"] = directory / "notes.json"
    files["performance_midi"] = directory / "performance.mid"

    summary = {
        "title": title,
        "source": info.url,
        "model": model,
        "notes": summarize_notes(notes),
        "meter": meter.summary(notes[0].start),
        "other_meters": [m.summary(notes[0].start) for m in analysis.meters[1:4]],
        "key": key.name,
        "other_keys": [f"{k.name} ({score_:.2f})" for k, score_ in analysis.keys[1:3]],
        "score": score.stats,
        "pages": len(pages),
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    files["summary"] = directory / "summary.json"
    return Result(directory=directory, files=files, pages=pages, summary=summary)
