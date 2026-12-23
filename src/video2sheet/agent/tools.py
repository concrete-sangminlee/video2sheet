"""The tools the agent calls. They run on this computer; the agent only sees their results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from fractions import Fraction

from .. import audio as audio_module
from .. import notation, render
from ..harmony import parse_key
from ..notes import save_notes, summarize_notes, write_midi
from ..pipeline import analyze, export
from ..transcribe import options_for
from .job import Job

PAGE_WIDTH = 1000  # pixels; an A4 page is then 1414 tall, inside the size Claude reads at full detail
MAX_PAGES_PER_CALL = 2


@dataclass
class ToolResult:
    text: str
    images: list[bytes] = field(default_factory=list)  # PNG pages
    is_error: bool = False


TOOLS = [
    {
        "type": "custom",
        "name": "get_source_info",
        "description": (
            "Look up the recording the user asked for: its title, uploader, length in seconds, and for a video "
            "the start of its description and its tags. Takes no arguments, because the recording is fixed by "
            "the user. Call this first. Use what it says to choose the note model (a title such as 'piano cover' "
            "or 'solo piano' means the piano model) and to pick up hints about key, tempo or time signature "
            "that the uploader may have written down."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "type": "custom",
        "name": "transcribe",
        "description": (
            "Fetch the audio (downloading it on first use) and detect the notes in it, then rank the likely "
            "meters and keys. This is the slow step: roughly as long as the music itself with the piano model. "
            "Returns a summary of the notes (count, range, how many sound at once), up to five rhythm readings "
            "numbered from 0 (time signature, beats per minute, time of the first bar line, and how well each "
            "fits), and the most likely keys. Call it once per recording; call it again only to change the "
            "model or the excerpt. 'piano' is far more accurate on piano recordings but hears every "
            "instrument as a piano; 'general' handles any instrument but misses and invents more notes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "enum": ["auto", "piano", "general"],
                    "description": "'auto' uses the piano model when it is installed.",
                },
                "start": {
                    "type": "number",
                    "description": "Seconds into the recording to start from. Omit for the beginning.",
                },
                "end": {"type": "number", "description": "Seconds into the recording to stop at. Omit for the end."},
                "violin": {
                    "type": "boolean",
                    "description": (
                        "True when the score is a violin part: a pitch that fades or dips and is bowed again is "
                        "then heard as a new note, as a violin plays it. Default false, for a piano's ringing notes."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "type": "custom",
        "name": "find_rhythm",
        "description": (
            "Rank the rhythm readings again under a constraint, when the readings from transcribe look wrong "
            "or you know something they do not. Give a time signature to search only that meter, a tempo to "
            "search near it, or both. The tempo is that of the beat: the quarter note in 2/4, 3/4 and 4/4, the "
            "dotted quarter in 6/8, 9/8 and 12/8, the half note in 2/2, the eighth in 3/8. Replaces the "
            "numbered list of readings, so build_score indexes refer to the new list afterwards."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "time_signature": {
                    "type": "string",
                    "enum": ["2/4", "3/4", "4/4", "5/4", "6/4", "2/2", "3/2", "3/8", "6/8", "9/8", "12/8"],
                },
                "bpm": {"type": "number", "description": "Beats per minute, between 30 and 240."},
            },
            "additionalProperties": False,
        },
    },
    {
        "type": "custom",
        "name": "build_score",
        "description": (
            "Write the notes out as sheet music under one rhythm reading and engrave it. Returns figures about "
            "the result (bars, ties, share of attacks that fall on a beat, share of notes outside the key, "
            "notes moved far to fit the grid), a note-by-note listing of the opening bars, and an image of "
            "page 1. Every call replaces the current score, so build as many variants as you need to compare, "
            "then finish with the best one current. In the listing, lengths are w h q e s t (whole to "
            "thirty-second), a dot is a dotted note, (3) a triplet, ~ a tie into the next note, r a rest, and "
            "[..] a chord."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "meter": {
                    "type": "integer",
                    "description": (
                        "Number of the rhythm reading to use, from the latest list. Default 0, the best fit."
                    ),
                },
                "move_bar_lines": {
                    "type": "integer",
                    "description": (
                        "Keep the reading's beats but move every bar line this many beats later (negative: "
                        "earlier), when the strong beats of the music fall in the middle of the bars. Default 0."
                    ),
                },
                "write_as": {
                    "type": "string",
                    "enum": ["2/4", "2/2", "3/4", "3/8", "3/2"],
                    "description": (
                        "Keep the reading's beats and bar lines but write the beat as another note value: a 3/4 "
                        "reading as 3/8 (halves every note value) or 3/2 (doubles them), a 2/4 reading as 2/2. "
                        "The number of beats in a bar must stay the same; for anything else, such as 4/4 felt in "
                        "two, call find_rhythm with the time signature you want."
                    ),
                },
                "key": {
                    "type": "string",
                    "description": 'Key signature, such as "G major" or "F# minor". Default: the most likely key.',
                },
                "finest": {
                    "type": "string",
                    "enum": ["8th", "16th", "32nd"],
                    "description": (
                        "Shortest note value to write. Default 16th. Use "
                        "8th to simplify a busy score, 32nd for fast runs."
                    ),
                },
                "triplets": {
                    "type": "boolean",
                    "description": "Allow triplets where the playing calls for them. Default true.",
                },
                "arrangement": {
                    "type": "string",
                    "enum": ["piano", "melody", "violin"],
                    "description": (
                        "'piano' writes two staves; 'melody' writes only the top line on one staff; 'violin' "
                        "writes the top line on one treble staff, moved into the violin's range (G3 up)."
                    ),
                },
                "split_pitch": {
                    "type": "integer",
                    "description": (
                        "MIDI pitch (60 = middle C) below which notes go to the "
                        "left hand. Omit to let the split follow the music."
                    ),
                },
                "max_notes_per_hand": {
                    "type": "integer",
                    "description": "Largest chord to write in one hand, 1 to 6. Default 4.",
                },
                "voices": {
                    "type": "integer",
                    "enum": [1, 2],
                    "description": (
                        "2 (default) gives a note that is held while others move its own voice on the staff, so it "
                        "keeps its length. Use 1 when the result reports many bars with two voices and they look "
                        "cluttered: on recordings with pedal or reverb, ringing notes can pass for held ones."
                    ),
                },
                "min_velocity": {
                    "type": "integer",
                    "description": (
                        "Leave out notes quieter than this (1 to 127), to thin a cluttered score. Default 0."
                    ),
                },
                "transpose": {
                    "type": "integer",
                    "description": "Semitones to move every note, for example 12 for an octave up. Default 0.",
                },
                "pickup": {
                    "type": "boolean",
                    "description": (
                        "Force the opening to be written as a pickup bar (true) "
                        "or a full bar (false). Omit to decide from the music."
                    ),
                },
                "title": {
                    "type": "string",
                    "description": (
                        "Title to print. Default: the recording's title; shorten "
                        "it to the piece's name when the video title is cluttered."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "type": "custom",
        "name": "view_pages",
        "description": (
            "Look at pages of the current score as images, at most two per call. build_score already shows "
            "page 1; use this for later pages, or to list bars beyond the opening with 'bars'. Later pages "
            "are worth a look before finishing a long piece: a tempo change or a new section often shows up "
            "there as a sudden run of ties and rests."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pages": {"type": "array", "items": {"type": "integer"}, "description": "Page numbers, starting at 1."},
                "bars": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional [first, last] bar numbers to list note by note, at most 16 bars.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "type": "custom",
        "name": "finish",
        "description": (
            "Save the current score as the result (PDF, web page, MusicXML, MIDI) and end the job. Call it "
            "exactly once, when the current score is the best you could build. Say plainly what a reader of "
            "the score should know: which parts you trust, and what is probably wrong."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": (
                        "Two or three sentences for the user: what the "
                        "piece turned out to be and how the score was set."
                    ),
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "How far a musician can rely on this score as written.",
                },
                "caveats": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Specific things that are likely wrong or were left out, one per item. Empty if none."
                    ),
                },
            },
            "required": ["summary", "confidence"],
            "additionalProperties": False,
        },
    },
]

_VALUES = {
    Fraction(4): "w", Fraction(2): "h", Fraction(1): "q", Fraction(1, 2): "e", Fraction(1, 4): "s", Fraction(1, 8): "t",
}


def _length_name(length: Fraction) -> str:
    for value, letter in _VALUES.items():
        if length == value:
            return letter
        if length == value * Fraction(3, 2):
            return letter + "."
        if length == value * Fraction(2, 3):
            return letter + "(3)"
    return f"{length}q"


def _pitch_text(score: notation.WrittenScore, pitches: tuple[int, ...]) -> str:
    def spelled(pitch: int) -> str:
        letter, alter, octave = score.key.spell(pitch)
        return f"{letter}{'#' * alter}{'b' * -alter}{octave}"

    if not pitches:
        return "r"
    names = [spelled(p) for p in pitches]
    return names[0] if len(names) == 1 else "[" + " ".join(names) + "]"


def describe_bars(score: notation.WrittenScore, first: int, last: int) -> str:
    """List bars note by note, e.g. `bar 2 | RH: C5:q D5:e E5:e. F5:s E5:e | LH: [G2 D3]:h.`

    A staff with two voices in a bar lists both, upper first: `RH: r:e G4:s C5:s / r:s E4:e.~ E4:q`.
    """
    offset = 0 if score.pickup else 1
    labels = ["RH", "LH"] if len(score.bars) == 2 else ["  "]
    lines = []
    for number in range(first, last + 1):
        index = number - offset
        if not 0 <= index < len(score.bars[0]):
            continue
        parts = []
        for label, voices in zip(labels, score.voices, strict=True):
            written = [
                " ".join(
                    f"{_pitch_text(score, s.pitches)}:{_length_name(s.end - s.start)}{'~' if s.tie_to_next else ''}"
                    for s in voice[index]
                )
                for voice in voices
                if voice[index] is not None
            ]
            parts.append(f"{label}: " + " / ".join(written))
        lines.append(f"bar {number} | " + " | ".join(parts))
    return "\n".join(lines)


def _readings(job: Job) -> str:
    first_note = min(n.start for n in job.notes)
    lines = [f"  (the first note sounds at {first_note:.2f} s)"]
    for index, meter in enumerate(job.meters):
        s = meter.summary(first_note)
        lines.append(
            f"  {index}: {s['time_signature']} at {s['bpm']} beats per minute, "
            f"first bar line at {s['first_bar_line_s']} s, "
            f"fit {s['score']} (notes on grid {s.get('on_grid')}, harmony changes at bar lines {s.get('harmony')})"
        )
    return "\n".join(lines)


def _get_source_info(job: Job, arguments: dict) -> ToolResult:
    if job.info is None:
        if audio_module.is_url(job.source):
            job.info = audio_module.video_info(job.source, job.cookies_from_browser, job.cookies)
        else:
            job.audio_path, job.info = audio_module.local_audio(job.source, job.directory)
        if job.called:
            job.info = replace(job.info, title=job.called)
    info = job.info.as_dict()
    if audio_module.is_url(job.source):
        info["kind"] = "video link"
    else:
        info["kind"] = "local audio file"
        info["url"] = job.label  # the file's name; the folder it sits in stays on this computer
    return ToolResult(json.dumps(info, indent=1, ensure_ascii=False))


def _transcribe(job: Job, arguments: dict) -> ToolResult:
    start, end = arguments.get("start"), arguments.get("end")
    if start is not None and end is not None and end <= start:
        return ToolResult("end must be later than start.", is_error=True)
    if job.audio_path is None:
        job.audio_path, job.info = audio_module.get_audio(
            job.source, job.directory, job.cookies_from_browser, job.cookies, job.max_minutes, start, end
        )
    audio_module.check_length(job.info.duration, job.max_minutes, start, end)
    part = "violin" if arguments.get("violin") else "piano"
    from ..pipeline import DAMAGED, hear

    broken: list[str] = []
    notes, model = hear(job.audio_path, job.directory, arguments.get("model", "auto"), options_for(part), start, end,
                        lambda: broken.append(DAMAGED + " Say so in the caveats.\n\n"))
    if len(notes) < 8:
        return ToolResult(
            f"Only {len(notes)} notes were found. The audio may be silent, speech or percussion only; "
            "try the other model or another excerpt, or finish and say so.",
            is_error=True,
        )
    job.notes, job.model = notes, model
    job.score, job.svgs, job.settings = None, [], {}
    save_notes(notes, job.directory / "notes.json")
    write_midi(notes, job.directory / "performance.mid")
    analysis = analyze(notes)
    job.meters, job.keys = analysis.meters, analysis.keys
    keys = ", ".join(f"{key.name} ({score:.2f})" for key, score in job.keys)
    return ToolResult(
        "".join(broken) + f"Notes found with the {model} model:\n{json.dumps(summarize_notes(notes), indent=1)}\n\n"
        f"Rhythm readings, best first:\n{_readings(job)}\n\nLikely keys (fit from -1 to 1): {keys}"
    )


def _find_rhythm(job: Job, arguments: dict) -> ToolResult:
    if job.notes is None:
        return ToolResult("There are no notes yet. Call transcribe first.", is_error=True)
    bpm = arguments.get("bpm")
    if bpm is not None and not 30 <= bpm <= 240:
        return ToolResult("bpm must be between 30 and 240.", is_error=True)
    analysis = analyze(job.notes, arguments.get("time_signature"), bpm)
    job.meters = analysis.meters
    return ToolResult(f"Rhythm readings under this constraint, best first:\n{_readings(job)}")


def _build_score(job: Job, arguments: dict) -> ToolResult:
    if job.notes is None:
        return ToolResult("There are no notes yet. Call transcribe first.", is_error=True)
    if job.builds >= job.max_builds:
        return ToolResult(
            f"The limit of {job.max_builds} builds is reached. Call finish with the current score.", is_error=True
        )
    index = arguments.get("meter", 0)
    if not 0 <= index < len(job.meters):
        return ToolResult(f"There is no rhythm reading {index}; choose 0 to {len(job.meters) - 1}.", is_error=True)
    meter = job.meters[index].moved(arguments.get("move_bar_lines", 0))
    if arguments.get("write_as"):
        meter = meter.written_as(arguments["write_as"])
    key = parse_key(arguments["key"]) if arguments.get("key") else job.keys[0][0]
    title = arguments.get("title") or (job.info.title if job.info else "Untitled")
    options = notation.ScoreOptions(
        title=title,
        composer=job.subtitle,
        finest=arguments.get("finest", "16th"),
        triplets=arguments.get("triplets", True),
        arrangement=arguments.get("arrangement", "piano"),
        split_pitch=arguments.get("split_pitch"),
        max_notes_per_hand=max(1, min(6, arguments.get("max_notes_per_hand", 4))),
        voices=arguments.get("voices", 2),
        min_velocity=arguments.get("min_velocity", 0),
        transpose=arguments.get("transpose", 0),
        pickup=arguments.get("pickup"),
    )
    score = notation.build_score(job.notes, meter, key, options)
    xml = score.write_musicxml(job.directory / "draft.musicxml")
    svgs = render.render_svg(xml, title=title, subtitle=job.subtitle)
    job.score, job.svgs, job.builds = score, svgs, job.builds + 1
    job.settings = {
        **arguments,
        "title": title,
        "key": key.name,
        "time_signature": meter.time_signature,
        "bpm": round(meter.bpm, 1),
    }
    first = 0 if score.pickup else 1
    listing = describe_bars(score, first, first + 7)
    text = (
        f"Build {job.builds} of at most {job.max_builds}: "
        f"{meter.time_signature}, {key.name}, {meter.bpm:.0f} beats per minute, "
        f"{len(svgs)} page(s).\n{json.dumps(score.stats, indent=1)}\n\nOpening bars:\n{listing}\n\nPage 1 follows."
    )
    return ToolResult(text, images=[render.svg_to_png(svgs[0], PAGE_WIDTH)])


def _view_pages(job: Job, arguments: dict) -> ToolResult:
    if job.score is None:
        return ToolResult("There is no score yet. Call build_score first.", is_error=True)
    pages = arguments.get("pages") or []
    bars = arguments.get("bars") or []
    if not pages and not bars:
        return ToolResult("Give page numbers, a bar range, or both.", is_error=True)
    if len(pages) > MAX_PAGES_PER_CALL:
        return ToolResult(f"At most {MAX_PAGES_PER_CALL} pages per call; ask again for the rest.", is_error=True)
    if any(not 1 <= page <= len(job.svgs) for page in pages):
        return ToolResult(f"The score has pages 1 to {len(job.svgs)}.", is_error=True)
    text = [f"The score has {len(job.svgs)} page(s) and {job.score.stats['measures']} bars."]
    if bars:
        if len(bars) != 2 or bars[1] < bars[0] or bars[1] - bars[0] > 15:
            return ToolResult("bars must be [first, last] covering at most 16 bars.", is_error=True)
        text.append(describe_bars(job.score, bars[0], bars[1]) or "No bars in that range.")
    if pages:
        text.append("Pages shown: " + ", ".join(str(page) for page in pages))
    return ToolResult("\n".join(text), images=[render.svg_to_png(job.svgs[page - 1], PAGE_WIDTH) for page in pages])


def _finish(job: Job, arguments: dict) -> ToolResult:
    if job.score is None:
        return ToolResult("There is no score to save. Call build_score first.", is_error=True)
    if job.finished is not None:
        return ToolResult("The job is already finished. Stop here.", is_error=True)
    files, pages = export(job.score, job.directory, job.title, job.subtitle)
    (job.directory / "draft.musicxml").unlink(missing_ok=True)
    caveats = [str(c) for c in arguments.get("caveats") or []]
    job.finished = {
        "files": files,
        "pages": pages,
        "summary": arguments["summary"],
        "confidence": arguments["confidence"],
        "caveats": caveats,
    }
    return ToolResult("Saved. The job is done; reply with one short closing line and stop.")


_HANDLERS = {
    "get_source_info": _get_source_info,
    "transcribe": _transcribe,
    "find_rhythm": _find_rhythm,
    "build_score": _build_score,
    "view_pages": _view_pages,
    "finish": _finish,
}


def run_tool(job: Job, name: str, arguments: dict) -> ToolResult:
    """Run one tool call. Problems come back as an error result the agent can act on."""
    handler = _HANDLERS.get(name)
    if handler is None:
        return ToolResult(f"There is no tool named {name}.", is_error=True)
    try:
        return handler(job, arguments or {})
    except (audio_module.AudioError, ValueError, RuntimeError) as error:
        return ToolResult(str(error), is_error=True)
    except Exception as error:  # a bug here must not strand the session waiting for a result
        return ToolResult(f"The tool failed unexpectedly ({type(error).__name__}: {error}).", is_error=True)
