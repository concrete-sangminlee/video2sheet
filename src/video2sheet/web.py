"""video2sheet serve: a web page for making sheet music, behind a password.

The page runs where it is started (your computer, or a server you rent), with that
machine's note models, ffmpeg and Claude sign-in. Nobody can start a job without the
password, which is read from an environment variable and never written anywhere.

Safety:
- the password is compared in constant time; five wrong tries from one address lock
  that address out for 15 minutes, and 30 wrong tries in an hour lock everyone out;
- a sign-in lasts 12 hours, or 30 days on a device you ask it to remember, in a cookie
  scripts cannot read and other sites cannot send; it is signed with a key made from the
  password, so changing the password signs everyone out;
- one job runs at a time, and a few more may wait;
- `make` jobs keep to their budget and to the monthly limit (spending.py);
- only the files a job made can be downloaded;
- a small copy of the recording is kept for the scores listed on the home page, to hear
  next to the score; older ones lose it;
- no script runs but the page's own, which follows the score as it plays: the
  Content-Security-Policy names it by its hash.
"""

from __future__ import annotations

import base64
import email.parser
import email.policy
import functools
import hashlib
import hmac
import html
import ipaddress
import json
import math
import mimetypes
import os
import queue
import re
import secrets
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path

PASSWORD_VARIABLE = "V2S_WEB_PASSWORD"
MIN_PASSWORD_LENGTH = 8
SESSION_SECONDS = 12 * 3600
REMEMBER_SECONDS = 30 * 24 * 3600  # "keep me signed in on this device"
LOCK_AFTER = 5  # wrong passwords from one address
LOCK_SECONDS = 15 * 60
OVERALL_LIMIT = 30  # wrong passwords from anywhere in an hour
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_WAITING = 3
RECENT = 20  # scores listed on the home page
JOB_FILE = "job.json"  # what the page shows of a job, kept in its folder so it outlives a restart
ORIGINAL = "original.mp3"  # a small copy of a job's recording, to hear next to its score
COOKIE = "v2s_session"
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".webm", ".mkv", ".mov"}
TIME_SIGNATURES = ("2/4", "3/4", "4/4", "6/8", "9/8", "12/8", "2/2", "3/8")
INSTRUMENTS = {  # what the score is written for -> label, in the order shown
    "violin": "Violin",
    "piano": "Piano",
    "melody": "Melody only",
}
DOWNLOADS = {  # file key -> label, in the order shown
    "pdf": "Sheet music (PDF)",
    "musicxml": "MusicXML (open in MuseScore, Sibelius, Dorico, Finale)",
    "midi": "MIDI of the score",
    "html": "Web page of the score",
    "audio": "The score played back",
    "original": "The recording",
    "report": "Agent's report",
    "performance_midi": "MIDI as played",
}


class Gate:
    """The password, the sign-ins it has given out, and the wrong tries.

    A sign-in is a token signed with a key made from the password and a random secret. It
    stays good when the page restarts and stops working when the password changes. Given a
    state folder, the secret and the sign-outs are kept there; otherwise in memory.
    """

    def __init__(self, password: str, clock=time.time, state: Path | None = None):
        self._digest = hashlib.sha256(password.encode("utf-8")).digest()
        self._state = state
        self._key = hmac.new(self._secret(), password.encode("utf-8"), hashlib.sha256).digest()
        self._signed_out: dict[str, float] = self._load_signed_out()
        self._failures: dict[str, list[float]] = {}
        self._all_failures: list[float] = []
        self._lock = threading.Lock()
        self._clock = clock

    # -- what is kept between restarts

    def _secret(self) -> bytes:
        if self._state is None:
            return secrets.token_bytes(32)
        path = self._state / "web-secret"
        try:
            secret = bytes.fromhex(path.read_text().strip())
            if len(secret) == 32:
                return secret
        except (OSError, ValueError):
            pass
        self._state.mkdir(parents=True, exist_ok=True)
        secret = secrets.token_bytes(32)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as file:
            file.write(secret.hex())
        return secret

    def _load_signed_out(self) -> dict[str, float]:
        if self._state is None:
            return {}
        try:
            loaded = json.loads((self._state / "web-signed-out.json").read_text())
            return {str(k): float(v) for k, v in loaded.items()}
        except (OSError, ValueError, AttributeError):
            return {}

    def _save_signed_out(self) -> None:
        if self._state is None:
            return
        self._state.mkdir(parents=True, exist_ok=True)
        path = self._state / "web-signed-out.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._signed_out))
        temporary.replace(path)

    # -- the door

    def locked(self, client: str) -> int:
        """Seconds until `client` may try again, or 0."""
        now = self._clock()
        with self._lock:
            mine = [t for t in self._failures.get(client, []) if now - t < LOCK_SECONDS]
            overall = [t for t in self._all_failures if now - t < 3600]
            waits = []
            if len(mine) >= LOCK_AFTER:
                waits.append(mine[-LOCK_AFTER] + LOCK_SECONDS - now)
            if len(overall) >= OVERALL_LIMIT:
                waits.append(overall[-OVERALL_LIMIT] + 3600 - now)
            return int(max(waits, default=0)) + (1 if waits else 0)

    def _signature(self, body: str) -> bytes:
        return hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest().encode()

    def sign_in(self, client: str, password: str, remember: bool = False) -> str | None:
        """A sign-in token for the right password; None (and one more wrong try) otherwise."""
        if self.locked(client):
            return None
        right = hmac.compare_digest(hashlib.sha256(password.encode("utf-8")).digest(), self._digest)
        now = self._clock()
        with self._lock:
            if not right:
                self._failures.setdefault(client, []).append(now)
                self._all_failures.append(now)
                return None
            self._failures.pop(client, None)
        until = int(now + (REMEMBER_SECONDS if remember else SESSION_SECONDS))
        body = f"{until}.{secrets.token_urlsafe(16)}"
        return f"{body}.{self._signature(body).decode()}"

    def _read(self, token: str | None) -> tuple[int, str] | None:
        """(expiry, id) of a token this page signed and that has not run out, else None."""
        body, _, signature = (token or "").rpartition(".")
        until, _, nonce = body.partition(".")
        if not (until.isdigit() and nonce and hmac.compare_digest(signature.encode(), self._signature(body))):
            return None
        if int(until) <= self._clock():
            return None
        return int(until), nonce

    def valid(self, token: str | None) -> bool:
        read = self._read(token)
        if read is None:
            return False
        with self._lock:
            return read[1] not in self._signed_out

    def sign_out(self, token: str | None) -> None:
        read = self._read(token)
        if read is None:
            return
        with self._lock:
            now = self._clock()
            self._signed_out = {n: until for n, until in self._signed_out.items() if until > now}
            self._signed_out[read[1]] = float(read[0])
            self._save_signed_out()


@dataclass
class WebJob:
    id: str
    kind: str  # quick, make, or again (a quick job's score written again from its notes)
    label: str  # the link, or the uploaded file's name
    source: str  # the link or file; for "again", the folder of the job written again
    directory: Path
    options: dict
    status: str = "waiting"  # waiting, running, done, stopped, failed
    log: list[str] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)
    headline: str = ""
    notes: list[str] = field(default_factory=list)  # caveats and other things to know
    others: list[dict] = field(default_factory=list)  # other placings of the beats and bar lines to offer
    error: str = ""
    created: float = field(default_factory=time.time)


def save_job(job: WebJob) -> None:
    """Write what the page shows of a job into its folder (not the audio: that is deleted)."""
    record = {
        "id": job.id, "kind": job.kind, "label": job.label, "source": job.source, "options": job.options,
        "status": job.status, "log": job.log[-200:], "headline": job.headline, "notes": job.notes,
        "others": job.others, "error": job.error, "created": job.created,
        "files": {key: path.relative_to(job.directory).as_posix() for key, path in job.files.items()
                  if path.is_relative_to(job.directory)},
    }
    job.directory.mkdir(parents=True, exist_ok=True)
    temporary = job.directory / f".{JOB_FILE}.tmp"
    temporary.write_text(json.dumps(record, default=str), encoding="utf-8")
    temporary.replace(job.directory / JOB_FILE)


def load_job(directory: Path) -> WebJob | None:
    """A job the page saved before it was stopped, or None if the folder holds none it can trust."""
    try:
        record = json.loads((directory / JOB_FILE).read_text(encoding="utf-8"))
        if record["id"] != directory.name or not re.fullmatch(r"[0-9a-f]{12}", directory.name):
            return None
        job = WebJob(
            id=record["id"], kind=record["kind"], label=record["label"], source=record["source"],
            directory=directory, options=dict(record["options"]), status=record["status"], log=list(record["log"]),
            headline=record["headline"], notes=list(record["notes"]), others=list(record["others"]),
            error=record["error"], created=float(record["created"]),
        )
        inside = directory.resolve()
        for key, name in record["files"].items():
            path = (directory / name).resolve()
            if key in DOWNLOADS and path.is_relative_to(inside) and path.is_file():
                job.files[key] = path
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if job.status in ("waiting", "running"):
        job.status = "failed"
        job.error = "The page was restarted before this score was finished. Make it again."
    return job


def keep_recording(job: WebJob) -> None:
    """Keep a small copy of the recording of a job that wrote a score, to hear one bar of it and
    then the same bar of the score. A score written again shares the copy of the one it was
    written from. Without ffmpeg, or on a full disk, the score is there without it."""
    if "audio" not in job.files:
        return
    from . import sound

    target = job.directory / ORIGINAL
    try:
        if job.kind == "again":
            earlier = Path(job.source) / ORIGINAL
            if not earlier.is_file():
                return
            target.unlink(missing_ok=True)
            try:
                os.link(earlier, target)  # the same bytes on disk, kept as long as either score keeps it
            except OSError:
                shutil.copyfile(earlier, target)
        else:
            heard = [*job.directory.glob("audio.*"), *job.directory.glob("recording.*")]
            heard = [path for path in heard if path.is_file()]
            if not heard or sound.listening_copy(max(heard, key=lambda path: path.stat().st_size), target) is None:
                return
    except OSError as error:
        print(f"Could not keep the recording of job {job.id}: {error}", file=sys.stderr)
        return
    job.files["original"] = target


def free_audio(job: WebJob) -> None:
    """Delete the downloaded or uploaded audio of a finished job: the scores and the notes heard
    stay, and writing a score again needs only the notes."""
    for path in [*job.directory.glob("audio.*"), *job.directory.glob("recording.*")]:
        path.unlink(missing_ok=True)


class Jobs:
    """Runs jobs one at a time, in the order they came in. With a folder, each job is kept in its
    own subfolder, and the jobs found there are listed again when the page starts."""

    def __init__(self, monthly_limit: float | None, workdir: Path | None = None):
        self.monthly_limit = monthly_limit
        self.workdir = workdir
        self._jobs: dict[str, WebJob] = {}
        self._queue: queue.Queue[WebJob] = queue.Queue()
        self._lock = threading.Lock()
        if workdir is not None:
            for folder in sorted(workdir.iterdir()) if workdir.is_dir() else []:
                job = load_job(folder) if (folder / JOB_FILE).is_file() else None
                if job is not None:
                    self._jobs[job.id] = job
                    if job.error.startswith("The page was restarted"):
                        self._save(job)
                        free_audio(job)
            self._forget_recordings()
        threading.Thread(target=self._work, name="video2sheet-jobs", daemon=True).start()

    def _save(self, job: WebJob) -> None:
        if self.workdir is None:
            return
        try:
            save_job(job)
        except OSError as error:  # a full disk must not stop the job itself
            print(f"Could not save job {job.id}: {error}", file=sys.stderr)

    def add(self, job: WebJob) -> None:
        with self._lock:
            if sum(j.status == "waiting" for j in self._jobs.values()) >= MAX_WAITING:
                raise ValueError("Too many jobs are waiting already. Try again when one has finished.")
            self._jobs[job.id] = job
        self._save(job)
        self._queue.put(job)

    def get(self, job_id: str) -> WebJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, count: int = RECENT) -> list[WebJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:count]

    def _forget_recordings(self) -> None:
        """Keep the recordings of the scores listed on the home page only: the scores stay."""
        with self._lock:
            listed = {j.id for j in sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:RECENT]}
            older = [j for j in self._jobs.values() if j.id not in listed and "original" in j.files]
        for job in older:
            job.files.pop("original").unlink(missing_ok=True)
            self._save(job)

    def ahead_of(self, job: WebJob) -> int:
        with self._lock:
            return sum(j.status in ("waiting", "running") and j.created < job.created for j in self._jobs.values())

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            job.status = "running"
            self._save(job)
            try:
                run_job(job, self.monthly_limit)
            except Exception as error:
                job.status = "failed"
                job.error = _explain(error)
                if job.error.startswith("Something went wrong"):
                    traceback.print_exc()
            if self.workdir is not None:
                free_audio(job)
            self._save(job)
            self._forget_recordings()


def _explain(error: BaseException) -> str:
    from . import spending
    from .agent.make import NotSignedIn, explain
    from .audio import AudioError

    if isinstance(error, (AudioError, ValueError)):
        return str(error)
    try:
        import anthropic

        api_error = isinstance(error, anthropic.AnthropicError)
    except ImportError:
        api_error = False
    if api_error or isinstance(error, (NotSignedIn, spending.LimitReached)):
        return explain(error)
    if isinstance(error, RuntimeError):
        return str(error)
    return f"Something went wrong: {type(error).__name__}: {error}"


def run_job(job: WebJob, monthly_limit: float | None) -> None:
    """Do one job; fills in its files, headline and status."""
    log = job.log.append
    options = job.options
    if job.kind in ("quick", "again"):
        from . import pipeline

        choices = pipeline.Choices(
            title=options.get("title"),
            model=options.get("model", "auto"),
            time_signature=options.get("time_signature"),
            bpm=options.get("bpm"),
            key=options.get("key"),
            arrangement=options.get("arrangement", "piano"),
            start=options.get("start"),
            end=options.get("end"),
            reading=options.get("reading", 0),
            move=options.get("move", 0),
            realign=[(float(at), int(beats)) for at, beats in options.get("realign", [])],
        )
        if job.kind == "again":
            result = pipeline.rewrite(Path(job.source), job.directory, choices, log=log)
        else:
            result = pipeline.run(job.source, job.directory, choices, log=log)
        summary = result.summary
        job.files = {k: v for k, v in result.files.items() if k in DOWNLOADS}
        keep_recording(job)
        meter = summary["meter"]
        job.label = str(summary["title"])[:100] or job.label
        job.headline = (f'{summary["score"]["measures"]} bars, {meter["time_signature"]}, '
                        f'{summary["key"]}, {meter["bpm"]:.0f} bpm, {summary["pages"]} page(s).')
        if options.get("again"):
            job.notes.append(f"Written again: {options['again']}.")
        job.notes.extend(_range_notes(summary["score"]))
        job.others = list(summary.get("other_meters", []))
        job.status = "done"
        return

    from .agent.make import ARRANGEMENT_WISHES, make

    wishes = []
    if options.get("title"):
        wishes.append(f'Print the title "{options["title"]}".')
    if options.get("model", "auto") != "auto":
        wishes.append(f"Use the {options['model']} note model.")
    if options.get("start") is not None or options.get("end") is not None:
        wishes.append(f"Transcribe only from {options.get('start') or 0:g} seconds"
                      + (f" to {options['end']:g} seconds." if options.get("end") is not None else " to the end."))
    if options.get("key"):
        wishes.append(f"The key is {options['key']}.")
    if options.get("time_signature"):
        wishes.append(f"The time signature is {options['time_signature']}.")
    if options.get("bpm"):
        wishes.append(f"The tempo is about {options['bpm']:g} beats per minute.")
    if options.get("arrangement") in ARRANGEMENT_WISHES:
        wishes.append(ARRANGEMENT_WISHES[options["arrangement"]])
    if options.get("hint"):
        wishes.append(options["hint"])
    made = make(job.source, job.directory, wishes, options["budget"], log, monthly_limit=monthly_limit)
    job.files = {k: v for k, v in made.files.items() if k in DOWNLOADS}
    keep_recording(job)
    cost = made.outcome.cost if made.outcome else None
    spent = f" Cost: ${cost:.2f} at list prices." if cost is not None else ""
    title = (made.job.settings or {}).get("title") if made.job else None
    if title:
        job.label = str(title)[:100]
    if made.finished:
        done = made.job.finished
        job.headline = f"{done['summary']} Confidence: {done['confidence']}.{spent}"
        job.notes = list(done["caveats"])
        job.status = "done"
    else:
        job.headline = f"The agent stopped early: {made.reason}.{spent}"
        if job.files:
            job.notes.append("Its last draft was saved, unreviewed.")
        job.status = "stopped" if job.files else "failed"
        job.error = "" if job.files else job.headline


def _range_notes(stats: dict) -> list[str]:
    """What was done to fit a violin part into the violin's range."""
    notes = []
    shift = stats.get("octave_shift") or 0
    if shift:
        octaves = abs(shift) // 12
        notes.append(f"Moved {'up' if shift > 0 else 'down'} {octaves} octave{'s' if octaves > 1 else ''} "
                     "to fit the violin.")
    raised = stats.get("low_notes_raised") or 0
    if raised:
        notes.append(f"{raised} note{'s' if raised > 1 else ''} below the open G string "
                     f"{'were' if raised > 1 else 'was'} raised an octave.")
    return notes


# ----------------------------------------------------------------------------- pages

# The look: a violin case's green velvet, the score's paper resting on it, and rosin amber for
# what to press and the bar being played. Text is set in TeX Gyre Schola (Century Schoolbook,
# the face engraved scores have long used for their words), music symbols are drawn from the
# score's own font (glyphs.py).
_STYLE = """
@font-face{font-family:"V2S Schola";src:url(/assets/schola-regular.woff2) format("woff2");font-display:swap}
@font-face{font-family:"V2S Schola";font-style:italic;src:url(/assets/schola-italic.woff2) format("woff2");
font-display:swap}
@font-face{font-family:"V2S Schola";font-weight:700;src:url(/assets/schola-bold.woff2) format("woff2");
font-display:swap}
:root{color-scheme:dark;--velvet:#173a31;--deep:#0f2923;--paper:#fbfaf6;--ink:#1c1f1d;--soft:#59625d;
--rosin:#d9a03c;--rosin-ink:#2a1c05;--rosin-dark:#8a5a0c;--moss:#9db5ab;--edge:rgba(28,31,29,.32);
--bad:#f3a092;--bad-ink:#a1281c}
*{box-sizing:border-box}
body{margin:0;background:var(--velvet);color:var(--paper);-webkit-text-size-adjust:100%;
font:17px/1.55 "V2S Schola","Century Schoolbook","TeX Gyre Schola",Georgia,serif}
main{max-width:42rem;margin:0 auto;padding:10px 18px 80px}
a{color:var(--rosin);text-underline-offset:.2em;text-decoration-thickness:1px}
h1{font-weight:400;font-size:2.15rem;line-height:1.12;margin:.5em 0 .2em}
h2{font-weight:400;font-style:italic;font-size:1.3rem;line-height:1.3;margin:1.8em 0 .4em}
p{margin:.5em 0}
:focus-visible{outline:2px solid var(--rosin);outline-offset:2px}
.top{display:flex;align-items:center;justify-content:space-between;gap:1em}
.brand{display:flex;align-items:center;gap:.5em;color:var(--paper);text-decoration:none;font-style:italic;
font-size:1.1rem}
.brand .glyph{display:block}
button.quiet{font:inherit;font-size:.95rem;font-style:italic;color:var(--moss);background:none;border:0;padding:.5em 0;
cursor:pointer}
.lede{color:var(--moss);font-style:italic;font-size:1.08rem;margin:0 0 1.2em}
.hint{color:var(--moss);font-style:italic;font-size:.93rem}
.small{color:var(--moss);font-size:.88rem}
.error{color:var(--bad)}
.sheet{background:var(--paper);color:var(--ink);border-radius:2px;padding:22px 20px 24px;margin:16px 0;
box-shadow:0 1px 2px rgba(0,0,0,.3),0 26px 44px -26px rgba(0,0,0,.75)}
.sheet>:first-child{margin-top:0}
.sheet :focus-visible{outline-color:var(--rosin-dark)}
.sheet .hint{color:var(--soft)}
.sheet .error{color:var(--bad-ink);font-weight:700}
.sheet a{color:var(--rosin-dark)}
label{display:block;margin:1.2em 0 .35em;font-weight:700;font-size:.97rem}
input[type=text],input[type=password],input[type=number],input[type=url],select{display:block;width:100%;
padding:.6em .7em;font:inherit;color:var(--ink);background:#fff;border:1px solid var(--edge);border-radius:3px}
input::placeholder{color:#7d8580;font-style:italic;opacity:1}
input[type=file]{display:block;width:100%;font:inherit;font-size:.93rem;color:var(--soft)}
input[type=file]::file-selector-button{font:inherit;color:var(--ink);background:none;border:1px solid var(--edge);
border-radius:3px;padding:.45em .9em;margin-right:.8em;cursor:pointer}
input[type=radio],input[type=checkbox]{accent-color:var(--ink)}
.choice{display:flex;gap:.6em;align-items:baseline;font-weight:400;margin:.6em 0}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1 1 140px}
fieldset{border:0;padding:0;margin:1.2em 0 0;min-width:0}legend{padding:0;font-weight:700;font-size:.97rem;
margin:0 0 .35em}
.seg{display:flex;border:1px solid var(--ink);border-radius:3px;overflow:hidden}
.seg label,.chips label{margin:0;font-weight:400;position:relative}
.seg label{flex:1 1 0}
.seg input,.chips input{position:absolute;opacity:0;width:1px;height:1px;margin:0}
.seg span{display:block;text-align:center;padding:.6em .3em;cursor:pointer}
.seg label+label span{border-left:1px solid var(--ink)}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chips span{display:flex;align-items:center;justify-content:center;min-width:3.1rem;height:3.4rem;padding:0 .7em;
border:1px solid var(--edge);border-radius:3px;cursor:pointer}
.chips .auto span{font-style:italic}
.chips .glyph{fill:currentColor;display:block}
.seg input:checked+span,.chips input:checked+span{background:var(--ink);color:var(--paper);border-color:var(--ink)}
.seg input:focus-visible+span,.chips input:focus-visible+span{outline:2px solid var(--rosin-dark);outline-offset:2px}
.go,.sheet .go{display:block;width:100%;margin:1.5em 0 0;padding:.8em 1em;font:inherit;font-size:1.12rem;
font-weight:700;text-align:center;color:var(--rosin-ink);background:var(--rosin);border:0;border-radius:3px;
cursor:pointer;text-decoration:none}
details{margin-top:1.3em}summary{cursor:pointer;font-style:italic;color:var(--moss)}
.sheet summary{color:var(--ink)}
.contents{list-style:none;margin:0;padding:0}
.contents a{display:flex;align-items:baseline;gap:.5em;padding:.45em 0;color:var(--paper);text-decoration:none}
.contents .name{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.contents a:hover .name{text-decoration:underline}
.contents .lead{flex:1 1 1.5em;min-width:1.5em;border-bottom:2px dotted rgba(157,181,171,.4);align-self:center;
margin-top:.4em}
.contents em{color:var(--moss);white-space:nowrap}
.contents em.waiting,.contents em.running{color:var(--rosin)}
.contents em.failed{color:var(--bad)}
.contents .none{color:var(--moss);font-style:italic}
.incipit{display:block;margin-top:5vh;-webkit-mask-image:linear-gradient(90deg,#000 45%,transparent);
mask-image:linear-gradient(90deg,#000 45%,transparent)}
.word{font-style:italic;font-size:2.7rem;margin:.15em 0 .05em}
.back{margin:.9em 0 0;font-style:italic}.back a{color:var(--moss);text-decoration:none}
.score-line{display:flex;flex-wrap:wrap;align-items:center;gap:.5em 1.5em;margin:.6em 0 .2em}
.score-line .glyph{fill:currentColor;display:block}
.tempo{display:flex;align-items:flex-end;gap:.35em;font-size:1.1rem}
.key{font-style:italic;font-size:1.1rem}.size{font-style:italic;color:var(--moss)}
.state{display:flex;align-items:center;gap:.55em;font-style:italic;font-size:1.08rem;margin:.9em 0 .4em}
.state .glyph{fill:var(--rosin);flex:none}
.notes{padding-left:1.1em;color:var(--moss)}
a.go{margin-top:1.1em}
.player{position:sticky;top:0;z-index:2;margin:22px -18px 0;padding:12px 18px;background:var(--deep);
box-shadow:0 16px 26px -20px rgba(0,0,0,.85)}
.deck{display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px}
.play{flex:none;display:grid;place-items:center;width:48px;height:48px;padding:0;border:0;border-radius:50%;
background:var(--rosin);color:var(--rosin-ink);cursor:pointer}
.play svg{width:22px;height:22px;fill:currentColor}
.play .pause,.play.on .start{display:none}.play.on .pause{display:block}
.where{flex:1 1 auto;margin:0;font-size:1.12rem;white-space:nowrap;font-variant-numeric:tabular-nums}
.switch{display:flex;border:1px solid rgba(251,250,246,.38);border-radius:3px;overflow:hidden}
.switch button{flex:1 1 0;margin:0;padding:.45em .8em;font:inherit;font-size:.92rem;color:var(--paper);
background:none;border:0;cursor:pointer;white-space:nowrap}
.switch button+button{border-left:1px solid rgba(251,250,246,.38)}
.switch button[aria-pressed=true]{background:var(--paper);color:var(--ink)}
@media (max-width:30rem){.switch{flex:1 1 100%}}
.strip{display:flex;gap:2px;height:20px;margin-top:12px;cursor:pointer;touch-action:manipulation}
.strip.dense{gap:0}
.strip i{flex:1 1 0;background:rgba(251,250,246,.13);transition:background-color .3s ease-out}
.strip i.past{background:rgba(217,160,60,.4)}.strip i.now{background:var(--rosin)}
@media (prefers-reduced-motion:reduce){.strip i{transition:none}}
.player .hint{margin:.6em 0 0;font-size:.85rem}
audio{display:block;width:100%;margin-top:.5em}
iframe{display:block;width:calc(100% + 36px);height:80vh;margin:0 -18px;border:0;background:var(--velvet)}
button.other{display:block;width:100%;margin-top:.6em;padding:.7em .85em;text-align:left;font:inherit;
color:var(--ink);background:none;border:1px solid var(--edge);border-radius:3px;cursor:pointer}
.files ul{padding-left:1.1em}
pre{white-space:pre-wrap;word-break:break-word;max-height:22em;overflow:auto;margin:.6em 0 0;padding:12px 14px;
background:var(--deep);color:var(--moss);border-radius:3px;font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace}
"""

# The only script the page runs (the Content-Security-Policy allows it by its hash, and no
# other). It turns the plain sound player into the page's own: a play button, which bar is
# playing, and a strip of the bars to tap; while the score's sound or the recording plays,
# it marks the bar being played in the score below, brings its line into view when it leaves
# the frame, and plays from a bar when it is tapped. Switching between the two goes on from
# the same place in the same bar. The n-th bar Verovio draws (g.measure) is the n-th written
# bar; if the counts differ, nothing is marked in the score. Without it the sound still plays.
_FOLLOW = """
(function () {
  var sound = document.getElementById("sound"), frame = document.getElementById("score");
  function times(text) { return (text || "").split(" ").filter(Boolean).map(Number); }
  var written = times(sound && sound.dataset.bars), played = times(sound && sound.dataset.played);
  if (!written.length) return;
  var deck = document.getElementById("deck"), strip = document.getElementById("strip");
  var button = document.getElementById("play"), where = document.getElementById("where");
  var count = written.length, first = deck && deck.dataset.first ? Number(deck.dataset.first) : 1;
  var starts = written, boxes = [], cells = [], now = -1, running = false;
  function bar(time) {
    var low = 0, high = starts.length - 1;
    while (low < high) {
      var middle = (low + high + 1) >> 1;
      if (starts[middle] <= time + 0.02) low = middle; else high = middle - 1;
    }
    return low;
  }
  function show(index) {
    if (!cells.length) return;
    cells.forEach(function (cell, at) { cell.className = at < index ? "past" : at === index ? "now" : ""; });
    where.textContent = index < 0 ? count + (count === 1 ? " bar" : " bars")
      : "Bar " + (first + index) + " of " + (first + count - 1);
    strip.setAttribute("aria-valuenow", String(first + Math.max(0, index)));
    strip.setAttribute("aria-valuetext", where.textContent);
  }
  function mark(index) {
    if (index === now) return;
    if (now >= 0 && boxes.length) boxes[now].setAttribute("fill-opacity", "0");
    now = index;
    show(index);
    if (now < 0 || !boxes.length) return;
    boxes[now].setAttribute("fill-opacity", "0.3");
    var view = frame.contentWindow, edge = boxes[now].getBoundingClientRect();
    if (edge.top < 0 || edge.bottom > view.innerHeight) {
      view.scrollBy({top: edge.top - view.innerHeight / 5, behavior: "smooth"});
    }
  }
  function tick() {
    if (sound.ended) { running = false; mark(-1); return; }
    mark(bar(sound.currentTime));
    if (sound.paused) running = false; else requestAnimationFrame(tick);
  }
  function follow() {
    if (!running) { running = true; requestAnimationFrame(tick); }
  }
  function play() {
    var playing = sound.play();
    if (playing) playing.catch(function () {});
  }
  function seek(time) {
    if (sound.readyState > 0) { sound.currentTime = time; return; }
    sound.addEventListener("loadedmetadata", function () { sound.currentTime = time; }, {once: true});
    sound.preload = "auto";
    sound.load();
  }
  function go(index) {
    index = Math.max(0, Math.min(count - 1, index));
    seek(starts[index]);
    mark(index);
  }
  function ready() {
    var page = frame && frame.contentDocument, measures = page ? page.querySelectorAll("g.measure") : [];
    if (boxes.length || measures.length !== count) return;
    measures.forEach(function (measure, index) {
      var size = measure.getBBox(), box = page.createElementNS("http://www.w3.org/2000/svg", "rect");
      box.setAttribute("x", size.x); box.setAttribute("y", size.y);
      box.setAttribute("width", size.width); box.setAttribute("height", size.height);
      box.setAttribute("fill", "#d9a03c"); box.setAttribute("fill-opacity", "0");
      box.style.stroke = "none";  // Verovio's style outlines every rect
      box.setAttribute("pointer-events", "all");
      measure.insertBefore(box, measure.firstChild);
      measure.style.cursor = "pointer";
      measure.addEventListener("click", function () { go(index); play(); });
      boxes.push(box);
    });
    var at = now;
    now = -1;
    if (at >= 0) mark(at);
  }
  function end(list, index) {  // when bar `index` ends: the last one lasts as long as the one before
    if (index + 1 < list.length) return list[index + 1];
    return list[index] + (index > 0 ? list[index] - list[index - 1] : 2);
  }
  if (deck && strip && button && where) {
    for (var index = 0; index < count; index++) cells.push(strip.appendChild(document.createElement("i")));
    if (count > 48) strip.classList.add("dense");
    strip.setAttribute("aria-valuemin", String(first));
    strip.setAttribute("aria-valuemax", String(first + count - 1));
    strip.addEventListener("click", function (event) {
      var edge = strip.getBoundingClientRect();
      go(Math.floor((event.clientX - edge.left) / edge.width * count));
      play();
    });
    strip.addEventListener("keydown", function (event) {
      var to = {ArrowRight: now + 1, ArrowUp: now + 1, ArrowLeft: now - 1, ArrowDown: now - 1,
                Home: 0, End: count - 1}[event.key];
      if (to === undefined) return;
      event.preventDefault();
      go(to);
    });
    button.addEventListener("click", function () { if (sound.paused) play(); else sound.pause(); });
    ["play", "pause", "ended"].forEach(function (name) {
      sound.addEventListener(name, function () {
        var on = !sound.paused && !sound.ended;
        button.classList.toggle("on", on);
        button.setAttribute("aria-label", on ? "Pause" : "Play");
      });
    });
    sound.removeAttribute("controls");
    deck.hidden = false;
    strip.hidden = false;
    show(-1);
  }
  var choice = document.getElementById("source");
  if (choice && played.length === count) {
    choice.addEventListener("click", function (event) {
      var pressed = event.target.closest("button");
      if (!pressed || pressed.getAttribute("aria-pressed") === "true") return;
      var list = pressed.dataset.source === "recording" ? played : written;
      var time = sound.currentTime, index = Math.max(0, now), length = end(starts, index) - starts[index];
      var into = length > 0 ? Math.min(1, Math.max(0, (time - starts[index]) / length)) : 0;
      var to = list[index] + into * (end(list, index) - list[index]), playing = !sound.paused;
      choice.querySelectorAll("button").forEach(function (other) {
        other.setAttribute("aria-pressed", String(other === pressed));
      });
      starts = list;
      sound.preload = "auto";
      sound.src = pressed.dataset.source === "recording" ? sound.dataset.recording : sound.dataset.score;
      sound.addEventListener("loadedmetadata", function () {
        sound.currentTime = to;
        mark(index);
        if (playing) play();
      }, {once: true});
      sound.load();
    });
  }
  sound.addEventListener("play", follow);
  sound.addEventListener("seeked", function () { mark(bar(sound.currentTime)); });
  sound.addEventListener("ended", function () { mark(-1); });
  if (frame) {
    frame.addEventListener("load", ready);
    if (frame.contentDocument && frame.contentDocument.readyState === "complete") ready();
  }
})();
"""
_FOLLOW_HASH = "sha256-" + base64.b64encode(hashlib.sha256(_FOLLOW.encode()).digest()).decode()

VELVET, PAPER, ROSIN, MOSS = "#173a31", "#fbfaf6", "#d9a03c", "#9db5ab"
ICON_SIZES = {"/icon-192.png": 192, "/icon-512.png": 512, "/apple-touch-icon.png": 180}
MANIFEST = {
    "name": "video2sheet",
    "short_name": "Sheet music",
    "start_url": "/",
    "display": "browser",  # opens in the browser itself, so sign-in, downloads and Back work as usual
    "background_color": VELVET,
    "theme_color": VELVET,
    "icons": [{"src": path, "sizes": f"{size}x{size}", "type": "image/png"}
              for path, size in ICON_SIZES.items() if path != "/apple-touch-icon.png"],
}
ASSETS = Path(__file__).parent / "assets"
FONTS = ("schola-regular.woff2", "schola-italic.woff2", "schola-bold.woff2")  # served to anyone, as /assets/<name>
_PLAY = ('<svg class="start" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.5v15l12.5-7.5z"/></svg>'
         '<svg class="pause" viewBox="0 0 24 24" aria-hidden="true">'
         '<path d="M6 4.5h4.2v15H6zm7.8 0H18v15h-4.2z"/></svg>')
_STATES = {"waiting": "waiting", "running": "being written", "done": "ready", "stopped": "stopped early",
           "failed": "did not work"}  # a job's status, as the list of scores puts it


@functools.cache
def icon_svg() -> str:
    """The home-screen icon: a G clef in rosin on the staff, on velvet (512 x 512)."""
    from . import glyphs

    scale = 0.21  # the clef 365 high; its box runs from x -1 to 646 and y -1083 to 655 as drawn
    x, y = 256 - 322.5 * scale, 256 + 214 * scale
    lines = "".join(f'<rect x="-3000" y="{glyphs.SPACE * (1 - line) - 9}" width="6000" height="18"/>'
                    for line in range(5))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><rect width="512" height="512" '
            f'fill="{VELVET}"/><g transform="translate({x:.1f} {y:.1f}) scale({scale})"><g fill="{MOSS}" '
            f'fill-opacity=".5">{lines}</g><g fill="{ROSIN}">{glyphs.path(glyphs.CLEF)}</g></g></svg>')


@functools.cache
def _icon(size: int) -> bytes:
    import resvg_py

    return bytes(resvg_py.svg_to_bytes(svg_string=icon_svg(), width=size))


@functools.cache
def _incipit(height: float, fade: bool) -> str:
    """A G clef at the start of a staff, `height` em tall; with `fade` the lines run on across
    the page and fade out, as at the head of a score."""
    from . import glyphs

    body, (left, top, width, tall) = glyphs.staff(width=40000 if fade else 1150, lines=MOSS, ink=ROSIN, faint=0.6)
    if not fade:
        return glyphs.svg(body, (left, top, width, tall), height)
    inner = (f'<svg viewBox="{left:g} {top:g} 1150 {tall:g}" height="100%" width="100%" '
             f'preserveAspectRatio="xMinYMid meet" overflow="visible">{body}</svg>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" class="incipit" width="100%" height="{height:g}em" '
            f'focusable="false" aria-hidden="true">{inner}</svg>')


def _page(title: str, body: str, refresh: int | None = None, top: bool = True) -> bytes:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    header = ('<header class="top"><a class="brand" href="/">' + _incipit(2.6, False) + "<span>video2sheet</span></a>"
              '<form method="post" action="/logout"><button class="quiet">Sign out</button></form></header>'
              ) if top else ""
    fonts = "".join(f'<link rel="preload" href="/assets/{name}" as="font" type="font/woff2" crossorigin>'
                    for name in FONTS[:2])
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<meta name=\"theme-color\" content=\"{VELVET}\"><link rel=\"manifest\" href=\"/manifest.webmanifest\">"
        "<link rel=\"icon\" href=\"/icon-192.png\"><link rel=\"apple-touch-icon\" href=\"/apple-touch-icon.png\">"
        f"{fonts}<meta name=\"robots\" content=\"noindex\">{meta}<title>{html.escape(title)} · video2sheet</title>"
        f"<style>{_STYLE}</style></head><body><main>{header}{body}</main></body></html>"
    ).encode()


def _login_page(message: str = "") -> bytes:
    error = f'<p class="error">{html.escape(message)}</p>' if message else ""
    return _page("Sign in", f"""{_incipit(7.5, True)}
<h1 class="word">video2sheet</h1>
<p class="lede">Sheet music from a video link or a recording.</p>
<form class="sheet" method="post" action="/login">
{error}<label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required autofocus>
<label class="choice"><input type="checkbox" name="remember" value="1" checked> Keep me signed in on this device
for 30 days</label>
<button type="submit" class="go">Sign in</button></form>""", top=False)


def _home_page(jobs: list[WebJob], spending_line: str, message: str = "", instrument: str = "piano") -> bytes:
    from . import glyphs

    error = f'<p class="error">{html.escape(message)}</p>' if message else ""
    instruments = "".join(
        f'<label><input type="radio" name="instrument" value="{name}"{" checked" if name == instrument else ""}>'
        f'<span>{html.escape(label)}</span></label>'
        for name, label in INSTRUMENTS.items()
    )
    times = "".join(
        f'<label><input type="radio" name="time_signature" value="{t}"><span>{glyphs.time_signature(t, 2.2)}</span>'
        "</label>"
        for t in TIME_SIGNATURES
    )
    rows = "".join(
        f'<li><a href="/jobs/{j.id}"><span class="name">{html.escape(j.label)}</span>'
        f'<span class="lead" aria-hidden="true"></span><em class="{j.status}">{_STATES[j.status]}</em></a></li>'
        for j in jobs
    ) or '<li class="none">Nothing yet. The scores you make are listed here.</li>'
    return _page("Make sheet music", f"""
<h1>Make sheet music</h1>
<p class="lede">From a video link or a recording.</p>
<form class="sheet" method="post" action="/jobs" enctype="multipart/form-data">
{error}
<label for="link">YouTube link</label>
<input id="link" name="link" type="url" inputmode="url" autocomplete="off"
placeholder="Paste the link here (https://youtu.be/...)">
<label for="file">Or a recording</label>
<input id="file" name="file" type="file" accept="audio/*,video/*">
<fieldset><legend>Written for</legend><div class="seg">{instruments}</div></fieldset>
<fieldset><legend>Time signature</legend><div class="chips">
<label class="auto"><input type="radio" name="time_signature" value="" checked><span>Work it out</span></label>
{times}</div></fieldset>
<p class="hint">If you know the time signature, choose it: the bar lines come out right far more often,
above all for a violin alone.</p>
<button type="submit" class="go">Make the score</button>

<details><summary>More options</summary>
<fieldset><legend>How</legend>
<label class="choice"><input type="radio" name="kind" value="quick" checked> Quick: one pass, free, a minute or
two</label>
<label class="choice"><input type="radio" name="kind" value="make"> With the Claude agent: it checks the pages and
tries again where they look wrong (slower; uses your Claude API credit)</label>
</fieldset>
<div class="row">
<div><label for="budget">Most the agent may spend ($)</label>
<input id="budget" name="budget" type="number" min="0.5" step="0.5" value="1"></div>
<div><label for="model">Note model</label><select id="model" name="model">
<option value="auto">Best for the score</option><option value="piano">Piano recordings</option>
<option value="general">Any instrument</option>
</select></div></div>
<h2>What you already know</h2>
<div class="row">
<div><label for="bpm">Beats per minute</label><input id="bpm" name="bpm" type="number" min="30" max="300"></div>
<div><label for="key">Key</label><input id="key" name="key" type="text" placeholder="e.g. G major"></div>
</div>
<div class="row">
<div><label for="start">Start at</label><input id="start" name="start" type="text" placeholder="0:30"></div>
<div><label for="end">Stop at</label><input id="end" name="end" type="text" placeholder="2:15"></div>
</div>
<label for="title">Title</label><input id="title" name="title" type="text" placeholder="the video's title">
<label for="hint">Anything else the agent should know</label>
<input id="hint" name="hint" type="text" placeholder="e.g. a slow waltz, played with a lot of rubato">
</details>
<p class="hint">Only transcribe music you have the right to: your own playing, public-domain works, or
recordings whose owner allows it.</p>
</form>
<p class="small">{html.escape(spending_line)}</p>
<h2>Recent scores</h2><ul class="contents">{rows}</ul>""")


def _summary(job: WebJob) -> dict:
    try:
        summary = json.loads((job.directory / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return summary if isinstance(summary, dict) else {}


def _first_bar(summary: dict) -> int:
    """The number of the first written bar: 0 when the music starts with an upbeat."""
    try:
        return int(summary["bar_starts_s"][0][0])
    except (KeyError, IndexError, TypeError, ValueError):
        return 1


def _score_line(summary: dict) -> str:
    """What the score is, as its first line shows it: the tempo mark, the time signature, the
    key, and how long it is."""
    from . import glyphs
    from .rhythm import METERS

    meter = summary.get("meter") if isinstance(summary.get("meter"), dict) else {}
    signature, bpm, key = meter.get("time_signature"), meter.get("bpm"), summary.get("key")
    bars, pages = summary.get("bar_starts_s"), summary.get("pages")
    items = []
    if signature in METERS:
        beat = METERS[signature][1]
        if isinstance(bpm, (int, float)) and bpm > 0 and glyphs.known_beat(beat):
            items.append(f'<span class="tempo">{glyphs.beat_note(beat, 1.45)}<span>= {round(bpm)}</span></span>')
        items.append(glyphs.time_signature(signature, 2.3))
    if isinstance(key, str) and key:
        items.append(f'<span class="key">{html.escape(key)}</span>')
    if isinstance(bars, list) and bars:
        size = f"{len(bars)} bar{'s' if len(bars) > 1 else ''}"
        if isinstance(pages, int) and pages > 0:
            size += f" on {pages} page{'s' if pages > 1 else ''}"
        items.append(f'<span class="size">{size}</span>')
    return f'<div class="score-line">{"".join(items)}</div>' if items else ""


def _job_page(job: WebJob, ahead: int) -> bytes:
    from . import glyphs

    running = job.status in ("waiting", "running")
    state = {
        "waiting": f"Waiting for {ahead} job(s) ahead of it." if ahead else "Starting...",
        "running": "Working... this page refreshes by itself. Transcribing takes about as long as the music.",
        "done": "Done.",
        "stopped": "Stopped early.",
        "failed": "It did not work.",
    }[job.status]
    summary = _summary(job) if job.status in ("done", "stopped") else {}
    line = _score_line(summary)
    parts = ['<p class="back"><a href="/">&larr; Make another</a></p>', f"<h1>{html.escape(job.label)}</h1>", line]
    if job.status != "done" or not (line or job.headline):
        held = glyphs.symbol(glyphs.FERMATA, 0.9) if running else ""  # a fermata: hold on
        parts.append(f'<p class="state">{held}<span>{html.escape(state)}</span></p>')
        if job.headline:
            parts.append(f"<p>{html.escape(job.headline)}</p>")
    elif job.headline and (job.kind == "make" or not line):  # a quick job's headline repeats the first line
        parts.append(f'<p class="state">{html.escape(job.headline)}</p>')
    if job.error and job.error != job.headline:
        parts.append(f'<p class="error">{html.escape(job.error)}</p>')
    if job.notes:
        parts.append('<ul class="notes">' + "".join(f"<li>{html.escape(n)}</li>" for n in job.notes) + "</ul>")
    if "pdf" in job.files:
        parts.append(f'<a class="go" href="/jobs/{job.id}/pdf">Open the sheet music (PDF)</a>')
    shown = "html" in job.files and not running  # the score, under the player
    if "audio" in job.files and not shown:
        parts.append(f'<p class="hint">Listen to the score as written and compare it with the recording:</p>'
                     f'<audio controls preload="none" src="/jobs/{job.id}/audio"></audio>')
    if shown:
        starts = _bar_times(job) if "audio" in job.files else None
        played = _bar_times(job, "recording_s") if starts and "original" in job.files else None
        if played is not None and len(played) != len(starts):
            played = None
        if "audio" in job.files:
            if played:
                hint = ("Play the score as written or the recording, and switch between them: the other goes on "
                        "from the same place in the bar. The bar being played is marked; tap a bar to play it.")
            elif starts:
                hint = ("Listen to the score as written and compare it with the recording. The bar being played is "
                        "marked; tap a bar to play from there.")
            else:
                hint = "Listen to the score as written and compare it with the recording:"
            bars = f' data-bars="{" ".join(f"{start:g}" for start in starts)}"' if starts else ""
            deck = ""
            if starts:
                switch = ""
                if played:
                    bars += (f' data-played="{" ".join(f"{start:g}" for start in played)}"'
                             f' data-score="/jobs/{job.id}/audio" data-recording="/jobs/{job.id}/original"')
                    switch = ('<div class="switch" id="source" role="group" aria-label="What to play">'
                              '<button type="button" data-source="score" aria-pressed="true">The score</button>'
                              '<button type="button" data-source="recording" aria-pressed="false">The recording'
                              '</button></div>')
                deck = (f'<div class="deck" id="deck" data-first="{_first_bar(summary)}" hidden>'
                        f'<button type="button" class="play" id="play" aria-label="Play">{_PLAY}</button>'
                        f'<p class="where" id="where">{len(starts)} bars</p>{switch}</div>'
                        '<div class="strip" id="strip" role="slider" tabindex="0" aria-label="Bar" hidden></div>')
            parts.append(f'<div class="player">{deck}<p class="hint">{hint}</p>'
                         f'<audio id="sound" controls preload="none" src="/jobs/{job.id}/audio"{bars}></audio></div>')
        parts.append(f'<iframe id="score" src="/jobs/{job.id}/html" title="The score"></iframe>')
        if starts:
            parts.append(f"<script>{_FOLLOW}</script>")
    if job.status == "done" and job.others:
        buttons = "".join(
            f'<button name="other" value="{number}" class="other">{html.escape(other["label"])}</button>'
            for number, other in enumerate(job.others)
        )
        parts.append(
            f'<section class="sheet"><h2>Bar lines in the wrong place?</h2><p class="hint">Write it again with the '
            f'beats or bar lines placed another way. It takes a few seconds; nothing is downloaded again.</p>'
            f'<form method="post" action="/jobs/{job.id}/again">{buttons}</form>{_realign_form(job)}</section>'
        )
    others = "".join(
        f'<li><a href="/jobs/{job.id}/{key}" download>{html.escape(label)}</a></li>'
        for key, label in DOWNLOADS.items()
        if key in job.files and key not in ("pdf", "html", "original")
    )
    if others:
        parts.append(f'<details class="files"><summary>Other files</summary><ul>{others}</ul></details>')
    if job.log:
        progress = html.escape("\n".join(job.log[-200:]))
        parts.append(f'<details{" open" if running else ""}><summary>Progress</summary><pre>{progress}</pre></details>')
    return _page(job.label, "".join(parts), refresh=3 if running else None)


_COUNTS = {1: "one beat", 2: "two beats", 3: "three beats", 4: "four beats", 5: "five beats"}


def _bar_times(job: WebJob, key: str = "bar_starts_s") -> list[float] | None:
    """When each written bar starts in the score's sound (seconds), or with `key="recording_s"`
    in the recording; None if that is not known."""
    from .sound import bars_file

    try:
        starts = json.loads(bars_file(job.files["audio"]).read_text(encoding="utf-8"))[key]
        starts = [float(start) for start in starts]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not starts or not all(math.isfinite(start) for start in starts):
        return None
    return starts if all(a <= b for a, b in pairwise(starts)) else None


def _bar_lines(job: WebJob) -> tuple[list[tuple[int, float]], int] | None:
    """The written bars of a finished score (number, time of its bar line) and the beats in a bar."""
    from .rhythm import METERS

    try:
        summary = json.loads((job.directory / "summary.json").read_text(encoding="utf-8"))
        starts = [(int(number), float(at)) for number, at in summary["bar_starts_s"]]
        per_bar = METERS[summary["meter"]["time_signature"]][0]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    return (starts, per_bar) if len(starts) > 1 and per_bar > 1 else None


def _beat_range(per_bar: int) -> str:
    return "1 beat" if per_bar == 2 else f"1 to {per_bar - 1} beats"


def _moved_words(beats: int) -> str:
    return f"{_COUNTS.get(abs(beats), f'{abs(beats)} beats')} {'later' if beats > 0 else 'earlier'}"


def _realign_form(job: WebJob) -> str:
    """Where the bar lines are right at first and slip out of step later on (a held note
    counted as if in time): move them from a given bar on."""
    found = _bar_lines(job)
    if found is None:
        return ""
    starts, per_bar = found
    choices = [*range(1, per_bar), *range(-1, -per_bar, -1)]
    options = "".join(f'<option value="{beats}">{_moved_words(beats)}</option>' for beats in choices)
    first, last = starts[0][0], starts[-1][0]
    return (
        f'<form method="post" action="/jobs/{job.id}/again"><p class="hint">Right at first, but out of step '
        f'from some bar on (often after a long held note)? Move the bar lines from that bar on. Each line of the '
        f'score starts with the number of its first bar.</p>'
        f'<div class="row"><div><label for="bar">From bar</label><input id="bar" name="bar" type="number" '
        f'inputmode="numeric" min="{first}" max="{last}" required></div><div><label for="beats">Bar lines</label>'
        f'<select id="beats" name="beats">{options}</select></div></div>'
        f'<button class="other">Write it again with these bar lines</button></form>'
    )


# ----------------------------------------------------------------------------- requests


def _private(address: str) -> bool:
    """This machine or a private network (where a tunnel or proxy in front of the page would be)."""
    try:
        return ipaddress.ip_address(address.removeprefix("::ffff:")).is_private
    except ValueError:
        return False


def _number(text: str | None, low: float, high: float, name: str) -> float | None:
    if not text or not text.strip():
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}.")
    return value


def _form_options(fields: dict[str, str], max_budget: float) -> dict:
    from .audio import parse_time

    kind = fields.get("kind", "quick")
    if kind not in ("quick", "make"):
        raise ValueError("Choose quick or the agent.")
    model = fields.get("model", "auto")
    if model not in ("auto", "piano", "general"):
        raise ValueError("Unknown note model.")
    time_signature = fields.get("time_signature") or None
    if time_signature and time_signature not in TIME_SIGNATURES:
        raise ValueError("Unknown time signature.")
    budget = _number(fields.get("budget"), 0.5, max_budget, "The budget") or min(1.0, max_budget)
    arrangement = fields.get("instrument") or "piano"
    if arrangement not in INSTRUMENTS:
        raise ValueError("Unknown instrument.")
    return {
        "kind": kind,
        "model": model,
        "time_signature": time_signature,
        "bpm": _number(fields.get("bpm"), 30, 300, "Beats per minute"),
        "key": (fields.get("key") or "").strip()[:40] or None,
        "title": (fields.get("title") or "").strip()[:120] or None,
        "hint": (fields.get("hint") or "").strip()[:500] or None,
        "arrangement": arrangement,
        "start": parse_time((fields.get("start") or "").strip() or None),
        "end": parse_time((fields.get("end") or "").strip() or None),
        "budget": budget,
    }


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], tuple[str, bytes] | None]:
    """Form fields, and the uploaded file as (name, bytes) if there was one."""
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    )
    if not message.is_multipart():
        raise ValueError("The form could not be read.")
    fields: dict[str, str] = {}
    upload = None
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None:
            if payload:
                upload = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, upload


def _byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """The bytes a Range header asks for, first and last; None for the whole file.

    Raises ValueError when the range lies past the end of the file. Several ranges at once are
    answered with the whole file, which a server may always do.
    """
    match = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header or "")
    if match is None or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if not first:  # the last so many bytes
        if int(last) == 0 or size == 0:
            raise ValueError("Nothing to send.")
        return max(size - int(last), 0), size - 1
    first, last = int(first), min(int(last), size - 1) if last else size - 1
    if first >= size or first > last:
        raise ValueError("The range lies past the end.")
    return first, last


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, gate: Gate, jobs: Jobs, workdir: Path, max_budget: float,
                 instrument: str = "piano"):
        super().__init__(address, Handler)
        self.gate, self.jobs, self.workdir, self.max_budget = gate, jobs, workdir, max_budget
        self.instrument = instrument


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "video2sheet"
    sys_version = ""

    def log_message(self, format, *args):
        sys.stderr.write(f"{self.log_date_time_string()} {format % args}\n")

    # -- helpers

    def _client(self) -> str:
        """The address a sign-in comes from, for the lockouts.

        A tunnel or proxy in front of the page (Cloudflare Tunnel, a hosting service's front
        end) connects from this machine or a private network and names the visitor in a
        header. Anyone connecting directly is taken at their own address, so a made-up
        header cannot be used to dodge the lockout.
        """
        peer = self.client_address[0]
        if not _private(peer):
            return peer
        named = (self.headers.get("CF-Connecting-IP") or "").strip()
        if named:
            return named
        # Each proxy appends the address it saw; the last public one was seen by a proxy
        # we trust, while earlier ones may have been written by the visitor.
        for address in reversed((self.headers.get("X-Forwarded-For") or "").split(",")):
            address = address.strip()
            if address and not _private(address):
                return address
        return peer

    def _token(self) -> str | None:
        for item in (self.headers.get("Cookie") or "").split(";"):
            name, _, value = item.strip().partition("=")
            if name == COOKIE:
                return value
        return None

    def _signed_in(self) -> bool:
        return self.server.gate.valid(self._token())

    def _send(self, status: int, body: bytes, content_type: str = "text/html; charset=utf-8", headers=(),
              cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; "
            f"script-src '{_FOLLOW_HASH}'; frame-ancestors 'self'; form-action 'self'",
        )
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _redirect(self, where: str, headers=()) -> None:
        self._send(HTTPStatus.SEE_OTHER, b"", headers=[("Location", where), *headers])

    def _cookie(self, value: str, max_age: int) -> tuple[str, str]:
        secure = "; Secure" if self.headers.get("X-Forwarded-Proto", "").lower() == "https" else ""
        return ("Set-Cookie", f"{COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}{secure}")

    def _body(self) -> bytes | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD_BYTES + 1_000_000:
            self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, _page("Too large", "<p>That file is too large.</p>"))
            return None
        return self.rfile.read(length)

    def _spending_line(self) -> str:
        from . import spending

        limit = self.server.jobs.monthly_limit
        try:
            month = spending.month_summary(limit)
        except RuntimeError as error:
            return str(error)
        if limit is None:
            return f"The agent has spent ${month.spent:.2f} from here in {month.month}. No monthly limit is set."
        return f"The agent has spent ${month.spent:.2f} of the ${limit:.2f} monthly limit in {month.month}."

    def _home(self, message: str = "") -> bytes:
        return _home_page(self.server.jobs.recent(), self._spending_line(), message, self.server.instrument)

    # -- routes

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health":
            return self._send(HTTPStatus.OK, b"ok", "text/plain; charset=utf-8")
        if path == "/manifest.webmanifest":  # the home-screen icon: nothing private, so no sign-in
            return self._send(HTTPStatus.OK, json.dumps(MANIFEST).encode(), "application/manifest+json")
        if path in ICON_SIZES:
            return self._send(HTTPStatus.OK, _icon(ICON_SIZES[path]), "image/png")
        if path.startswith("/assets/"):  # the page's fonts: nothing private, and the sign-in page needs them
            name = path.removeprefix("/assets/")
            if name not in FONTS:
                return self._send(HTTPStatus.NOT_FOUND, b"", "text/plain; charset=utf-8")
            return self._send(HTTPStatus.OK, (ASSETS / name).read_bytes(), "font/woff2", cache="public, max-age=604800")
        if not self._signed_in():
            if path == "/":
                return self._send(HTTPStatus.OK, _login_page())
            return self._redirect("/")
        if path == "/":
            return self._send(HTTPStatus.OK, self._home())
        match = re.fullmatch(r"/jobs/([0-9a-f]{12})(?:/([a-z_]+))?", path)
        job = self.server.jobs.get(match.group(1)) if match else None
        if job is None:
            return self._send(HTTPStatus.NOT_FOUND, _page("Not found", '<p>No such job. <a href="/">Back</a></p>'))
        if match.group(2) is None:
            return self._send(HTTPStatus.OK, _job_page(job, self.server.jobs.ahead_of(job)))
        key = match.group(2)
        file = job.files.get(key) if key in DOWNLOADS else None
        if file is None or not file.is_file():
            return self._send(HTTPStatus.NOT_FOUND, _page("Not found", "<p>No such file.</p>"))
        content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if file.suffix == ".musicxml":
            content_type = "application/vnd.recordare.musicxml+xml"
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        inline = key in ("html", "pdf", "audio", "original")  # the PDF opens in the browser, sound plays in the page
        headers = [("Content-Disposition", f'{"inline" if inline else "attachment"}; filename="{file.name}"'),
                   ("Accept-Ranges", "bytes")]
        body = file.read_bytes()
        try:
            part = _byte_range(self.headers.get("Range"), len(body))
        except ValueError:
            return self._send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", content_type,
                              [*headers, ("Content-Range", f"bytes */{len(body)}")])
        if part is None:
            return self._send(HTTPStatus.OK, body, content_type, headers)
        first, last = part  # a phone's player asks for the sound a piece at a time
        return self._send(HTTPStatus.PARTIAL_CONTENT, body[first:last + 1], content_type,
                          [*headers, ("Content-Range", f"bytes {first}-{last}/{len(body)}")])

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/login":
            body = self._body()
            if body is None:
                return None
            wait = self.server.gate.locked(self._client())
            if wait:
                return self._send(HTTPStatus.TOO_MANY_REQUESTS,
                                  _login_page(f"Too many wrong passwords. Try again in {wait // 60 + 1} minute(s)."))
            form = urllib.parse.parse_qs(body.decode("utf-8", errors="replace"))
            password = form.get("password", [""])[0]
            remember = form.get("remember", [""])[0] == "1"
            token = self.server.gate.sign_in(self._client(), password, remember)
            if token is None:
                time.sleep(1.0)  # slows guessing down further
                return self._send(HTTPStatus.UNAUTHORIZED, _login_page("Wrong password."))
            return self._redirect("/", [self._cookie(token, REMEMBER_SECONDS if remember else SESSION_SECONDS)])
        if path == "/logout":
            self.server.gate.sign_out(self._token())
            return self._redirect("/", [self._cookie("", 0)])
        if not self._signed_in():
            return self._redirect("/")
        again = re.fullmatch(r"/jobs/([0-9a-f]{12})/again", path)
        if path != "/jobs" and again is None:
            return self._send(HTTPStatus.NOT_FOUND, _page("Not found", "<p>Not found.</p>"))
        body = self._body()
        if body is None:
            return None
        try:
            job = self._new_job(body) if again is None else self._again(again.group(1), body)
            self.server.jobs.add(job)
        except ValueError as error:
            return self._send(HTTPStatus.BAD_REQUEST, self._home(str(error)))
        return self._redirect(f"/jobs/{job.id}")

    def _again(self, job_id: str, body: bytes) -> WebJob:
        """A job that writes a finished quick job's score again, with one of the other placings
        of the beats and bar lines it offered."""
        earlier = self.server.jobs.get(job_id)
        form = urllib.parse.parse_qs(body.decode("utf-8", errors="replace"))
        if "bar" in form:
            return self._realign(earlier, form)
        number = form.get("other", [""])[0]
        offered = earlier.others if earlier and earlier.status == "done" else []
        other = offered[int(number)] if number.isdigit() and int(number) < len(offered) else None
        if other is None:
            raise ValueError("That score can no longer be written again; make it again from the start.")
        new_id = secrets.token_hex(6)
        options = {**earlier.options, "reading": other["reading"], "move": other["move"], "realign": [],
                   "again": other["label"]}
        return WebJob(new_id, "again", earlier.label, str(earlier.directory), self.server.workdir / new_id, options)

    def _realign(self, earlier: WebJob | None, form: dict) -> WebJob:
        """A job that writes a finished score again with its bar lines moved from one bar on."""
        found = _bar_lines(earlier) if earlier and earlier.status == "done" and earlier.others else None
        if found is None:
            raise ValueError("That score can no longer be written again; make it again from the start.")
        starts, per_bar = found
        bar, beats = form.get("bar", [""])[0].strip(), form.get("beats", [""])[0].strip()
        times = dict(starts)
        if not re.fullmatch(r"\d{1,5}", bar) or int(bar) not in times:
            raise ValueError(f"Give the number of a bar of this score, from {starts[0][0]} to {starts[-1][0]}.")
        if not re.fullmatch(r"-?\d", beats) or not 0 < abs(int(beats)) < per_bar:
            raise ValueError(f"The bar lines can move by {_beat_range(per_bar)}.")
        moved = [*earlier.options.get("realign", []), [times[int(bar)], int(beats)]]
        label = f"from bar {int(bar)} on, bar lines {_moved_words(int(beats))}"
        new_id = secrets.token_hex(6)
        options = {**earlier.options, "realign": moved, "again": label}
        return WebJob(new_id, "again", earlier.label, str(earlier.directory), self.server.workdir / new_id, options)

    def _new_job(self, body: bytes) -> WebJob:
        from .audio import is_url

        fields, upload = _parse_multipart(self.headers.get("Content-Type", ""), body)
        options = _form_options(fields, self.server.max_budget)
        job_id = secrets.token_hex(6)
        directory = self.server.workdir / job_id
        link = (fields.get("link") or "").strip()
        if upload is not None:
            name, data = upload
            if len(data) > MAX_UPLOAD_BYTES:
                raise ValueError(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
            suffix = Path(name).suffix.lower()
            if suffix not in AUDIO_SUFFIXES:
                raise ValueError(f"Give an audio or video file ({', '.join(sorted(AUDIO_SUFFIXES))}).")
            directory.mkdir(parents=True, exist_ok=True)
            source = directory / f"recording{suffix}"
            source.write_bytes(data)
            label = Path(name).name[:100] or source.name
            source_text = str(source)
        elif link:
            if not is_url(link):
                raise ValueError("The link must start with https://")
            source_text, label = link, link[:100]
        else:
            raise ValueError("Give a video link or choose an audio file.")
        return WebJob(job_id, options["kind"], label, source_text, directory, options)


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    workdir: Path = Path("output/web"),
    password: str | None = None,
    monthly_limit: float | None = None,
    max_budget: float = 3.0,
    instrument: str = "piano",
) -> Server:
    """A ready server (call serve_forever() on it)."""
    password = password if password is not None else os.environ.get(PASSWORD_VARIABLE, "")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Set a password of at least {MIN_PASSWORD_LENGTH} characters in the {PASSWORD_VARIABLE} environment "
            "variable first. It is never written down; only someone who knows it can use the page."
        )
    if instrument not in INSTRUMENTS:
        raise ValueError(f"The instrument must be one of {', '.join(INSTRUMENTS)}.")
    from .home import state_home

    workdir.mkdir(parents=True, exist_ok=True)
    gate = Gate(password, state=state_home())
    return Server((host, port), gate, Jobs(monthly_limit, workdir), workdir, max_budget, instrument)
