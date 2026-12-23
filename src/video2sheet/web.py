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
import errno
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
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path

from . import strings
from .audio import DISK_FULL, AudioError, Stopped
from .harmony import Key, parse_key
from .strings import t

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
LANGUAGE = "v2s_language"  # the language someone chose on the page
DEVICE = "v2s_device"  # proves a device signed in before
DEVICE_SECONDS = 365 * 24 * 3600
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".webm", ".mkv", ".mov"}
TIME_SIGNATURES = ("2/4", "3/4", "4/4", "6/8", "9/8", "12/8", "2/2", "3/8")
_TONICS = {"major": (0, 7, 2, 9, 4, 11, 6, 5, 10, 3, 8, 1), "minor": (9, 4, 11, 6, 1, 8, 3, 2, 7, 0, 5, 10)}
KEYS = [Key(tonic, mode).name for mode, tonics in _TONICS.items() for tonic in tonics]  # sharps, then flats
INSTRUMENTS = {  # what the score is written for -> label, in the order shown
    "violin": "Violin",
    "piano": "Piano",
    "melody": "Melody only",
}
_AGENT_LANGUAGES = {"ko": "Korean"}  # what the agent is asked to write its summary in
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

    def known(self, device: str | None) -> bool:
        """Whether this device signed in before (its cookie proves it)."""
        nonce, _, signature = (device or "").partition(".")
        return bool(nonce) and hmac.compare_digest(signature.encode(), self._signature(f"device.{nonce}"))

    def new_device(self) -> str:
        nonce = secrets.token_urlsafe(16)
        return f"{nonce}.{self._signature(f'device.{nonce}').decode()}"

    def locked(self, client: str, known: bool = False) -> int:
        """Seconds until `client` may try again, or 0. The lock for everyone spares known devices."""
        now = self._clock()
        with self._lock:
            mine = [t for t in self._failures.get(client, []) if now - t < LOCK_SECONDS]
            overall = [t for t in self._all_failures if now - t < 3600]
            waits = []
            if len(mine) >= LOCK_AFTER:
                waits.append(mine[-LOCK_AFTER] + LOCK_SECONDS - now)
            if len(overall) >= OVERALL_LIMIT and not known:
                waits.append(overall[-OVERALL_LIMIT] + 3600 - now)
            return int(max(waits, default=0)) + (1 if waits else 0)

    def _signature(self, body: str) -> bytes:
        return hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest().encode()

    def sign_in(self, client: str, password: str, remember: bool = False, known: bool = False) -> str | None:
        """A sign-in token for the right password; None (and one more wrong try) otherwise."""
        if self.locked(client, known):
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
    stop: threading.Event = field(default_factory=threading.Event)  # the person asked to stop it

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped("You stopped this one.")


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
                job.files[key] = directory / name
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
                if re.fullmatch(r"[0-9a-f]{12}", folder.name) and folder.is_dir() and not (folder / JOB_FILE).exists():
                    shutil.rmtree(folder, ignore_errors=True)  # an upload that never became a job
                    continue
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

    def _room(self) -> None:
        if sum(j.status == "waiting" for j in self._jobs.values()) >= MAX_WAITING:
            raise ValueError("Too many jobs are waiting already. Try again when one has finished.")

    def check_room(self) -> None:
        with self._lock:
            self._room()

    def add(self, job: WebJob) -> None:
        with self._lock:
            self._room()
            self._jobs[job.id] = job
        self._save(job)
        self._queue.put(job)

    def get(self, job_id: str) -> WebJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def stop(self, job: WebJob) -> None:
        """Stop a job: at once if it is waiting, or as soon as it can if it is being done."""
        job.stop.set()
        with self._lock:
            if job.status != "waiting":
                return
            job.error = "You stopped this one."
            job.status = "failed"
        self._tidy(job)
        self._save(job)

    def _tidy(self, job: WebJob) -> None:
        """Delete what a job that is over no longer needs: its audio, and if it came to nothing, all of it."""
        if self.workdir is None:
            return
        free_audio(job)
        if job.status == "failed" and not job.files and job.directory.is_dir():
            for path in job.directory.iterdir():
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.name != JOB_FILE:
                    path.unlink(missing_ok=True)

    def remove(self, job: WebJob) -> None:
        """Forget a job that is over and delete everything it kept."""
        with self._lock:
            if job.status in ("waiting", "running"):
                raise ValueError("Wait until this score is finished, or stop it first.")
            if any(j.status in ("waiting", "running") and j.kind == "again" and j.source == str(job.directory)
                   for j in self._jobs.values()):
                raise ValueError("Another score is being written from this one. Wait until it is finished.")
            self._jobs.pop(job.id, None)
        shutil.rmtree(job.directory, ignore_errors=True)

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
            with self._lock:
                if job.status != "waiting":  # stopped, and perhaps removed, before its turn came
                    continue
                job.status = "running"
            self._save(job)
            try:
                job.check()
                run_job(job, self.monthly_limit)
            except Exception as error:
                job.error = _explain(error)  # first: the page stops refreshing once the job has failed
                job.status = "failed"
                if job.error.startswith("Something went wrong"):
                    traceback.print_exc()
            self._tidy(job)
            self._save(job)
            self._forget_recordings()


AGENT_NOT_READY = ("The Claude agent is not set up on the computer that runs this page. Choose Quick, which works "
                   "without it.")


def _explain(error: BaseException) -> str:
    from . import piano, spending
    from .agent.make import NotSignedIn, explain
    from .audio import Refused

    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return DISK_FULL
    if isinstance(error, NotSignedIn):
        return AGENT_NOT_READY
    if isinstance(error, spending.LimitReached):
        return "This month's limit for the Claude agent is used up. Choose Quick, or wait for next month."
    if str(error) == piano.INSTALL_HINT:
        return "The piano model is not installed on the computer that runs this page. Choose another note model."

    if isinstance(error, Refused):
        return ("YouTube refused this video. Save its sound or record it on your phone, and upload the file here "
                "instead.")
    if isinstance(error, (AudioError, ValueError)):
        return str(error)
    try:
        import anthropic
    except ImportError:
        anthropic = None
    if anthropic is not None and isinstance(error, anthropic.AnthropicError):
        said = explain(error)
        refused = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError)
        if isinstance(error, refused) or not isinstance(error, anthropic.APIError):
            print(said, file=sys.stderr, flush=True)  # what to do about it is for the owner, not the reader
            return AGENT_NOT_READY
        return said
    if isinstance(error, RuntimeError):
        return str(error)
    return f"Something went wrong: {type(error).__name__}: {error}"


def run_job(job: WebJob, monthly_limit: float | None) -> None:
    """Do one job; fills in its files, headline and status."""
    def log(message: str) -> None:
        job.check()
        job.log.append(message)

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
            result = pipeline.rewrite(Path(job.source), job.directory, choices, log=log, check=job.check)
        else:
            result = pipeline.run(job.source, job.directory, choices, log=log, check=job.check)
        job.check()
        summary = result.summary
        job.files = {k: v for k, v in result.files.items() if k in DOWNLOADS}
        keep_recording(job)
        meter = summary["meter"]
        job.label = str(summary["title"])[:100] or job.label
        job.headline = (f'{summary["score"]["measures"]} bars, {meter["time_signature"]}, '
                        f'{summary["key"]}, {meter["bpm"]:.0f} bpm, {summary["pages"]} page(s).')
        if options.get("again"):
            job.notes.append(f"Written again: {options['again']}.")
        if summary.get("damaged"):
            job.notes.append(pipeline.DAMAGED)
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
    if options.get("language", "en") != "en":
        wishes.append(f"Write the summary and the caveats in {_AGENT_LANGUAGES[options['language']]}.")
    if options.get("file_name") and not options.get("title"):
        wishes.append(f'The file is called "{options["file_name"]}"; use that as the title unless '
                      "you know a better one.")
    job.check()
    # Stopping is left to `check`: once the agent has been stopped, what it still has to say may be written down.
    made = make(job.source, job.directory, wishes, options["budget"], job.log.append, monthly_limit=monthly_limit,
                check=job.check, called=options.get("file_name"))
    job.files = {k: v for k, v in made.files.items() if k in DOWNLOADS}
    keep_recording(job)
    cost = made.outcome.cost if made.outcome else None
    spent = f" Cost: ${cost:.2f} at list prices." if cost is not None else ""
    title = (made.job.settings or {}).get("title") if made.job else None
    if title or options.get("file_name"):
        job.label = str(title or options["file_name"])[:100]
    if made.finished:
        done = made.job.finished
        job.headline = f"{done['summary']} Confidence: {done['confidence']}.{spent}"
        job.notes = list(done["caveats"])
        job.status = "done"
    else:
        job.headline = f"The agent stopped early: {made.reason}.{spent}"
        if job.files:
            job.notes.append("Its last draft was saved, unreviewed.")
        job.error = "" if job.files else job.headline
        job.status = "stopped" if job.files else "failed"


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
[hidden]{display:none!important}
body{margin:0;background:var(--velvet);color:var(--paper);-webkit-text-size-adjust:100%;
font:17px/1.55 "V2S Schola","Century Schoolbook","TeX Gyre Schola",Georgia,
"Noto Serif KR","Noto Serif CJK KR","Nanum Myeongjo",AppleMyungjo,Batang,serif}
main{max-width:42rem;margin:0 auto;padding:10px 18px 80px}
a{color:var(--rosin);text-underline-offset:.2em;text-decoration-thickness:1px}
h1,.error{overflow-wrap:anywhere}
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
.top nav{display:flex;align-items:center;gap:1em}
a.language{font-size:.95rem;font-style:italic;color:var(--moss)}
.source{color:var(--moss);font-size:.88rem;overflow-wrap:anywhere;margin:0}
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
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1 1 140px}.row>.wide{flex:2 1 190px}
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
.go:disabled{opacity:.75;cursor:default}
.go,.sheet .go{display:block;width:100%;margin:1.5em 0 0;padding:.8em 1em;font:inherit;font-size:1.12rem;
font-weight:700;text-align:center;color:var(--rosin-ink);background:var(--rosin);border:0;border-radius:3px;
cursor:pointer;text-decoration:none}
details{margin-top:1.3em}.remove .hint{margin:.6em 0 0}
summary{cursor:pointer;font-style:italic;color:var(--moss)}
.sheet summary{color:var(--ink)}
.contents{list-style:none;margin:0;padding:0}
.contents a{display:block;padding:.45em 0;color:var(--paper);text-decoration:none}
.contents .row{display:flex;flex-wrap:nowrap;align-items:baseline;gap:.5em}
.contents .about{display:block;color:var(--moss);font-size:.85rem;overflow-wrap:anywhere}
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
#correct{scroll-margin-top:16rem}  /* below the player, which stays at the top */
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
@media (max-width:30rem){.where{font-size:.95rem}.switch button{padding:.45em .55em;font-size:.85rem}}
.strip{display:flex;gap:2px;height:20px;margin-top:12px;cursor:pointer;touch-action:manipulation}
.strip.dense{gap:0}
.strip i{flex:1 1 0;background:rgba(251,250,246,.13);transition:background-color .3s ease-out}
.strip i.past{background:rgba(217,160,60,.4)}.strip i.now{background:var(--rosin)}
@media (prefers-reduced-motion:reduce){.strip i{transition:none}}
.player .hint{margin:.6em 0 0;font-size:.85rem}
.player.used .hint{display:none}
audio{display:block;width:100%;margin-top:.5em}
iframe{display:block;width:calc(100% + 36px);height:80vh;max-height:80vh;
margin:0 -18px;border:0;background:var(--velvet)}
button.other{display:block;width:100%;margin-top:.6em;padding:.7em .85em;text-align:left;font:inherit;
color:var(--ink);background:none;border:1px solid var(--edge);border-radius:3px;cursor:pointer}
main>form .other,.remove .other{color:var(--paper);border-color:rgba(251,250,246,.38)}
.remove .other{color:var(--bad)}
.files ul{padding-left:1.1em}
pre{white-space:pre-wrap;word-break:break-word;max-height:22em;overflow:auto;margin:.6em 0 0;padding:12px 14px;
background:var(--deep);color:var(--moss);border-radius:3px;font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace}
/* Hangul has no italic: a browser would only slant it. */
html:lang(ko){word-break:keep-all}
html:lang(ko) :not(.brand,.brand *,.word,.language),html:lang(ko) input::placeholder{font-style:normal!important}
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
  var words = JSON.parse(document.body.dataset.words || "{}");
  function say(text) { return words[text] || text; }
  var sound = document.getElementById("sound"), frame = document.getElementById("score");
  function times(text) { return (text || "").split(" ").filter(Boolean).map(Number); }
  var written = times(sound && sound.dataset.bars), played = times(sound && sound.dataset.played);
  if (!written.length) return;
  var deck = document.getElementById("deck"), strip = document.getElementById("strip");
  var button = document.getElementById("play"), where = document.getElementById("where");
  var count = written.length, first = deck && deck.dataset.first ? Number(deck.dataset.first) : 1;
  var starts = written, boxes = [], cells = [], now = -1, running = false;
  var away = false;  // the reader has scrolled off to something else since playing began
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
    where.textContent = index < 0 ? say(count === 1 ? "{count} bar" : "{count} bars").replace("{count}", count)
      : say("Bar {number} of {last}").replace("{number}", first + index).replace("{last}", first + count - 1);
    strip.setAttribute("aria-valuenow", String(first + Math.max(0, index)));
    strip.setAttribute("aria-valuetext", where.textContent);
  }
  function mark(index) {
    if (index === now) return;
    if (now >= 0 && boxes.length) light(now, "0");
    now = index;
    show(index);
    if (now < 0 || !boxes.length) return;
    light(now, "0.3");
    reveal();
  }
  function light(index, opacity) {
    boxes[index].forEach(function (box) { box.setAttribute("fill-opacity", opacity); });
  }
  // The player lies over the top of the frame and the window's edge cuts off its foot: bring
  // the bar into the part that can be seen, by the frame's own scrolling as far as it goes and
  // then the page's. With hardly any of the score on the screen, the reader is elsewhere.
  function reveal() {
    var view = frame.contentWindow, at = frame.getBoundingClientRect().top, page = frame.contentDocument;
    var top = Math.max(0, frame.closest("main").querySelector(".player").getBoundingClientRect().bottom - at);
    var foot = Math.min(view.innerHeight, window.innerHeight - at);
    var edge = boxes[now].map(function (box) { return box.getBoundingClientRect(); })
      .filter(function (size) { return size.height > 0; })[0];
    if (!edge || foot - top < 60) return;
    if (edge.top >= top && edge.bottom <= foot) {
      if (foot - top > window.innerHeight / 2) away = false;  // only a small push: keep following
      return;
    }
    if (away) return;
    var by = edge.top - top - Math.max(8, Math.min(40, (foot - top - edge.height) / 3));
    var most = page.documentElement.scrollHeight - view.innerHeight;
    var inner = Math.max(-view.scrollY, Math.min(most - view.scrollY, by));
    view.scrollBy({top: inner, behavior: "smooth"});
    var writing = /^(INPUT|SELECT)$/.test((document.activeElement || {}).tagName);
    if (Math.abs(by - inner) > 1 && !writing) window.scrollBy({top: by - inner, behavior: "smooth"});
  }
  function tick() {
    if (sound.ended) { running = false; mark(-1); return; }
    mark(bar(sound.currentTime));
    if (sound.paused) running = false; else requestAnimationFrame(tick);
  }
  function follow() {
    if (!running) { running = true; requestAnimationFrame(tick); }
  }
  function leave() { away = true; }
  function play() {
    away = false;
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
    away = false;
    seek(starts[index]);
    mark(index);
  }
  function fit() {  // a short score takes only the room it needs
    var body = frame.contentDocument && frame.contentDocument.body;
    if (body && body.querySelector("svg")) frame.style.height = Math.ceil(body.getBoundingClientRect().height) + "px";
  }
  function ready() {
    fit();
    var page = frame && frame.contentDocument, measures = page ? page.querySelectorAll("g.measure") : [];
    // The page may hold the score twice, for wide and narrow screens: one of them is shown.
    ["touchmove", "wheel"].forEach(function (name) {
      frame.contentWindow.addEventListener(name, leave, {passive: true});
    });
    if (boxes.length || !measures.length || measures.length % count) return;
    measures.forEach(function (measure, nth) {
      var index = nth % count, hidden = measure.closest(".page"), was = hidden.style.display;
      hidden.style.display = "block";  // a hidden drawing has no sizes
      var size = measure.getBBox(), box = page.createElementNS("http://www.w3.org/2000/svg", "rect");
      hidden.style.display = was;
      box.setAttribute("x", size.x); box.setAttribute("y", size.y);
      box.setAttribute("width", size.width); box.setAttribute("height", size.height);
      box.setAttribute("fill", "#d9a03c"); box.setAttribute("fill-opacity", "0");
      box.style.stroke = "none";  // Verovio's style outlines every rect
      box.setAttribute("pointer-events", "all");
      measure.insertBefore(box, measure.firstChild);
      measure.style.cursor = "pointer";
      measure.addEventListener("click", function () { go(index); play(); });
      (boxes[index] = boxes[index] || []).push(box);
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
        if (on) deck.parentNode.classList.add("used");
        button.setAttribute("aria-label", say(on ? "Pause" : "Play"));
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
    window.addEventListener("resize", fit);
    ["touchmove", "wheel"].forEach(function (name) { window.addEventListener(name, leave, {passive: true}); });
    if (frame.contentDocument && frame.contentDocument.readyState === "complete") ready();
  }
})();
"""

# The form, sent by script so that the page can show how much of the recording has gone out, and
# keeps what was chosen when the server refuses it. Without it the form is sent the plain way.
_SEND = """
(function () {
  var words = JSON.parse(document.body.dataset.words || "{}");
  function say(text) { return words[text] || text; }
  var form = document.getElementById("new"), button = form.querySelector(".go"), label = button.textContent;
  function back(message) {
    var line = form.querySelector(".error") || form.insertBefore(document.createElement("p"), form.firstChild);
    line.className = "error";
    line.setAttribute("role", "alert");
    line.textContent = message;
    button.disabled = false;
    button.textContent = label;
    line.scrollIntoView({block: "center"});
  }
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (button.disabled) return;
    var chosen = document.getElementById("file").files[0];
    if (chosen && chosen.size > Number(form.dataset.most)) {
      back(say("That file is too large. Send a shorter recording, or only its sound."));
      return;
    }
    var request = new XMLHttpRequest(), body = new FormData(form);
    button.disabled = true;
    button.textContent = say("Sending...");
    request.upload.addEventListener("progress", function (sent) {
      if (sent.lengthComputable) {
        button.textContent = say("Sending...") + " " + Math.floor(100 * sent.loaded / sent.total) + "%";
      }
    });
    request.addEventListener("load", function () {
      if (request.status < 400) { location.href = request.responseURL; return; }
      var page = new DOMParser().parseFromString(request.responseText, "text/html");
      var said = page.querySelector(".error") || page.querySelector("main p");
      back(said ? said.textContent : say("That did not work. Try again."));
    });
    request.addEventListener("error", function () {
      back(say("The connection was lost before everything was sent. Try again."));
    });
    request.open("POST", form.action);
    request.send(body);
  });
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) { button.disabled = false; button.textContent = label; }
  });
})();
"""
# A page of a job still running, kept up to date: a refresh by the browser would end on the
# browser's own error page when the phone has no signal for a moment.
_WAIT = """
(function () {
  var words = JSON.parse(document.body.dataset.words || "{}");
  function say(text) { return words[text] || text; }
  var timer = 0, asking = false;
  function later() { clearTimeout(timer); timer = setTimeout(ask, 3000); }
  function ask() {
    if (asking) return;
    asking = true;
    clearTimeout(timer);
    fetch(location.href, {cache: "no-store"}).then(function (answer) {
      return answer.text().then(function (text) {
        var page = new DOMParser().parseFromString(text, "text/html");
        if (answer.status >= 500) throw new Error("later");
        if (answer.redirected || !page.getElementById("waiting")) { location.reload(); return; }
        var open = Array.from(document.querySelectorAll("details")).map(function (one) { return one.open; });
        document.querySelector("main").replaceWith(document.adoptNode(page.querySelector("main")));
        document.querySelectorAll("details").forEach(function (one, at) { if (at in open) one.open = open[at]; });
        asking = false;
        later();
      });
    }).catch(function () {
      var state = document.querySelector(".state span");
      if (state) state.textContent = say("No connection. Trying again...");
      asking = false;
      later();
    });
  }
  document.addEventListener("visibilitychange", function () { if (!document.hidden) ask(); });
  window.addEventListener("online", ask);
  later();
})();
"""


def _hash(script: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'"


_SCRIPT_HASHES = " ".join(map(_hash, (_FOLLOW, _SEND, _WAIT)))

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
    meta = f'<noscript><meta http-equiv="refresh" content="{refresh}"></noscript>' if refresh else ""
    header = ('<header class="top"><a class="brand" href="/">' + _incipit(2.6, False) + "<span>video2sheet</span></a>"
              + "<nav>" + _language_link()
              + f'<form method="post" action="/logout"><button class="quiet">{t("Sign out")}</button></form>'
              + "</nav></header>"
              ) if top else ""
    words = f' data-words="{html.escape(strings.words())}"' if strings.words() else ""
    fonts = "".join(f'<link rel="preload" href="/assets/{name}" as="font" type="font/woff2" crossorigin>'
                    for name in FONTS[:2])
    return (
        f"<!doctype html><html lang=\"{strings.language()}\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<meta name=\"theme-color\" content=\"{VELVET}\"><link rel=\"manifest\" href=\"/manifest.webmanifest\">"
        "<link rel=\"icon\" href=\"/icon-192.png\"><link rel=\"apple-touch-icon\" href=\"/apple-touch-icon.png\">"
        f"{fonts}<meta name=\"robots\" content=\"noindex\">{meta}<title>{html.escape(title)} · video2sheet</title>"
        f"<style>{_STYLE}</style></head><body{words}>"
        f"<main>{header}{body}</main></body></html>"
    ).encode()


def _message_page(title: str, message: str) -> bytes:
    return _page(t(title), f'<p>{t(message)}</p><p><a href="/">{t("Back")}</a></p>')


def _language_link() -> str:
    code, name = next((code, name) for code, name in strings.LANGUAGES.items() if code != strings.language())
    return f'<a class="language" href="?lang={code}" lang="{code}" hreflang="{code}">{name}</a>'


def _name(job: WebJob) -> str:
    """What to call a job: its title, or for a link whose title is not known yet, that it is a video."""
    return t("YouTube video") if re.match(r"https?://([\w-]+\.)*(youtube\.com|youtu\.be)/", job.label) else job.label


def _ago(then: float) -> str:
    """How long ago that was: the page cannot know which time zone it is read in."""
    minutes = max(0, int(time.time() - then)) // 60
    if minutes < 1:
        return t("just now")
    if minutes < 60:
        return t("{count} min ago", count=minutes)
    if minutes < 24 * 60:
        return t("{count} h ago", count=minutes // 60)
    days = minutes // (24 * 60)
    return t("yesterday") if days == 1 else t("{count} days ago", count=days)


def _login_page(message: str = "") -> bytes:
    error = f'<p class="error">{html.escape(t(message))}</p>' if message else ""
    return _page(t("Sign in"), f"""{_incipit(7.5, True)}
<h1 class="word">video2sheet</h1>
<p class="lede">{t("Sheet music from a video link or a recording.")}</p>
<form class="sheet" method="post" action="/login">
{error}<label for="password">{t("Password")}</label>
<input id="password" name="password" type="password" autocomplete="current-password" required autofocus>
<label class="choice"><input type="checkbox" name="remember" value="1" checked>
<span>{t("Keep me signed in on this device for 30 days")}</span></label>
<button type="submit" class="go">{t("Sign in")}</button></form><p>{_language_link()}</p>""", top=False)


def _key_choices(chosen: str = "") -> str:
    return "".join(f'<option value="{key}"{" selected" if key == chosen else ""}>{t(key)}</option>' for key in KEYS)


def _home_page(jobs: list[WebJob], spending_line: str, message: str = "", instrument: str = "piano") -> bytes:
    from . import glyphs

    error = f'<p class="error">{html.escape(t(message))}</p>' if message else ""
    instruments = "".join(
        f'<label><input type="radio" name="instrument" value="{name}"{" checked" if name == instrument else ""}>'
        f'<span>{html.escape(t(label))}</span></label>'
        for name, label in INSTRUMENTS.items()
    )
    times = "".join(
        f'<label><input type="radio" name="time_signature" value="{one}"><span>{glyphs.time_signature(one, 2.2)}</span>'
        "</label>"
        for one in TIME_SIGNATURES
    )
    rows = "".join(
        f'<li><a href="/jobs/{j.id}"><span class="row"><span class="name">{html.escape(_name(j))}</span>'
        f'<span class="lead" aria-hidden="true"></span><em class="{j.status}">{t(_STATES[j.status])}</em></span>'
        f'<span class="about">{html.escape(_about(j))}</span></a></li>'
        for j in jobs
    ) or f'<li class="none">{t("Nothing yet. The scores you make are listed here.")}</li>'
    return _page(t("Make sheet music"), f"""
<h1>{t("Make sheet music")}</h1>
<p class="lede">{t("From a video link or a recording.")}</p>
<form class="sheet" id="new" method="post" action="/jobs" enctype="multipart/form-data"
data-most="{MAX_UPLOAD_BYTES}">
{error}
<label for="link">{t("YouTube link")}</label>
<input id="link" name="link" type="text" inputmode="url" autocomplete="off"
placeholder="{t("Paste the link here (https://youtu.be/...)")}">
<label for="file">{t("Or a recording")}</label>
<input id="file" name="file" type="file" accept="audio/*,video/*">
<fieldset><legend>{t("Written for")}</legend><div class="seg">{instruments}</div></fieldset>
<fieldset><legend>{t("Time signature")}</legend><div class="chips">
<label class="auto"><input type="radio" name="time_signature" value="" checked><span>{t("Work it out")}</span></label>
{times}</div></fieldset>
<p class="hint">{t("If you know the time signature, choose it: the bar lines come out right far more often, "
                   "above all for a violin alone.")}</p>
<button type="submit" class="go">{t("Make the score")}</button>

<details><summary>{t("More options")}</summary>
<fieldset><legend>{t("How")}</legend>
<label class="choice"><input type="radio" name="kind" value="quick" checked>
<span>{t("Quick: one pass, free, a minute or two")}</span></label>
<label class="choice"><input type="radio" name="kind" value="make">
<span>{t("With the Claude agent: it checks the pages and tries again where they look wrong (slower; uses your "
         "Claude API credit)")}</span></label>
</fieldset>
<div class="row">
<div><label for="budget">{t("Most the agent may spend ($)")}</label>
<input id="budget" name="budget" type="number" min="0.5" step="0.5" value="1"></div>
<div><label for="model">{t("Note model")}</label><select id="model" name="model">
<option value="auto">{t("Best for the score")}</option><option value="piano">{t("Piano recordings")}</option>
<option value="general">{t("Any instrument")}</option>
</select></div></div>
<h2>{t("What you already know")}</h2>
<div class="row">
<div><label for="bpm">{t("Beats per minute")}</label>
<input id="bpm" name="bpm" type="number" min="30" max="300"></div>
<div><label for="key">{t("Key")}</label><select id="key" name="key"><option value="">{t("Work it out")}</option>
{_key_choices()}</select></div>
</div>
<div class="row">
<div><label for="start">{t("Start at")}</label><input id="start" name="start" type="text" placeholder="0:30"></div>
<div><label for="end">{t("Stop at")}</label><input id="end" name="end" type="text" placeholder="2:15"></div>
</div>
<label for="title">{t("Title")}</label>
<input id="title" name="title" type="text" placeholder="{t("the video's title")}">
<label for="hint">{t("Anything else the agent should know")}</label>
<input id="hint" name="hint" type="text" placeholder="{t("e.g. a slow waltz, played with a lot of rubato")}">
</details>
<p class="hint">{t("Only transcribe music you have the right to: your own playing, public-domain works, or recordings "
                   "whose owner allows it.")}</p>
</form>
<p class="small">{html.escape(t(spending_line))}</p>
<h2>{t("Recent scores")}</h2><ul class="contents">{rows}</ul><script>{_SEND}</script>""")


def _again_words(job: WebJob) -> str:
    return "; ".join(t(part) for part in str(job.options.get("again") or "").split("; ") if part)


def _about(job: WebJob) -> str:
    """Under a score's title in the list: how it differs from the one it was written from, and its age."""
    return ", ".join(part for part in (_again_words(job), _ago(job.created)) if part)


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
        items.append(f'<span class="key">{html.escape(t(key))}</span>')
    if isinstance(bars, list) and bars:
        size = t("{count} bars" if len(bars) > 1 else "{count} bar", count=len(bars))
        if isinstance(pages, int) and pages > 0:
            size += ", " + t("{count} pages" if pages > 1 else "{count} page", count=pages)
        items.append(f'<span class="size">{size}</span>')
    return f'<div class="score-line">{"".join(items)}</div>' if items else ""


def _said(job: WebJob, text: str) -> str:
    """A line of a job in the page's language. The agent writes its own: those are left as they are."""
    return t(text) if job.kind != "make" or text in strings.KOREAN or text.startswith("Budget lowered") else text


def _job_page(job: WebJob, ahead: int, problem: str = "") -> bytes:
    """A job's page; `problem` is what was wrong with a form sent from it."""
    from . import glyphs

    running = job.status in ("waiting", "running")
    state = {
        "waiting": t("Waiting for {count} job(s) ahead of it.", count=ahead) if ahead else t("Starting..."),
        "running": t("Working... this page refreshes by itself. Transcribing takes about as long as the music."),
        "done": t("Done."),
        "stopped": t("Stopped early."),
        "failed": t("It did not work."),
    }[job.status]
    summary = _summary(job) if job.status in ("done", "stopped") else {}
    line = _score_line(summary)
    name = _name(job)
    parts = [f'<p class="back"><a href="/">&larr; {t("Make another")}</a></p>', f"<h1>{html.escape(name)}</h1>"]
    if name != job.label:
        parts.append(f'<p class="source">{html.escape(job.label)}</p>')
    parts.append(line)
    if job.status != "done" or not (line or job.headline):
        held = glyphs.symbol(glyphs.FERMATA, 0.9) if running else ""  # a fermata: hold on
        parts.append(f'<p class="state">{held}<span>{html.escape(state)}</span></p>')
        if job.headline:
            parts.append(f"<p>{html.escape(t(job.headline))}</p>")
    elif job.headline and (job.kind == "make" or not line):  # a quick job's headline repeats the first line
        parts.append(f'<p class="state">{html.escape(t(job.headline))}</p>')
    if running and job.stop.is_set():
        parts.append(f'<p class="hint">{t("Stopping... this can take a moment.")}</p>')
    elif running:
        parts.append(f'<form method="post" action="/jobs/{job.id}/stop"><button class="other">{t("Stop")}</button>'
                     "</form>")
    if job.error and job.error != job.headline:
        parts.append(f'<p class="error">{html.escape(t(job.error))}</p>')
    if job.notes:
        notes = "".join(f"<li>{html.escape(_said(job, note))}</li>" for note in job.notes)
        parts.append(f'<ul class="notes">{notes}</ul>')
    if "pdf" in job.files:
        parts.append(f'<a class="go" href="/jobs/{job.id}/pdf">{t("Open the sheet music (PDF)")}</a>')
    shown = "html" in job.files and not running  # the score, under the player
    if "audio" in job.files and not shown:
        parts.append(f'<p class="hint">{t("Listen to the score as written and compare it with the recording:")}</p>'
                     f'<audio controls preload="none" src="/jobs/{job.id}/audio"></audio>')
    if shown:
        starts = _bar_times(job) if "audio" in job.files else None
        played = _bar_times(job, "recording_s") if starts and "original" in job.files else None
        if played is not None and len(played) != len(starts):
            played = None
        if "audio" in job.files:
            if played:
                hint = t("Play the score as written or the recording, and switch between them: the other goes on "
                        "from the same place in the bar. The bar being played is marked; tap a bar to play it.")
            elif starts:
                hint = t("Listen to the score as written and compare it with the recording. The bar being played is "
                        "marked; tap a bar to play from there.")
            else:
                hint = t("Listen to the score as written and compare it with the recording:")
            bars = f' data-bars="{" ".join(f"{start:g}" for start in starts)}"' if starts else ""
            deck = ""
            if starts:
                switch = ""
                if played:
                    bars += (f' data-played="{" ".join(f"{start:g}" for start in played)}"'
                             f' data-score="/jobs/{job.id}/audio" data-recording="/jobs/{job.id}/original"')
                    switch = (f'<div class="switch" id="source" role="group" aria-label="{t("What to play")}">'
                              f'<button type="button" data-source="score" aria-pressed="true">{t("The score")}</button>'
                              f'<button type="button" data-source="recording" aria-pressed="false">'
                              f'{t("The recording")}</button></div>')
                deck = (f'<div class="deck" id="deck" data-first="{_first_bar(summary)}" hidden>'
                        f'<button type="button" class="play" id="play" aria-label="{t("Play")}">{_PLAY}</button>'
                        f'<p class="where" id="where">{t("{count} bars", count=len(starts))}</p>{switch}</div>'
                        f'<div class="strip" id="strip" role="slider" tabindex="0" aria-label="{t("Bar")}" '
                        "hidden></div>")
            parts.append(f'<div class="player">{deck}<p class="hint">{hint}</p>'
                         f'<audio id="sound" controls preload="none" src="/jobs/{job.id}/audio"{bars}></audio></div>')
        parts.append(f'<iframe id="score" src="/jobs/{job.id}/html" title="{t("The score")}"></iframe>')
        if starts:
            parts.append(f"<script>{_FOLLOW}</script>")
    if job.status == "done" and job.kind != "make" and (job.others or summary):
        parts.append('<section class="sheet" id="correct">')
        if problem:
            parts.append(f'<p class="error" role="alert">{html.escape(t(problem))}</p>')
        if job.others:
            buttons = "".join(
                f'<button name="other" value="{number}" class="other">{html.escape(t(other["label"]))}</button>'
                for number, other in enumerate(job.others)
            )
            hint = t("Write it again with the beats or bar lines placed another way. It takes a few seconds; nothing "
                     "is downloaded again.")
            parts.append(f'<h2>{t("Bar lines in the wrong place?")}</h2><p class="hint">{hint}</p>'
                         f'<form method="post" action="/jobs/{job.id}/again#correct">{buttons}</form>'
                         f"{_realign_form(job)}")
        parts.append((_correct_form(job, summary) if summary else "") + "</section>")
    others = "".join(
        f'<li><a href="/jobs/{job.id}/{key}" download>{html.escape(t(label))}</a></li>'
        for key, label in DOWNLOADS.items()
        if key in job.files and key not in ("pdf", "html", "original")
    )
    if others:
        parts.append(f'<details class="files"><summary>{t("Other files")}</summary><ul>{others}</ul></details>')
    if job.log:
        progress = html.escape("\n".join(_said(job, line) for line in job.log[-200:]))
        parts.append(f'<details{" open" if running else ""}><summary>{t("Progress")}</summary>'
                     f"<pre>{progress}</pre></details>")
    if not running:
        hint = t("Its files are deleted from the computer that runs this page. This cannot be undone.")
        parts.append(f'<details class="remove"><summary>{t("Remove this score")}</summary><p class="hint">{hint}</p>'
                     f'<form method="post" action="/jobs/{job.id}/remove"><button class="other">{t("Remove it")}'
                     '</button></form></details>')
    if running:  # outside <main>, which the script replaces
        parts.append(f'</main><script id="waiting">{_WAIT}</script><main hidden>')
    return _page(name, "".join(parts), refresh=3 if running else None)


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
    options = "".join(f'<option value="{beats}">{t(_moved_words(beats))}</option>' for beats in choices)
    first, last = starts[0][0], starts[-1][0]
    return (
        f'<form method="post" action="/jobs/{job.id}/again#correct"><p class="hint">'
        + t("Right at first, but out of step from some bar on (often after a long held note)? Move the bar lines from "
            "that bar on. Each line of the score starts with the number of its first bar.")
        + f'</p><div class="row"><div><label for="bar">{t("From bar")}</label><input id="bar" name="bar" type="number" '
        f'inputmode="numeric" min="{first}" max="{last}" required></div><div class="wide">'
        f'<label for="beats">{t("Bar lines")}</label>'
        f'<select id="beats" name="beats">{options}</select></div></div>'
        f'<button class="other">{t("Write it again with these bar lines")}</button></form>'
    )


def _correct_form(job: WebJob, summary: dict) -> str:
    """The time signature, key and title as written, to put right what is wrong."""
    meter = summary.get("meter") if isinstance(summary.get("meter"), dict) else {}
    shown, key = meter.get("time_signature"), summary.get("key")
    times = "".join(f'<option value="{one}"{" selected" if one == shown else ""}>{one}</option>'
                    for one in dict.fromkeys([*TIME_SIGNATURES, *([shown] if shown else [])]))
    return (
        f'<h2>{t("Something else to correct?")}</h2>'
        f'<p class="hint">{t("Change what is wrong, and it is written again in a few seconds.")}</p>'
        f'<form method="post" action="/jobs/{job.id}/again#correct"><div class="row">'
        f'<div><label for="time_signature">{t("Time signature")}</label>'
        f'<select id="time_signature" name="time_signature">{times}</select></div>'
        f'<div><label for="key">{t("Key")}</label><select id="key" name="key">{_key_choices(str(key))}</select></div>'
        f'</div><label for="title">{t("Title")}</label><input id="title" name="title" type="text" maxlength="120" '
        f'value="{html.escape(job.label)}"><button class="other">{t("Write it again")}</button></form>'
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


def _clean(text: str) -> str:
    """One line of text without control characters, which a score cannot hold."""
    text = unicodedata.normalize("NFC", text)
    return " ".join("".join(" " if unicodedata.category(c) in ("Cc", "Cs") else c for c in text).split())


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
    key = (fields.get("key") or "").strip()[:40]
    start, end = (parse_time((fields.get(name) or "").strip()[:40] or None) for name in ("start", "end"))
    if start is not None and end is not None and end <= start:
        raise ValueError("The end time must be later than the start time.")
    return {
        "kind": kind,
        "model": model,
        "time_signature": time_signature,
        "bpm": _number(fields.get("bpm"), 30, 300, "Beats per minute"),
        "key": parse_key(key).name if key else None,
        "title": _clean(fields.get("title") or "")[:120] or None,
        "hint": (fields.get("hint") or "").strip()[:500] or None,
        "arrangement": arrangement,
        "start": start,
        "end": end,
        "budget": budget,
    }


def _shared_link(text: str) -> str:
    """The link in what a phone shares or someone types: "A title https://youtu.be/...", or a
    link without its https://."""
    found = re.search(r"https?://[^\s<>\"']+", text, re.IGNORECASE)
    if found:
        return found.group(0)
    bare = re.search(r"(?<![\w.@/])(?:(?:www|m|music)\.)?(?:youtube\.com|youtu\.be)/[^\s<>\"']+", text, re.IGNORECASE)
    return f"https://{bare.group(0)}" if bare else text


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
            if payload or filename:  # a browser sends an empty name when no file was chosen
                upload = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, upload


def _download_name(title: str, suffix: str) -> str:
    """The name to save a file under, for the Content-Disposition header: the score's title."""
    name = re.sub(r'[\x00-\x1f\x7f/\\:*?"<>|]+', " ", title).strip(" .")[:80]
    return f"; filename*=UTF-8''{urllib.parse.quote(name + suffix, safe='')}" if name else ""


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
        line = "".join(c if c.isprintable() else f"\\x{ord(c):02x}" for c in format % args)
        sys.stderr.write(f"{self.log_date_time_string()} {line}\n")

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
        # Each proxy appends the address it saw; the last public one was seen by a proxy
        # we trust, while earlier ones may have been written by the visitor.
        for address in reversed((self.headers.get("X-Forwarded-For") or "").split(",")):
            address = address.strip()
            if address and not _private(address):
                return address
        # Only where no proxy named the visitor itself: a visitor can write this header too.
        return (self.headers.get("CF-Connecting-IP") or "").strip() or peer

    def _token(self, cookie: str = COOKIE) -> str | None:
        for item in (self.headers.get("Cookie") or "").split(";"):
            name, _, value = item.strip().partition("=")
            if name == cookie:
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
            f"script-src {_SCRIPT_HASHES}; frame-ancestors 'self'; form-action 'self'",
        )
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _redirect(self, where: str, headers=()) -> None:
        self._send(HTTPStatus.SEE_OTHER, b"", headers=[("Location", where), *headers])

    def _cookie(self, value: str, max_age: int, name: str = COOKIE) -> tuple[str, str]:
        secure = "; Secure" if self.headers.get("X-Forwarded-Proto", "").lower() == "https" else ""
        return ("Set-Cookie", f"{name}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}{secure}")

    def _discard_body(self) -> None:
        """Read what is being sent and drop it: a browser shows no answer that comes before it is done sending."""
        length = self.headers.get("Content-Length") or "0"
        left = int(length) if re.fullmatch(r"[0-9]{1,15}", length) else 0
        if left > MAX_UPLOAD_BYTES + 1_000_000:
            return
        while left > 0:
            piece = self.rfile.read(min(left, 65536))
            if not piece:
                return
            left -= len(piece)

    def _body(self, most: int = MAX_UPLOAD_BYTES + 1_000_000) -> bytes | None:
        length = self.headers.get("Content-Length") or "0"
        if not re.fullmatch(r"[0-9]{1,15}", length):
            self._send(HTTPStatus.BAD_REQUEST, _message_page("Not found", "The form could not be read."))
            return None
        length = int(length)
        if length > most:
            self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, _message_page(
                "Too large", "That file is too large. Send a shorter recording, or only its sound."))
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

    def _speak(self) -> None:
        """The page's language for this request: the one chosen here, or else the browser's."""
        chosen = self._token(LANGUAGE)
        strings.speak(chosen if chosen in strings.LANGUAGES
                      else strings.preferred(self.headers.get("Accept-Language")))

    # -- routes

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self._speak()
        path, query = urllib.parse.urlsplit(self.path)[2:4]
        chosen = urllib.parse.parse_qs(query).get("lang", [""])[0]
        if chosen in strings.LANGUAGES:  # the link to the page in the other language
            page = re.match(r"/jobs/[0-9a-f]{12}(?![0-9a-f])", path)
            return self._redirect(page.group(0) if page else "/", [self._cookie(chosen, DEVICE_SECONDS, LANGUAGE)])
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
            return self._send(HTTPStatus.NOT_FOUND, _message_page("Not found", "No such job."))
        if match.group(2) is None:
            return self._send(HTTPStatus.OK, _job_page(job, self.server.jobs.ahead_of(job)))
        key = match.group(2)
        if key in ("again", "stop", "remove"):  # reloaded, or opened from the history: these are only for forms
            return self._redirect(f"/jobs/{job.id}")
        file = job.files.get(key) if key in DOWNLOADS else None
        if file is None or not file.is_file():
            return self._send(HTTPStatus.NOT_FOUND, _message_page("Not found", "No such file."))
        content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if file.suffix == ".musicxml":
            content_type = "application/vnd.recordare.musicxml+xml"
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        inline = key in ("html", "pdf", "audio", "original")  # the PDF opens in the browser, sound plays in the page
        headers = [("Content-Disposition", f'{"inline" if inline else "attachment"}; filename="{file.name}"'
                    + _download_name(job.label, file.suffix)),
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
        self._speak()
        try:
            self._post()
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception:
            traceback.print_exc()
            self.close_connection = True
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR,
                       _message_page("Something went wrong", "Something went wrong here."))

    def _post(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/login":
            body = self._body(10_000)
            if body is None:
                return None
            device = self._token(DEVICE)
            known = self.server.gate.known(device)
            client = f"device {device}" if known else self._client()
            wait = self.server.gate.locked(client, known)
            if wait:
                return self._send(HTTPStatus.TOO_MANY_REQUESTS,
                                  _login_page(f"Too many wrong passwords. Try again in {wait // 60 + 1} minute(s)."))
            form = urllib.parse.parse_qs(body.decode("utf-8", errors="replace"))
            password = form.get("password", [""])[0]
            remember = form.get("remember", [""])[0] == "1"
            token = self.server.gate.sign_in(client, password, remember, known)
            if token is None:
                time.sleep(1.0)  # slows guessing down further
                return self._send(HTTPStatus.UNAUTHORIZED, _login_page("Wrong password."))
            return self._redirect("/", [self._cookie(device if known else self.server.gate.new_device(),
                                                    DEVICE_SECONDS, DEVICE),
                                       self._cookie(token, REMEMBER_SECONDS if remember else SESSION_SECONDS)])
        if path == "/logout":
            self.server.gate.sign_out(self._token())
            return self._redirect("/", [self._cookie("", 0)])
        if not self._signed_in():
            self._discard_body()
            return self._redirect("/")
        again = re.fullmatch(r"/jobs/([0-9a-f]{12})/again", path)
        remove = re.fullmatch(r"/jobs/([0-9a-f]{12})/remove", path)
        if remove:
            job = self.server.jobs.get(remove.group(1))
            try:
                if job is not None:
                    self.server.jobs.remove(job)
            except ValueError as error:
                return self._send(HTTPStatus.BAD_REQUEST, self._home(str(error)))
            return self._redirect("/")
        stop = re.fullmatch(r"/jobs/([0-9a-f]{12})/stop", path)
        if stop and self.server.jobs.get(stop.group(1)):
            self.server.jobs.stop(self.server.jobs.get(stop.group(1)))
            return self._redirect(f"/jobs/{stop.group(1)}")
        if path != "/jobs" and again is None:
            return self._send(HTTPStatus.NOT_FOUND, _message_page("Not found", "Not found."))
        body = self._body()
        if body is None:
            return None
        try:
            self.server.jobs.check_room()  # before the upload is written
            job = self._new_job(body) if again is None else self._again(again.group(1), body)
            try:
                self.server.jobs.add(job)
            except ValueError:
                shutil.rmtree(job.directory, ignore_errors=True)
                raise
        except (ValueError, AudioError) as error:
            asked = self.server.jobs.get(again.group(1)) if again else None
            page = (_job_page(asked, 0, str(error)) if asked is not None and asked.status == "done"
                    else self._home(str(error)))
            return self._send(HTTPStatus.BAD_REQUEST, page)
        # A browser keeps the form's "#correct" in the new address unless it is given another.
        return self._redirect(f"/jobs/{job.id}" + ("#top" if again else ""))

    def _again(self, job_id: str, body: bytes) -> WebJob:
        """A job that writes a finished quick job's score again, with one of the other placings
        of the beats and bar lines it offered."""
        earlier = self.server.jobs.get(job_id)
        form = urllib.parse.parse_qs(body.decode("utf-8", errors="replace"))
        if "bar" in form:
            return self._realign(earlier, form)
        if "time_signature" in form:
            return self._correct(earlier, form)
        number = form.get("other", [""])[0]
        offered = earlier.others if earlier and earlier.status == "done" else []
        other = offered[int(number)] if re.fullmatch("[0-9]{1,3}", number) and int(number) < len(offered) else None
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

    def _correct(self, earlier: WebJob | None, form: dict) -> WebJob:
        """A job that writes a finished score again in another time signature or key, or with another title."""
        summary = _summary(earlier) if earlier and earlier.status == "done" and earlier.kind != "make" else {}
        if not summary:
            raise ValueError("That score can no longer be written again; make it again from the start.")
        options, changed = dict(earlier.options), []
        time_signature = form["time_signature"][0]
        if time_signature != summary["meter"]["time_signature"]:
            if time_signature not in TIME_SIGNATURES:
                raise ValueError("Unknown time signature.")
            # The readings are ranked anew, so a choice made among the old ones no longer means anything.
            options.update(time_signature=time_signature, reading=0, move=0, realign=[])
            changed.append(time_signature)
        key = parse_key(form["key"][0]).name if form.get("key") else summary["key"]
        if key != summary["key"]:
            options["key"] = key
            changed.append(key)
        title = _clean(form.get("title", [""])[0])[:120]
        if title and title != _clean(earlier.label):
            options["title"] = title
            changed.append("new title")
        if not changed:
            raise ValueError("Change the time signature, the key or the title first.")
        new_id = secrets.token_hex(6)
        options["again"] = "; ".join(changed)
        return WebJob(new_id, "again", title or earlier.label, str(earlier.directory), self.server.workdir / new_id,
                      options)

    def _new_job(self, body: bytes) -> WebJob:
        from .audio import is_url

        fields, upload = _parse_multipart(self.headers.get("Content-Type", ""), body)
        options = {**_form_options(fields, self.server.max_budget), "language": strings.language()}
        job_id = secrets.token_hex(6)
        directory = self.server.workdir / job_id
        link = (fields.get("link") or "").strip()
        if upload is not None:
            name, data = upload
            if not data:
                raise ValueError("That file is empty. Choose the recording again.")
            if len(data) > MAX_UPLOAD_BYTES:
                raise ValueError(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
            suffix = Path(name).suffix.lower()
            if suffix not in AUDIO_SUFFIXES:
                raise ValueError(f"Give an audio or video file ({', '.join(sorted(AUDIO_SUFFIXES))}).")
            directory.mkdir(parents=True, exist_ok=True)
            source = directory / f"recording{suffix}"
            try:
                source.write_bytes(data)
            except OSError as error:
                shutil.rmtree(directory, ignore_errors=True)
                print(f"Could not keep an upload: {error}", file=sys.stderr)
                raise ValueError("The recording could not be saved: the disk of the computer that runs this page "
                                 "is full.") from None
            label = Path(name).name[:100] or source.name
            called = _clean(Path(name.replace("\\", "/")).stem.replace("_", " "))[:120] or None
            if options["kind"] == "make":
                options["file_name"] = called
            elif not options["title"]:
                options["title"] = called
            source_text = str(source)
        elif link:
            link = _shared_link(link)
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
