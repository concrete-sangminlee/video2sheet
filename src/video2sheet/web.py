"""video2sheet serve: a web page for making sheet music, behind a password.

The page runs where it is started (your computer, or a server you rent), with that
machine's note models, ffmpeg and Claude sign-in. Nobody can start a job without the
password, which is read from an environment variable and never written anywhere.

Safety:
- the password is compared in constant time; five wrong tries from one address lock
  that address out for 15 minutes, and 30 wrong tries in an hour lock everyone out;
- a sign-in lasts 12 hours, in a cookie scripts cannot read and other sites cannot send;
- one job runs at a time, and a few more may wait;
- `make` jobs keep to their budget and to the monthly limit (spending.py);
- only the files a job made can be downloaded.
"""

from __future__ import annotations

import email.parser
import email.policy
import hashlib
import hmac
import html
import ipaddress
import mimetypes
import os
import queue
import re
import secrets
import sys
import threading
import time
import traceback
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PASSWORD_VARIABLE = "V2S_WEB_PASSWORD"
MIN_PASSWORD_LENGTH = 8
SESSION_SECONDS = 12 * 3600
LOCK_AFTER = 5  # wrong passwords from one address
LOCK_SECONDS = 15 * 60
OVERALL_LIMIT = 30  # wrong passwords from anywhere in an hour
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_WAITING = 3
COOKIE = "v2s_session"
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".webm", ".mkv", ".mov"}
TIME_SIGNATURES = ("2/4", "3/4", "4/4", "6/8", "9/8", "12/8", "2/2", "3/8")
DOWNLOADS = {  # file key -> label, in the order shown
    "pdf": "Sheet music (PDF)",
    "musicxml": "MusicXML (open in MuseScore, Sibelius, Dorico, Finale)",
    "midi": "MIDI of the score",
    "html": "Web page of the score",
    "report": "Agent's report",
    "performance_midi": "MIDI as played",
}


class Gate:
    """The password, the sign-ins it has given out, and the wrong tries."""

    def __init__(self, password: str, clock=time.monotonic):
        self._digest = hashlib.sha256(password.encode("utf-8")).digest()
        self._sessions: dict[str, float] = {}
        self._failures: dict[str, list[float]] = {}
        self._all_failures: list[float] = []
        self._lock = threading.Lock()
        self._clock = clock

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

    def sign_in(self, client: str, password: str) -> str | None:
        """A session token for the right password; None (and one more wrong try) otherwise."""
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
            token = secrets.token_urlsafe(32)
            self._sessions = {t: until for t, until in self._sessions.items() if until > now}
            self._sessions[token] = now + SESSION_SECONDS
            return token

    def valid(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            until = self._sessions.get(token)
            return until is not None and until > self._clock()

    def sign_out(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)


@dataclass
class WebJob:
    id: str
    kind: str  # quick or make
    label: str  # the link, or the uploaded file's name
    source: str
    directory: Path
    options: dict
    status: str = "waiting"  # waiting, running, done, stopped, failed
    log: list[str] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)
    headline: str = ""
    notes: list[str] = field(default_factory=list)  # caveats and other things to know
    error: str = ""
    created: float = field(default_factory=time.time)


class Jobs:
    """Runs jobs one at a time, in the order they came in."""

    def __init__(self, monthly_limit: float | None):
        self.monthly_limit = monthly_limit
        self._jobs: dict[str, WebJob] = {}
        self._queue: queue.Queue[WebJob] = queue.Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._work, name="video2sheet-jobs", daemon=True).start()

    def add(self, job: WebJob) -> None:
        with self._lock:
            if sum(j.status == "waiting" for j in self._jobs.values()) >= MAX_WAITING:
                raise ValueError("Too many jobs are waiting already. Try again when one has finished.")
            self._jobs[job.id] = job
        self._queue.put(job)

    def get(self, job_id: str) -> WebJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, count: int = 10) -> list[WebJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:count]

    def ahead_of(self, job: WebJob) -> int:
        with self._lock:
            return sum(j.status in ("waiting", "running") and j.created < job.created for j in self._jobs.values())

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            job.status = "running"
            try:
                run_job(job, self.monthly_limit)
            except Exception as error:  # noqa: BLE001 - shown on the job's page
                job.status = "failed"
                job.error = _explain(error)
                if job.error.startswith("Something went wrong"):
                    traceback.print_exc()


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
    if job.kind == "quick":
        from . import pipeline

        choices = pipeline.Choices(
            title=options.get("title"),
            model=options.get("model", "auto"),
            time_signature=options.get("time_signature"),
            bpm=options.get("bpm"),
            key=options.get("key"),
            arrangement="melody" if options.get("melody") else "piano",
            start=options.get("start"),
            end=options.get("end"),
        )
        result = pipeline.run(job.source, job.directory, choices, log=log)
        summary = result.summary
        job.files = {k: v for k, v in result.files.items() if k in DOWNLOADS}
        meter = summary["meter"]
        job.headline = (f'"{summary["title"]}": {summary["score"]["measures"]} bars, {meter["time_signature"]}, '
                        f'{summary["key"]}, {meter["bpm"]:.0f} bpm, {summary["pages"]} page(s).')
        if summary.get("other_meters"):
            other = summary["other_meters"][0]
            job.notes.append(f"If the rhythm reads wrong, try time {other['time_signature']} at {other['bpm']:.0f} bpm.")
        job.status = "done"
        return

    from .agent.make import make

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
    if options.get("melody"):
        wishes.append("Write only the melody, on one staff.")
    if options.get("hint"):
        wishes.append(options["hint"])
    made = make(job.source, job.directory, wishes, options["budget"], log, monthly_limit=monthly_limit)
    job.files = {k: v for k, v in made.files.items() if k in DOWNLOADS}
    cost = made.outcome.cost if made.outcome else None
    spent = f" Cost: ${cost:.2f} at list prices." if cost is not None else ""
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


# ----------------------------------------------------------------------------- pages

_STYLE = """
:root{color-scheme:light dark;--fg:#1d1d1f;--bg:#f6f5f1;--card:#fff;--muted:#6b6b6b;--accent:#2a5bd7;--bad:#b3261e}
@media (prefers-color-scheme:dark){:root{--fg:#ececec;--bg:#161616;--card:#222;--muted:#a0a0a0;--accent:#8ab0ff;--bad:#ff8a80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.6rem;margin:.2em 0 .6em}
h2{font-size:1.15rem;margin:1.6em 0 .5em}.card{background:var(--card);border-radius:10px;padding:18px 20px;
box-shadow:0 1px 3px rgba(0,0,0,.12);margin:12px 0}label{display:block;font-weight:600;margin:.8em 0 .25em}
input[type=text],input[type=password],input[type=number],input[type=url],select{width:100%;padding:.55em .65em;
font:inherit;border:1px solid #9995;border-radius:7px;background:transparent;color:inherit}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1 1 140px}.hint{color:var(--muted);font-size:.9rem}
button{font:inherit;font-weight:600;padding:.6em 1.2em;border:0;border-radius:8px;background:var(--accent);color:#fff;
cursor:pointer;margin-top:1em}button.plain{background:transparent;color:var(--accent);padding:0;margin:0}
.error{color:var(--bad);font-weight:600}pre{white-space:pre-wrap;word-break:break-word;font-size:.85rem;
max-height:22em;overflow:auto;background:#8881;padding:10px;border-radius:7px}a{color:var(--accent)}
iframe{width:100%;height:80vh;border:1px solid #9994;border-radius:8px;background:#fff}
header{display:flex;justify-content:space-between;align-items:baseline}ul{padding-left:1.2em}
fieldset{border:0;padding:0;margin:0}.choice{font-weight:400;display:flex;gap:.5em;align-items:baseline;margin:.3em 0}
"""


def _page(title: str, body: str, refresh: int | None = None) -> bytes:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<meta name=\"robots\" content=\"noindex\">{meta}<title>{html.escape(title)} · video2sheet</title>"
        f"<style>{_STYLE}</style></head><body><main>{body}</main></body></html>"
    ).encode("utf-8")


def _login_page(message: str = "") -> bytes:
    error = f'<p class="error">{html.escape(message)}</p>' if message else ""
    return _page("Sign in", f"""
<h1>video2sheet</h1>
<div class="card"><form method="post" action="/login">
{error}<label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required autofocus>
<button type="submit">Sign in</button></form></div>""")


def _home_page(jobs: list[WebJob], spending_line: str, message: str = "") -> bytes:
    error = f'<p class="error">{html.escape(message)}</p>' if message else ""
    times = "".join(f'<option value="{t}">{t}</option>' for t in TIME_SIGNATURES)
    rows = "".join(
        f'<li><a href="/jobs/{j.id}">{html.escape(j.label)}</a> — {j.kind}, {j.status}</li>' for j in jobs
    ) or "<li>None yet.</li>"
    return _page("Make sheet music", f"""
<header><h1>Make sheet music</h1><form method="post" action="/logout"><button class="plain">Sign out</button></form></header>
<div class="card"><form method="post" action="/jobs" enctype="multipart/form-data">
{error}
<label for="link">Video link</label>
<input id="link" name="link" type="url" placeholder="https://www.youtube.com/watch?v=...">
<label for="file">or an audio file</label>
<input id="file" name="file" type="file" accept="audio/*,video/*">
<p class="hint">Only transcribe music you have the right to: your own playing, public-domain works, or
recordings whose owner allows it.</p>

<label>How</label>
<fieldset>
<label class="choice"><input type="radio" name="kind" value="quick" checked> Quick: one pass, free</label>
<label class="choice"><input type="radio" name="kind" value="make"> With the Claude agent: it checks the pages and
tries again where they look wrong (uses your Claude API credit)</label>
</fieldset>
<div class="row">
<div><label for="budget">Most the agent may spend ($)</label>
<input id="budget" name="budget" type="number" min="0.5" step="0.5" value="1"></div>
<div><label for="model">Note model</label><select id="model" name="model">
<option value="auto">Best available</option><option value="piano">Piano</option><option value="general">Any instrument</option>
</select></div></div>

<h2>What you already know (optional)</h2>
<div class="row">
<div><label for="time_signature">Time signature</label><select id="time_signature" name="time_signature">
<option value="">Work it out</option>{times}</select></div>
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
<label class="choice"><input type="checkbox" name="melody" value="1"> Only the melody, on one staff</label>
<button type="submit">Make the score</button>
</form></div>
<p class="hint">{html.escape(spending_line)}</p>
<h2>Recent jobs</h2><ul>{rows}</ul>""")


def _job_page(job: WebJob, ahead: int) -> bytes:
    running = job.status in ("waiting", "running")
    state = {
        "waiting": f"Waiting for {ahead} job(s) ahead of it." if ahead else "Starting...",
        "running": "Working... this page refreshes by itself. Transcribing takes about as long as the music.",
        "done": "Done.",
        "stopped": "Stopped early.",
        "failed": "It did not work.",
    }[job.status]
    parts = [f'<p><a href="/">&larr; Make another</a></p><h1>{html.escape(job.label)}</h1>',
             f'<div class="card"><p><strong>{html.escape(state)}</strong></p>']
    if job.headline:
        parts.append(f"<p>{html.escape(job.headline)}</p>")
    if job.error and job.error != job.headline:
        parts.append(f'<p class="error">{html.escape(job.error)}</p>')
    if job.notes:
        parts.append("<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in job.notes) + "</ul>")
    if job.files:
        links = "".join(
            f'<li><a href="/jobs/{job.id}/{key}" download>{html.escape(label)}</a></li>'
            for key, label in DOWNLOADS.items()
            if key in job.files
        )
        parts.append(f"<h2>Download</h2><ul>{links}</ul>")
    parts.append("</div>")
    if "html" in job.files and not running:
        parts.append(f'<iframe src="/jobs/{job.id}/html" title="The score"></iframe>')
    if job.log:
        parts.append("<h2>Progress</h2><pre>" + html.escape("\n".join(job.log[-200:])) + "</pre>")
    return _page(job.label, "".join(parts), refresh=3 if running else None)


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
    return {
        "kind": kind,
        "model": model,
        "time_signature": time_signature,
        "bpm": _number(fields.get("bpm"), 30, 300, "Beats per minute"),
        "key": (fields.get("key") or "").strip()[:40] or None,
        "title": (fields.get("title") or "").strip()[:120] or None,
        "hint": (fields.get("hint") or "").strip()[:500] or None,
        "melody": bool(fields.get("melody")),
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


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, gate: Gate, jobs: Jobs, workdir: Path, max_budget: float):
        super().__init__(address, Handler)
        self.gate, self.jobs, self.workdir, self.max_budget = gate, jobs, workdir, max_budget


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "video2sheet"
    sys_version = ""

    def log_message(self, format, *args):  # noqa: A002 - the base class's name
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

    def _send(self, status: int, body: bytes, content_type: str = "text/html; charset=utf-8", headers=()) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; script-src 'none'; "
            "frame-ancestors 'self'; form-action 'self'",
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

    # -- routes

    def do_HEAD(self):  # noqa: N802 - the base class's name
        self.do_GET()

    def do_GET(self):  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health":
            return self._send(HTTPStatus.OK, b"ok", "text/plain; charset=utf-8")
        if not self._signed_in():
            if path == "/":
                return self._send(HTTPStatus.OK, _login_page())
            return self._redirect("/")
        if path == "/":
            return self._send(HTTPStatus.OK, _home_page(self.server.jobs.recent(), self._spending_line()))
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
        disposition = "inline" if key == "html" else "attachment"
        return self._send(HTTPStatus.OK, file.read_bytes(), content_type,
                          [("Content-Disposition", f'{disposition}; filename="{file.name}"')])

    def do_POST(self):  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path == "/login":
            body = self._body()
            if body is None:
                return None
            wait = self.server.gate.locked(self._client())
            if wait:
                return self._send(HTTPStatus.TOO_MANY_REQUESTS,
                                  _login_page(f"Too many wrong passwords. Try again in {wait // 60 + 1} minute(s)."))
            password = urllib.parse.parse_qs(body.decode("utf-8", errors="replace")).get("password", [""])[0]
            token = self.server.gate.sign_in(self._client(), password)
            if token is None:
                time.sleep(1.0)  # slows guessing down further
                return self._send(HTTPStatus.UNAUTHORIZED, _login_page("Wrong password."))
            return self._redirect("/", [self._cookie(token, SESSION_SECONDS)])
        if path == "/logout":
            self.server.gate.sign_out(self._token())
            return self._redirect("/", [self._cookie("", 0)])
        if not self._signed_in():
            return self._redirect("/")
        if path != "/jobs":
            return self._send(HTTPStatus.NOT_FOUND, _page("Not found", "<p>Not found.</p>"))
        body = self._body()
        if body is None:
            return None
        try:
            job = self._new_job(body)
            self.server.jobs.add(job)
        except ValueError as error:
            return self._send(HTTPStatus.BAD_REQUEST,
                              _home_page(self.server.jobs.recent(), self._spending_line(), str(error)))
        return self._redirect(f"/jobs/{job.id}")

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
) -> Server:
    """A ready server (call serve_forever() on it)."""
    password = password if password is not None else os.environ.get(PASSWORD_VARIABLE, "")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Set a password of at least {MIN_PASSWORD_LENGTH} characters in the {PASSWORD_VARIABLE} environment "
            "variable first. It is never written down; only someone who knows it can use the page."
        )
    workdir.mkdir(parents=True, exist_ok=True)
    return Server((host, port), Gate(password), Jobs(monthly_limit), workdir, max_budget)
