"""One `make` job from start to finish, shared by the command line and the web page."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .. import spending
from ..audio import MAX_MINUTES, AudioError, is_url
from .job import Job
from .runner import Outcome

SIGN_IN_HINT = "Sign in first: run `ant auth login`, or set the ANTHROPIC_API_KEY environment variable."

STOP_REASONS = {
    "budget_reached": "it reached its budget",
    "retries_exhausted": "the Claude API kept failing",
    "refusal": "the model declined to continue",
    "terminated": "the session was terminated",
    "disconnected": "the connection was lost",
    "interrupted": "you stopped it",
}


ARRANGEMENT_WISHES = {
    "melody": "Write only the melody, on one staff.",
    "violin": (
        "Write it for violin: one staff in the treble clef, the top line only, in the violin's range "
        "(build_score with arrangement 'violin'). Unless the recording is a solo piano, use the general "
        "note model: the piano model hears every instrument as a piano."
    ),
}


class NotSignedIn(Exception):
    """No Claude API credentials on this computer."""


def connect():
    import anthropic

    client = anthropic.Anthropic()
    # Without credentials the SDK only fails at the first request, and with an error meant for programmers.
    if not (client.api_key or client.auth_token or getattr(client, "credentials", None)):
        raise NotSignedIn
    return client


@dataclass
class Made:
    job: Job
    budget: float  # what the session was allowed to spend
    outcome: Outcome | None = None
    files: dict[str, Path] = field(default_factory=dict)  # pdf, html, musicxml, midi, and report when finished
    reason: str | None = None  # why the agent stopped without finishing, if it did

    @property
    def finished(self) -> bool:
        return self.job.finished is not None


def explain(error: BaseException) -> str:
    """A refused Claude API request, or a missing sign-in, in terms of what to do about it."""
    import anthropic

    from . import provision

    if isinstance(error, NotSignedIn):
        return (
            f"This uses the Claude API, and nobody is signed in. {SIGN_IN_HINT} "
            "`video2sheet quick` works without it."
        )
    if isinstance(error, spending.LimitReached):
        return str(error)
    text = f"The Claude API refused the request: {error}"
    if isinstance(error, anthropic.NotFoundError):
        return (f"{text}\nThe agent saved in {provision.config_path()} may have been deleted or belong to another "
                "account. Run `video2sheet setup --new` to create a new one.")
    if isinstance(error, anthropic.PermissionDeniedError):
        return (f"{text}\nThis account or key is not allowed to use Claude Managed Agents (a beta feature). "
                "`video2sheet quick` works without it.")
    if isinstance(error, anthropic.AuthenticationError) or not isinstance(error, anthropic.APIError):
        return f"{text}\n{SIGN_IN_HINT}"  # no credentials at all, or ones the API rejects
    return text


def report(job: Job, outcome: Outcome) -> str:
    done = job.finished
    lines = [f"# {job.title}", "", f"Source: {job.info.url if job.info else job.source}", ""]
    lines += [done["summary"], "", f"**Confidence:** {done['confidence']}", ""]
    if done["caveats"]:
        lines += ["## Check these", ""] + [f"- {c}" for c in done["caveats"]] + [""]
    settings = {k: v for k, v in job.settings.items() if k != "title"}
    lines += ["## How it was set", "", f"- note model: {job.model}"] + [f"- {k}: {v}" for k, v in settings.items()]
    lines += ["", f"Agent session: {outcome.trace_url}"]
    if outcome.cost is not None:
        lines += [f"Cost: ${outcome.cost:.2f} at list prices"]
    return "\n".join([*lines, ""])


def make(
    source: str,
    directory: Path,
    wishes: list[str],
    budget: float,
    log: Callable[[str], None] = lambda message: None,
    monthly_limit: float | None = None,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
    max_minutes: float = MAX_MINUTES,
    connect: Callable[[], object] = connect,
    check: Callable[[], None] = lambda: None,
    called: str | None = None,
) -> Made:
    """Hand one transcription to the agent and save what it made.

    Raises AudioError for a missing file, NotSignedIn, spending.LimitReached, and the
    Claude API's own errors (see explain()). `check` may raise audio.Stopped to stop the agent:
    the session is ended, and what it had written by then is saved. `called` is what an uploaded file was called.
    """
    from ..pipeline import export
    from . import provision
    from .prompt import kickoff
    from .runner import run_session

    if not is_url(source) and not Path(source).expanduser().is_file():
        raise AudioError(f"There is no file at {source}. Give a video link (https://...) or the path of an audio file.")
    allowed = spending.allowed_budget(budget, monthly_limit)
    if allowed < budget:
        log(f"Budget lowered to ${allowed:.2f} to stay within this month's limit of ${monthly_limit:.2f}.")
    job = Job(source=source, directory=directory, cookies_from_browser=cookies_from_browser, cookies=cookies,
              max_minutes=max_minutes, called=called)
    client = connect()
    config = provision.ensure(client, log)
    directory.mkdir(parents=True, exist_ok=True)

    entry = spending.reserve(allowed, job.label)
    started: list[str] = []
    try:
        outcome = run_session(client, job, config, kickoff(wishes), allowed, log, started=started.append,
                              check=check)
    except BaseException:
        # Never started: nothing was spent. Started: the cost is unknown, so it keeps counting at its budget.
        spending.settle(entry, None if started else 0.0, started[0] if started else None)
        raise
    spending.settle(entry, outcome.cost, outcome.session_id)

    made = Made(job=job, budget=allowed, outcome=outcome)
    if job.finished is None:
        made.reason = STOP_REASONS.get(outcome.stop_reason, "it ended its turn without saving a result")
        if job.score is not None:
            made.files, _ = export(job.score, directory, job.title, job.subtitle)
        return made
    made.files = dict(job.finished["files"])
    made.files["report"] = directory / "report.md"
    made.files["report"].write_text(report(job, outcome), encoding="utf-8")
    return made
