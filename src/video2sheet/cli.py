"""Command line: video2sheet make | quick | setup."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import __version__
from .audio import MAX_MINUTES, AudioError, is_url, parse_time


def _folder_name(source: str) -> str:
    name = Path(source).stem if not re.match(r"^https?://", source) else re.sub(r"^https?://", "", source)
    name = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return name[:50] or "score"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", help="a video link (https://...) or the path of an audio file")
    parser.add_argument("-o", "--output", type=Path, help="folder for the results (default: output/<name>)")
    parser.add_argument("--title", help="title to print on the score (default: the video's title)")
    parser.add_argument("--model", choices=("auto", "piano", "general"), default="auto",
                        help="note detection model: piano (accurate, piano only, needs the piano extra) "
                             "or general (any instrument); auto prefers piano when installed")
    parser.add_argument("--start", help='start here, e.g. "0:30"')
    parser.add_argument("--end", help='stop here, e.g. "2:15"')
    parser.add_argument("--cookies-from-browser", metavar="BROWSER",
                        help="use this browser's sign-in when the video site asks for one (chrome, firefox, ...)")
    parser.add_argument("--cookies", metavar="FILE", help="a cookies.txt file to use for the download")
    parser.add_argument("--max-minutes", type=float, default=MAX_MINUTES, help="refuse longer videos (default: %(default)s)")


SIGN_IN_HINT = "Sign in first: run `ant auth login`, or set the ANTHROPIC_API_KEY environment variable."


def _add_musical_wishes(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--key", help='the key, if you know it, e.g. "G major" or "F# minor"')
    parser.add_argument("--time", dest="time_signature", help="the time signature, if you know it, e.g. 3/4 or 6/8")
    parser.add_argument("--bpm", type=float, help="beats per minute, if you know it")
    parser.add_argument("--melody", action="store_true", help="write only the top line, on one staff")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video2sheet", description="Sheet music from a music video.")
    parser.add_argument("--version", action="version", version=f"video2sheet {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser(
        "make", help="transcribe with the Claude agent, which checks and corrects the score",
        description="Transcribe a video or audio file into sheet music. A Claude agent chooses the settings, "
                    "reads the engraved pages and tries again where they look wrong.",
    )
    _add_common(make)
    _add_musical_wishes(make)
    make.add_argument("--hint", action="append", default=[], metavar="TEXT",
                      help='anything else the agent should know, e.g. --hint "it is a waltz" (repeatable)')
    make.add_argument("--budget", type=float, default=3.0, metavar="DOLLARS",
                      help="most the agent may spend on this job, at list prices (default: %(default)s)")

    quick = commands.add_parser(
        "quick", help="transcribe in one pass, without AI review",
        description="Transcribe a video or audio file into sheet music in one pass.",
    )
    _add_common(quick)
    _add_musical_wishes(quick)
    quick.add_argument("--finest", choices=("8th", "16th", "32nd"), default="16th",
                       help="shortest note value to write (default: %(default)s)")
    quick.add_argument("--no-triplets", action="store_true", help="never write triplets")
    quick.add_argument("--split", type=int, metavar="PITCH",
                       help="MIDI pitch below which notes go to the left hand (60 = middle C)")
    quick.add_argument("--one-voice", action="store_true",
                       help="never give held notes a second voice on the staff (tidier when the pedal blurs everything)")

    setup = commands.add_parser(
        "setup", help="create or update the Claude agent (make does this by itself when needed)",
        description="Create the agent and its environment in your Claude account, or update them after an upgrade.",
    )
    setup.add_argument("--new", action="store_true",
                       help="forget the saved agent and create a new one (after deleting it, or switching accounts)")
    return parser


class _NotSignedIn(Exception):
    """No Claude API credentials on this computer."""


def _client():
    import anthropic

    client = anthropic.Anthropic()
    # Without credentials the SDK only fails at the first request, and with an error meant for programmers.
    if not (client.api_key or client.auth_token or getattr(client, "credentials", None)):
        raise _NotSignedIn
    return client


def _wishes(args: argparse.Namespace) -> list[str]:
    wishes = []
    if args.title:
        wishes.append(f'Print the title "{args.title}".')
    if args.model != "auto":
        wishes.append(f"Use the {args.model} note model.")
    start, end = parse_time(args.start), parse_time(args.end)
    if start is not None or end is not None:
        wishes.append(
            f"Transcribe only from {start or 0:g} seconds" + (f" to {end:g} seconds." if end is not None else " to the end.")
        )
    if args.key:
        wishes.append(f"The key is {args.key}.")
    if args.time_signature:
        wishes.append(f"The time signature is {args.time_signature}.")
    if args.bpm:
        wishes.append(f"The tempo is about {args.bpm:g} beats per minute.")
    if args.melody:
        wishes.append("Write only the melody, on one staff.")
    return wishes + list(args.hint)


def _report(job, outcome) -> str:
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
    return "\n".join(lines + [""])


def _api_failure(error: Exception) -> int:
    """Explain a refused Claude API request in terms of what the user can do about it."""
    import anthropic

    from .agent import provision

    if isinstance(error, _NotSignedIn):
        print(f"video2sheet: this command uses the Claude API, and nobody is signed in. {SIGN_IN_HINT}", file=sys.stderr)
        print("`video2sheet quick` transcribes without it.", file=sys.stderr)
        return 1
    print(f"video2sheet: the Claude API refused the request: {error}", file=sys.stderr)
    if isinstance(error, anthropic.NotFoundError):
        print(f"The agent saved in {provision.config_path()} may have been deleted or belong to another "
              "account. Run `video2sheet setup --new` to create a new one.", file=sys.stderr)
    elif isinstance(error, anthropic.PermissionDeniedError):
        print("This account or key is not allowed to use Claude Managed Agents (a beta feature). "
              "`video2sheet quick` works without it.", file=sys.stderr)
    elif isinstance(error, anthropic.AuthenticationError) or not isinstance(error, anthropic.APIError):
        print(SIGN_IN_HINT, file=sys.stderr)  # no credentials at all, or ones the API rejects
    return 1


def _make(args: argparse.Namespace) -> int:
    import anthropic

    from .agent import provision
    from .agent.job import Job
    from .agent.prompt import kickoff
    from .agent.runner import run_session
    from .pipeline import export

    def log(message: str) -> None:
        print(message, file=sys.stderr)

    if not is_url(args.source) and not Path(args.source).expanduser().is_file():
        raise AudioError(f"There is no file at {args.source}. Give a video link (https://...) or the path of an audio file.")
    directory = args.output or Path("output") / _folder_name(args.source)
    job = Job(
        source=args.source,
        directory=directory,
        cookies_from_browser=args.cookies_from_browser,
        cookies=args.cookies,
        max_minutes=args.max_minutes,
    )
    try:
        client = _client()
        config = provision.ensure(client, log)
        directory.mkdir(parents=True, exist_ok=True)
        outcome = run_session(client, job, config, kickoff(_wishes(args)), args.budget, log)
    except (_NotSignedIn, anthropic.AnthropicError) as error:
        return _api_failure(error)

    spent = "" if outcome.cost is None else f"${outcome.cost:.2f} at list prices"
    if job.finished is None:
        stopped_by_user = outcome.stop_reason == "interrupted"
        reason = {
            "budget_reached": f"it reached the ${args.budget:.2f} budget (raise it with --budget)",
            "retries_exhausted": "the Claude API kept failing",
            "refusal": "the model declined to continue",
            "terminated": "the session was terminated",
            "disconnected": "the connection was lost",
            "interrupted": "you stopped it",
        }.get(outcome.stop_reason, "it ended its turn without saving a result")
        if job.score is None:
            print(f"video2sheet: the agent stopped before writing a score: {reason}.", file=sys.stderr)
            if not stopped_by_user:
                print(f"See {outcome.trace_url}, or try `video2sheet quick` for a one-pass result.", file=sys.stderr)
            return 130 if stopped_by_user else 1
        files, _ = export(job.score, directory, job.title, job.subtitle)
        print(f"\nThe agent stopped early: {reason}. Its last draft was saved, unreviewed:")
        for label, name in (("Sheet music", "pdf"), ("MusicXML", "musicxml"), ("MIDI", "midi")):
            print(f"  {label + ':':12s} {files[name]}")
        print(f"  {'Session:':12s} {outcome.trace_url}")
        if spent:
            print(f"  {'Cost:':12s} {spent}")
        return 130 if stopped_by_user else 2

    done = job.finished
    report = directory / "report.md"
    report.write_text(_report(job, outcome), encoding="utf-8")
    print(f'\n"{job.title}": {job.settings["time_signature"]}, {job.settings["key"]}, '
          f'{job.settings["bpm"]:.0f} bpm, {len(done["pages"])} page(s). Confidence: {done["confidence"]}.')
    print(done["summary"])
    for caveat in done["caveats"]:
        print(f"  ! {caveat}")
    for label, name in (("Sheet music", "pdf"), ("Web page", "html"), ("MusicXML", "musicxml"), ("MIDI", "midi")):
        print(f"  {label + ':':12s} {done['files'][name]}")
    print(f"  {'Report:':12s} {report}")
    print(f"  {'Session:':12s} {outcome.trace_url}")
    if spent:
        print(f"  {'Cost:':12s} {spent}")
    return 0


def _setup(args: argparse.Namespace) -> int:
    import anthropic

    from .agent import provision

    try:
        config = provision.ensure(_client(), log=print, fresh=args.new)
    except (_NotSignedIn, anthropic.AnthropicError) as error:
        return _api_failure(error)
    print(f"Agent {config['agent_id']} (version {config['agent_version']}), environment {config['environment_id']}.")
    print(f"Saved in {provision.config_path()}")
    return 0


def _quick(args: argparse.Namespace) -> int:
    from .pipeline import Choices, run

    directory = args.output or Path("output") / _folder_name(args.source)
    choices = Choices(
        title=args.title,
        model=args.model,
        start=parse_time(args.start),
        end=parse_time(args.end),
        key=args.key,
        time_signature=args.time_signature,
        bpm=args.bpm,
        finest=args.finest,
        triplets=not args.no_triplets,
        arrangement="melody" if args.melody else "piano",
        split_pitch=args.split,
        voices=1 if args.one_voice else 2,
        cookies_from_browser=args.cookies_from_browser,
        cookies=args.cookies,
        max_minutes=args.max_minutes,
    )
    result = run(args.source, directory, choices, log=lambda message: print(message, file=sys.stderr))
    summary = result.summary
    print(f'\n"{summary["title"]}": {summary["score"]["measures"]} bars, {summary["meter"]["time_signature"]}, '
          f'{summary["key"]}, {summary["meter"]["bpm"]:.0f} bpm, {summary["pages"]} page(s)')
    for label, name in (("Sheet music", "pdf"), ("Web page", "html"), ("MusicXML", "musicxml"), ("MIDI", "midi")):
        print(f"  {label + ':':12s} {result.files[name]}")
    if summary["other_meters"]:
        other = summary["other_meters"][0]
        print(f'If the rhythm reads wrong, try: --time {other["time_signature"]} --bpm {other["bpm"]:.0f}')
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "quick":
            return _quick(args)
        if args.command == "make":
            return _make(args)
        if args.command == "setup":
            return _setup(args)
    except (AudioError, ValueError, RuntimeError) as error:
        print(f"video2sheet: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
