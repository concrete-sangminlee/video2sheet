"""Command line: video2sheet make | quick | serve | check | setup."""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import unicodedata
from pathlib import Path

from . import __version__, spending
from .audio import MAX_MINUTES, AudioError, parse_time


def _folder_name(source: str) -> str:
    name = Path(source).stem if not re.match(r"^https?://", source) else re.sub(r"^https?://", "", source)
    name = re.sub(r"[\W_]+", "-", unicodedata.normalize("NFC", name)).strip("-").lower()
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
    parser.add_argument("--max-minutes", type=float, default=MAX_MINUTES,
                        help="refuse longer videos (default: %(default)s)")


def _add_musical_wishes(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--key", help='the key, if you know it, e.g. "G major" or "F# minor"')
    parser.add_argument("--time", dest="time_signature", help="the time signature, if you know it, e.g. 3/4 or 6/8")
    parser.add_argument("--bpm", type=float, help="beats per minute, if you know it")
    written = parser.add_mutually_exclusive_group()
    written.add_argument("--melody", action="store_const", dest="arrangement", const="melody", default="piano",
                         help="write only the top line, on one staff")
    written.add_argument("--violin", action="store_const", dest="arrangement", const="violin",
                         help="write a violin part: the top line on one staff, in the violin's range")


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
    make.add_argument("--monthly-limit", type=float, metavar="DOLLARS",
                      help="most make may spend from this computer in a calendar month "
                           f"(default: the {spending.LIMIT_VARIABLE} environment variable, else no limit)")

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
                       help="never give held notes a second voice on the staff "
                       "(tidier when the pedal blurs everything)")
    quick.add_argument("--reading", type=int, default=1, metavar="N",
                       help="write the Nth reading of the rhythm (default: 1, the best; quick lists the others)")
    quick.add_argument("--move-bars", type=int, default=0, metavar="BEATS",
                       help="move every bar line this many beats later (negative: earlier)")

    serve = commands.add_parser(
        "serve", help="run a web page for making sheet music, behind a password",
        description="Run a web page where you can paste a link or upload a recording and get sheet music. "
                    "Set a password in the V2S_WEB_PASSWORD environment variable first.",
    )
    serve.add_argument("--host", default="127.0.0.1",
                       help="address to listen on (default: %(default)s, this computer only; "
                            "0.0.0.0 for a server or a container)")
    serve.add_argument("--port", type=int, default=8000, help="default: %(default)s")
    serve.add_argument("--workdir", type=Path, default=Path("output/web"),
                       help="where jobs are kept (default: %(default)s)")
    serve.add_argument("--max-budget", type=float, default=3.0, metavar="DOLLARS",
                       help="most one agent job may spend, whatever the page asks (default: %(default)s)")
    serve.add_argument("--monthly-limit", type=float, metavar="DOLLARS",
                       help=f"most the agent may spend in a calendar month (default: {spending.LIMIT_VARIABLE})")
    serve.add_argument("--instrument", choices=("piano", "violin", "melody"),
                       default=os.environ.get("V2S_INSTRUMENT") or "piano",
                       help="what the page writes for unless told otherwise "
                            "(default: V2S_INSTRUMENT, or %(default)s)")

    commands.add_parser(
        "get-violin", help="download the violin sound violin scores are played back with (once, 58 MB)",
        description="Download the weights of Magenta's DDSP solo-violin model, which plays violin parts back "
                    "so they sound bowed. They are kept in ~/.video2sheet/models (or VIDEO2SHEET_MODELS).",
    )

    check = commands.add_parser("check", help="see what is installed and what is missing")
    check.add_argument("--offline", action="store_true", help="do not try the Claude API sign-in")

    setup = commands.add_parser(
        "setup", help="create or update the Claude agent (make does this by itself when needed)",
        description="Create the agent and its environment in your Claude account, or update them after an upgrade.",
    )
    setup.add_argument("--new", action="store_true",
                       help="forget the saved agent and create a new one (after deleting it, or switching accounts)")
    return parser


def _client():
    from .agent.make import connect

    return connect()


def _wishes(args: argparse.Namespace) -> list[str]:
    from .agent.make import ARRANGEMENT_WISHES

    wishes = []
    if args.title:
        wishes.append(f'Print the title "{args.title}".')
    if args.model != "auto":
        wishes.append(f"Use the {args.model} note model.")
    start, end = parse_time(args.start), parse_time(args.end)
    if start is not None or end is not None:
        wishes.append(
            f"Transcribe only from {start or 0:g} seconds"
            + (f" to {end:g} seconds." if end is not None else " to the end.")
        )
    if args.key:
        wishes.append(f"The key is {args.key}.")
    if args.time_signature:
        wishes.append(f"The time signature is {args.time_signature}.")
    if args.bpm:
        wishes.append(f"The tempo is about {args.bpm:g} beats per minute.")
    if args.arrangement in ARRANGEMENT_WISHES:
        wishes.append(ARRANGEMENT_WISHES[args.arrangement])
    return wishes + list(args.hint)


def _monthly_limit(args: argparse.Namespace) -> float | None:
    if args.monthly_limit is not None:
        if args.monthly_limit <= 0:
            raise ValueError("--monthly-limit must be more than 0.")
        return args.monthly_limit
    return spending.limit_from_environment()


def _make(args: argparse.Namespace) -> int:
    import anthropic

    from .agent.make import NotSignedIn, explain, make

    def log(message: str) -> None:
        print(message, file=sys.stderr)

    directory = args.output or Path("output") / _folder_name(args.source)
    try:
        made = make(
            args.source,
            directory,
            _wishes(args),
            args.budget,
            log,
            monthly_limit=_monthly_limit(args),
            cookies_from_browser=args.cookies_from_browser,
            cookies=args.cookies,
            max_minutes=args.max_minutes,
            connect=lambda: _client(),
        )
    except (NotSignedIn, spending.LimitReached, anthropic.AnthropicError) as error:
        print(f"video2sheet: {explain(error)}", file=sys.stderr)
        return 1

    outcome = made.outcome
    spent = "" if outcome.cost is None else f"${outcome.cost:.2f} at list prices"
    if not made.finished:
        stopped_by_user = outcome.stop_reason == "interrupted"
        reason = made.reason
        if outcome.stop_reason == "budget_reached":
            reason = f"it reached the ${made.budget:.2f} budget (raise it with --budget)"
        if not made.files:
            print(f"video2sheet: the agent stopped before writing a score: {reason}.", file=sys.stderr)
            if not stopped_by_user:
                print(f"See {outcome.trace_url}, or try `video2sheet quick` for a one-pass result.", file=sys.stderr)
            return 130 if stopped_by_user else 1
        print(f"\nThe agent stopped early: {reason}. Its last draft was saved, unreviewed:")
        for label, name in (("Sheet music", "pdf"), ("MusicXML", "musicxml"), ("MIDI", "midi"), ("Listen", "audio")):
            print(f"  {label + ':':12s} {made.files[name]}")
        print(f"  {'Session:':12s} {outcome.trace_url}")
        if spent:
            print(f"  {'Cost:':12s} {spent}")
        return 130 if stopped_by_user else 2

    job, done = made.job, made.job.finished
    print(f'\n"{job.title}": {job.settings["time_signature"]}, {job.settings["key"]}, '
          f'{job.settings["bpm"]:.0f} bpm, {len(done["pages"])} page(s). Confidence: {done["confidence"]}.')
    print(done["summary"])
    for caveat in done["caveats"]:
        print(f"  ! {caveat}")
    for label, name in (("Sheet music", "pdf"), ("Web page", "html"), ("MusicXML", "musicxml"), ("MIDI", "midi"),
                        ("Listen", "audio"), ("Report", "report")):
        print(f"  {label + ':':12s} {made.files[name]}")
    print(f"  {'Session:':12s} {outcome.trace_url}")
    if spent:
        print(f"  {'Cost:':12s} {spent}")
    return 0


def _setup(args: argparse.Namespace) -> int:
    import anthropic

    from .agent import provision
    from .agent.make import NotSignedIn, explain

    try:
        config = provision.ensure(_client(), log=print, fresh=args.new)
    except (NotSignedIn, anthropic.AnthropicError) as error:
        print(f"video2sheet: {explain(error)}", file=sys.stderr)
        return 1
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
        arrangement=args.arrangement,
        split_pitch=args.split,
        voices=1 if args.one_voice else 2,
        cookies_from_browser=args.cookies_from_browser,
        cookies=args.cookies,
        max_minutes=args.max_minutes,
        reading=args.reading - 1,
        move=args.move_bars,
    )
    try:
        result = run(args.source, directory, choices, log=lambda message: print(message, file=sys.stderr))
    finally:
        (directory / "audio.decoded.wav").unlink(missing_ok=True)  # only for listening to the file; it is large
    summary = result.summary
    print(f'\n"{summary["title"]}": {summary["score"]["measures"]} bars, {summary["meter"]["time_signature"]}, '
          f'{summary["key"]}, {summary["meter"]["bpm"]:.0f} bpm, {summary["pages"]} page(s)')
    for label, name in (("Sheet music", "pdf"), ("Web page", "html"), ("MusicXML", "musicxml"), ("MIDI", "midi"),
                        ("Listen", "audio")):
        print(f"  {label + ':':12s} {result.files[name]}")
    if summary["other_meters"]:
        print("If the beats or bar lines are in the wrong place, run it again with the same options and:")
        for other in summary["other_meters"]:
            flags = f'--reading {other["reading"] + 1}' + (f' --move-bars {other["move"]}' if other["move"] else "")
            print(f'  {flags:28s} {other["label"]}')
    return 0


def _serve(args: argparse.Namespace) -> int:
    from . import web

    server = web.serve(args.host, args.port, args.workdir, monthly_limit=_monthly_limit(args),
                       max_budget=args.max_budget, instrument=args.instrument)
    host, port = server.server_address[:2]
    shown = "localhost" if host in ("127.0.0.1", "::1") else host
    print(f"video2sheet is serving at http://{shown}:{port} (Ctrl+C stops it).", file=sys.stderr)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("It is reachable from other machines: only the password keeps them out.", file=sys.stderr)
    # Stop cleanly when a service manager or `docker stop` asks (as the first process in a
    # container, Python would otherwise ignore the request).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


def _get_violin(args: argparse.Namespace) -> int:
    from . import voice

    if voice.available():
        print(f"The violin sound is already here: {voice.weights_path()}")
        return 0
    print("Downloading the violin sound (58 MB, once)...")
    print(f"Kept in {voice.fetch()}; violin scores will now be played on it.")
    return 0


def _check(args: argparse.Namespace) -> int:
    from . import check

    return check.run(online=not args.offline, connect=lambda: _client())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "quick":
            return _quick(args)
        if args.command == "make":
            return _make(args)
        if args.command == "setup":
            return _setup(args)
        if args.command == "serve":
            return _serve(args)
        if args.command == "check":
            return _check(args)
        if args.command == "get-violin":
            return _get_violin(args)
    except (AudioError, ValueError, RuntimeError) as error:
        print(f"video2sheet: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        where = f" ({error.filename})" if error.filename else ""
        print(f"video2sheet: {error.strerror or error}{where}.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
