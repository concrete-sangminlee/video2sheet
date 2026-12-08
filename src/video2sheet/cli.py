"""Command line: video2sheet quick <link or file>."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import __version__
from .audio import MAX_MINUTES, AudioError, parse_time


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video2sheet", description="Sheet music from a music video.")
    parser.add_argument("--version", action="version", version=f"video2sheet {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    quick = commands.add_parser(
        "quick", help="transcribe in one pass, without AI review",
        description="Transcribe a video or audio file into sheet music in one pass.",
    )
    _add_common(quick)
    quick.add_argument("--key", help='force the key, e.g. "G major" or "F# minor"')
    quick.add_argument("--time", dest="time_signature", help="force the time signature, e.g. 3/4 or 6/8")
    quick.add_argument("--bpm", type=float, help="beats per minute, if you know it")
    quick.add_argument("--finest", choices=("8th", "16th", "32nd"), default="16th",
                       help="shortest note value to write (default: %(default)s)")
    quick.add_argument("--no-triplets", action="store_true", help="never write triplets")
    quick.add_argument("--melody", action="store_true", help="write only the top line, on one staff")
    quick.add_argument("--split", type=int, metavar="PITCH",
                       help="MIDI pitch below which notes go to the left hand (60 = middle C)")
    return parser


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
    except (AudioError, ValueError, RuntimeError) as error:
        print(f"video2sheet: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
