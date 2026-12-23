"""video2sheet check: is everything in place, and what is still missing."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Finding:
    name: str
    ok: bool
    detail: str
    needed_for: str  # what does not work without it


def _ffmpeg() -> Finding:
    found = shutil.which("ffmpeg")
    return Finding("ffmpeg", bool(found), found or "not found: install it from https://ffmpeg.org",
                   "video links, the played-back score as MP3, and the page's copy of the recording")


def _downloader() -> Finding:
    try:
        from yt_dlp.version import __version__
    except ImportError:
        return Finding("yt-dlp", False, "not installed: pip install -e . again", "video links")
    return Finding("yt-dlp", True, f"version {__version__} (update it when downloads start failing)", "video links")


def _javascript() -> Finding:
    from .audio import javascript_runtimes

    for name, found in javascript_runtimes().items():
        return Finding("JavaScript runtime", True, f"{name}: {found} (YouTube downloads need one)", "video links")
    return Finding("JavaScript runtime", False, "not found: YouTube downloads need one; pip install -e . again, "
                   "or install Deno from https://deno.com", "video links")


def _general_model() -> Finding:
    from .transcribe import MODEL_PATH

    return Finding("general note model", MODEL_PATH.exists(), str(MODEL_PATH), "everything")


def _piano_model() -> Finding:
    from . import piano

    if piano.available():
        return Finding("piano note model", True, "installed", "--model piano")
    return Finding("piano note model", False,
                   'not installed (optional, much better on piano): pip install -e ".[piano]"',
                   "--model piano")


def _fonts() -> Finding:
    """Text for which there is no font is left out of the PDF without a word, so print some and look."""
    from .render import svg_to_png

    def printed(text: str) -> bytes:
        return svg_to_png(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" font-family="Times, serif">'
            f'<text x="10" y="80" font-size="70px">{text}</text></svg>', width=100)

    needed_for = "titles in the PDF"
    blank = printed("")
    if printed("A") == blank:
        return Finding("fonts", False, "none for the text of a score, so the PDF would have no title and no "
                       "numbers: install Liberation Serif (fonts-liberation)", needed_for)
    if printed("가") in (blank, printed("힣")):  # nothing, or the same empty box for both
        return Finding("fonts", False, "none for Korean, Japanese and Chinese titles: install Noto CJK "
                       "(fonts-noto-cjk)", needed_for)
    return Finding("fonts", True, "Latin and Korean titles print", needed_for)


def _violin_sound() -> Finding:
    from . import voice

    if voice.available():
        return Finding("violin sound", True, str(voice.weights_path()), "violin playback that sounds bowed")
    return Finding("violin sound", False, "not downloaded (optional): video2sheet get-violin; until then violin "
                   "parts play with a plain tone", "violin playback that sounds bowed")


def _sign_in(online: bool, connect: Callable[[], object]) -> Finding:
    from .agent.make import NotSignedIn, explain

    try:
        client = connect()
    except NotSignedIn as error:
        return Finding("Claude API sign-in", False, explain(error), "make")
    how = "API key" if getattr(client, "api_key", None) else "signed in"
    if not online:
        return Finding("Claude API sign-in", True, f"{how} (not tried, --offline)", "make")
    try:
        client.models.list(limit=1)
    except Exception as error:
        return Finding("Claude API sign-in", False, f"{how}, but the API refused it: {explain(error)}", "make")
    return Finding("Claude API sign-in", True, f"{how}, accepted by the API", "make")


def _agent() -> Finding:
    from .agent import provision

    config = provision.load()
    if config is None:
        return Finding("Claude agent", True, "not created yet; `make` or `setup` creates it", "make")
    return Finding("Claude agent", True, f"{config['agent_id']} (version {config['agent_version']})", "make")


def _spending() -> Finding:
    from . import spending

    try:
        limit = spending.limit_from_environment()
        month = spending.month_summary(limit)
    except (ValueError, RuntimeError) as error:
        return Finding("monthly limit", False, str(error), "make")
    spent = f"${month.spent:.2f} spent by make from this computer in {month.month} ({month.runs} run(s))"
    if limit is None:
        return Finding("monthly limit", True, f"{spent}; no limit set ({spending.LIMIT_VARIABLE})", "make")
    return Finding("monthly limit", month.left >= spending.SMALLEST_BUDGET, f"{spent} of ${limit:.2f}", "make")


def _web_password() -> Finding:
    from .web import MIN_PASSWORD_LENGTH, PASSWORD_VARIABLE

    password = os.environ.get(PASSWORD_VARIABLE, "")
    if not password:
        return Finding("web page password", True, f"not set ({PASSWORD_VARIABLE}); only `serve` needs it", "serve")
    if len(password) < MIN_PASSWORD_LENGTH:
        return Finding("web page password", False, f"shorter than {MIN_PASSWORD_LENGTH} characters", "serve")
    return Finding("web page password", True, "set", "serve")


def run(online: bool = True, connect: Callable[[], object] | None = None, out=None) -> int:
    from .agent.make import connect as default_connect

    out = out or sys.stdout

    findings = [
        Finding("Python", sys.version_info >= (3, 11), sys.version.split()[0], "everything"),
        _general_model(),
        _piano_model(),
        _violin_sound(),
        _fonts(),
        _ffmpeg(),
        _downloader(),
        _javascript(),
        _sign_in(online, connect or default_connect),
        _agent(),
        _spending(),
        _web_password(),
    ]
    for f in findings:
        print(f"{'ok ' if f.ok else 'NO '} {f.name:20s} {f.detail}", file=out)
    missing = sorted({f.needed_for for f in findings if not f.ok})
    if missing:
        print(f"\nNot ready for: {', '.join(missing)}.", file=out)
    else:
        print("\nReady.", file=out)
    return 1 if any(not f.ok and f.needed_for == "everything" for f in findings) else 0
