"""Get the audio to transcribe: download it from a video link, or use a local file."""

from __future__ import annotations

import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_MINUTES = 20
_NEED_FFMPEG = "ffmpeg is needed to extract audio from a video. Install it (https://ffmpeg.org) and try again."


class AudioError(Exception):
    """A problem getting the audio, worded for the person running the tool."""


@dataclass
class VideoInfo:
    title: str
    uploader: str
    duration: float  # seconds
    url: str
    description: str = ""
    tags: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return asdict(self)


def is_url(source: str) -> bool:
    return bool(re.match(r"^https?://", source.strip(), re.IGNORECASE))


def parse_time(text: str | float | None) -> float | None:
    """Read "90", "1:30" or "1:02:03" as seconds."""
    if text is None or text == "":
        return None
    if isinstance(text, (int, float)):
        return float(text)
    parts = text.strip().split(":")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise AudioError(f'Cannot read the time {text!r}. Write it like "90" or "1:30".') from None
    if len(numbers) > 3 or any(n < 0 for n in numbers):
        raise AudioError(f'Cannot read the time {text!r}. Write it like "90" or "1:30".')
    seconds = 0.0
    for n in numbers:
        seconds = seconds * 60 + n
    return seconds


class _Quiet:
    """Swallows the downloader's own messages; failures are explained by _explain instead."""

    def debug(self, message: str) -> None:
        pass

    warning = error = debug


def _bundled_deno() -> str | None:
    """The Deno that comes with video2sheet (the deno package), even where it is not on PATH."""
    try:
        from deno import find_deno_bin
    except ImportError:
        return None
    try:
        return find_deno_bin()
    except FileNotFoundError:
        return None


def javascript_runtimes() -> dict[str, str]:
    """The JavaScript runtimes yt-dlp can use to read YouTube's pages, name to path, best first."""
    found = {name: path for name in ("deno", "node", "bun") if (path := shutil.which(name))}
    if "deno" not in found and (deno := _bundled_deno()):
        found = {"deno": deno, **found}
    return found


def _options(cookies_from_browser: str | None, cookies: str | None) -> dict:
    options: dict = {"quiet": True, "no_warnings": True, "noplaylist": True, "noprogress": True, "logger": _Quiet()}
    runtimes = javascript_runtimes()
    if runtimes:
        options["js_runtimes"] = {name: {"path": path} for name, path in runtimes.items()}
    if cookies_from_browser:
        options["cookiesfrombrowser"] = (cookies_from_browser,)
    if cookies:
        options["cookiefile"] = cookies
    return options


def _explain(error: Exception) -> AudioError:
    text = str(error)
    lowered = text.lower()
    if "sign in to confirm" in lowered or "not a bot" in lowered or "http error 403" in lowered:
        return AudioError(
            "YouTube refused the download. It does this to cloud servers and sometimes asks for a signed-in "
            "browser. Run video2sheet on your own computer, or add --cookies-from-browser chrome (or firefox, "
            "safari, edge), or download the audio yourself and pass the file instead of the link."
        )
    if "ffmpeg" in lowered or "ffprobe" in lowered:
        return AudioError(_NEED_FFMPEG)
    if "private video" in lowered or "video unavailable" in lowered or "is not available" in lowered:
        return AudioError("This video is private, removed or not available in your region.")
    if "unsupported url" in lowered:
        return AudioError("This link is not a video page that can be downloaded.")
    if "http error 404" in lowered or "unable to download webpage" in lowered:
        return AudioError("Nothing could be loaded from this link. Check the address.")
    return AudioError(f"Could not get the video: {text.removeprefix('ERROR: ')}")


def video_info(url: str, cookies_from_browser: str | None = None, cookies: str | None = None) -> VideoInfo:
    """Title, uploader and length of a video, without downloading it."""
    import yt_dlp

    try:
        with yt_dlp.YoutubeDL(_options(cookies_from_browser, cookies)) as downloader:
            info = downloader.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as error:
        raise _explain(error) from None
    if info.get("_type") == "playlist":
        raise AudioError("This link is a playlist. Give the link of one video.")
    if info.get("is_live"):
        raise AudioError("This is a live stream; it can be transcribed once it has ended.")
    return VideoInfo(
        title=info.get("title") or "Untitled",
        uploader=info.get("uploader") or info.get("channel") or "",
        duration=float(info.get("duration") or 0.0),
        url=info.get("webpage_url") or url,
        description=(info.get("description") or "")[:600],
        tags=tuple((info.get("tags") or [])[:15]),
    )


def download_audio(
    url: str,
    directory: Path,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
    max_minutes: float = MAX_MINUTES,
) -> tuple[Path, VideoInfo]:
    """Download a video's audio track as a WAV file."""
    import yt_dlp

    if shutil.which("ffmpeg") is None:
        raise AudioError(_NEED_FFMPEG)
    info = video_info(url, cookies_from_browser, cookies)
    if info.duration > max_minutes * 60:
        raise AudioError(
            f"This video is {info.duration / 60:.0f} minutes long; the limit is {max_minutes:.0f}. "
            "Raise it with --max-minutes, or download the audio and pass a trimmed file."
        )
    directory.mkdir(parents=True, exist_ok=True)
    options = _options(cookies_from_browser, cookies)
    options.update(
        {
            "format": "bestaudio/best",
            "outtmpl": str(directory / "audio.%(ext)s"),
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        }
    )
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([url])
    except yt_dlp.utils.DownloadError as error:
        raise _explain(error) from None
    path = directory / "audio.wav"
    if not path.exists():
        raise AudioError("The download finished but produced no audio file.")
    return path, info


def local_audio(source: str) -> tuple[Path, VideoInfo]:
    """Check a local audio or video file and describe it like a video."""
    import librosa

    path = Path(source).expanduser()
    if not path.is_file():
        raise AudioError(f"There is no file at {path}. Give a video link (https://...) or the path of an audio file.")
    try:
        duration = float(librosa.get_duration(path=str(path)))
    except Exception:
        raise AudioError(f"{path.name} could not be read as audio. Use a WAV, MP3, FLAC, OGG or M4A file.") from None
    title = re.sub(r"[_\-]+", " ", path.stem).strip().title() or "Untitled"
    return path, VideoInfo(title=title, uploader="", duration=duration, url=str(path))


def get_audio(
    source: str,
    directory: Path,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
    max_minutes: float = MAX_MINUTES,
) -> tuple[Path, VideoInfo]:
    if is_url(source):
        return download_audio(source, directory, cookies_from_browser, cookies, max_minutes)
    return local_audio(source)
