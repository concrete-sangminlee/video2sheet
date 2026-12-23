"""Get the audio to transcribe: download it from a video link, or use a local file."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_MINUTES = 20  # of music to transcribe
MAX_DOWNLOAD_MINUTES = 180  # of the whole video, when only a part of it is wanted
DOWNLOAD_SECONDS = 15 * 60  # a download that takes longer than this is given up
DISK_FULL = ("The disk of the computer that runs this is full. Remove a score you no longer need, or free some space, "
             "then try again.")
_NEED_FFMPEG = "ffmpeg is needed to extract audio from a video. Install it (https://ffmpeg.org) and try again."


class AudioError(Exception):
    """A problem getting the audio, worded for the person running the tool."""


class Stopped(ValueError):
    """The person asked to stop."""


class Refused(AudioError):
    """The video site would not hand over a video that it does show to people."""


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


_SPELLED_TIME = re.compile(  # 1h2m3s, 1m30s, 1분 30초
    r"(?:(\d+)\s*(?:h|시간))?\s*(?:(\d+)\s*(?:m|min|분))?\s*(?:(\d+(?:\.\d+)?)\s*(?:s|sec|초))?", re.IGNORECASE)


def parse_time(text: str | float | None) -> float | None:
    """Read "90", "1:30" or "1:02:03" as seconds."""
    if text is None or text == "":
        return None
    if isinstance(text, (int, float)):
        return float(text)
    text = " ".join(unicodedata.normalize("NFKC", text).split())  # full-width digits too
    text = re.sub(r"((?:m|min|분) ?\d+)$", r"\1s", text, flags=re.IGNORECASE)  # 1분 30
    spelled = _SPELLED_TIME.fullmatch(text)
    parts = [n or "0" for n in spelled.groups()] if spelled and any(spelled.groups()) else text.split(":")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise AudioError(f'Cannot read the time {text!r}. Write it like "90" or "1:30".') from None
    if len(numbers) > 3 or any(n < 0 or not math.isfinite(n) for n in numbers):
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
        return Refused(
            "YouTube refused the download. It does this to cloud servers and sometimes asks for a signed-in "
            "browser. Run video2sheet on your own computer, or add --cookies-from-browser chrome (or firefox, "
            "safari, edge), or download the audio yourself and pass the file instead of the link."
        )
    if "no space left" in lowered or "errno 28" in lowered:
        return AudioError(DISK_FULL)
    if "unable to obtain file audio codec" in lowered:
        return AudioError("The download finished but produced no audio file.")
    if "ffmpeg" in lowered or "ffprobe" in lowered:
        return AudioError(_NEED_FFMPEG)
    if "private video" in lowered or "video unavailable" in lowered or "is not available" in lowered:
        return AudioError("This video is private, removed or not available in your region.")
    if any(sign in lowered for sign in ("errno", "timed out", "failed to resolve", "connection", "proxy")):
        return AudioError("The video site could not be reached. Check the connection and try again in a minute.")
    if "unsupported url" in lowered:
        return AudioError("This link is not a video page that can be downloaded.")
    if "http error 404" in lowered or "unable to download webpage" in lowered:
        return AudioError("Nothing could be loaded from this link. Check the address.")
    text = text.removeprefix("ERROR: ").split("; please report this issue")[0]
    return AudioError(f"Could not get the video: {text}")


def video_info(url: str, cookies_from_browser: str | None = None, cookies: str | None = None) -> VideoInfo:
    """Title, uploader and length of a video, without downloading it."""
    import yt_dlp

    try:
        with yt_dlp.YoutubeDL(_options(cookies_from_browser, cookies)) as downloader:
            info = downloader.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as error:
        raise _explain(error) from None
    except (yt_dlp.utils.YoutubeDLError, yt_dlp.networking.exceptions.RequestError, UnicodeError):
        raise AudioError("Nothing could be loaded from this link. Check the address.") from None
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
    start: float | None = None,
    end: float | None = None,
    check=lambda: None,
) -> tuple[Path, VideoInfo]:
    """Download a video's audio track as a WAV file. `check` is called while it downloads and may
    raise to stop it."""
    import yt_dlp

    if shutil.which("ffmpeg") is None:
        raise AudioError(_NEED_FFMPEG)
    info = video_info(url, cookies_from_browser, cookies)
    check()
    if info.duration > max(MAX_DOWNLOAD_MINUTES, max_minutes) * 60:
        raise AudioError(f"This video is {info.duration / 60:.0f} minutes long, too long to download. "
                         "Give the link of a shorter one.")
    check_length(info.duration, max_minutes, start, end)
    began = time.monotonic()

    def watch(_: dict) -> None:
        check()
        if time.monotonic() - began > DOWNLOAD_SECONDS:
            raise AudioError("The download took too long and was stopped. Try again later, or give the file itself.")

    directory.mkdir(parents=True, exist_ok=True)
    options = _options(cookies_from_browser, cookies)
    options.update(
        {
            "format": "bestaudio/best",
            "progress_hooks": [watch],
            "outtmpl": str(directory / "audio.%(ext)s"),
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        }
    )
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([url])
    except yt_dlp.utils.DownloadError as error:
        # The converter's own words do not say that it ran out of room.
        if "conversion failed" in str(error).lower() and shutil.disk_usage(directory).free < 1_000_000:
            raise AudioError(DISK_FULL) from None
        raise _explain(error) from None
    except yt_dlp.utils.YoutubeDLError:
        raise AudioError("Nothing could be loaded from this link. Check the address.") from None
    path = directory / "audio.wav"
    if not path.exists():
        raise AudioError("The download finished but produced no audio file.")
    return path, info


def check_length(duration: float, max_minutes: float, start: float | None = None, end: float | None = None) -> None:
    """Refuse more music than the limit, counting only the part between `start` and `end`, and a
    part that is not in the recording."""
    if start is not None and end is not None and end <= start:
        raise AudioError("The end time must be later than the start time.")
    if start is not None and 0 < duration <= start:
        raise AudioError(
            f"The recording is {int(duration // 60)}:{int(duration % 60):02d} long, so there is nothing after "
            f"{int(start // 60)}:{int(start % 60):02d}."
        )
    wanted = min(duration, end if end is not None else duration) - (start or 0.0)
    if wanted > max_minutes * 60 + 1:
        raise AudioError(
            f"That is {wanted / 60:.0f} minutes of music; the limit is {max_minutes:.0f}. Choose a part of it with "
            "Start at and Stop at (--start and --end on the command line)."
        )


def decoded(path: Path, directory: Path) -> Path | None:
    """The sound of a file libsndfile cannot open (a phone's .m4a, a video), decoded by ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError(_NEED_FFMPEG)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "audio.decoded.wav"  # audio.*: the web page deletes it when the job is done
    # Only the file itself may be read: a crafted playlist must not make ffmpeg fetch anything.
    command = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-protocol_whitelist", "file",
               "-i", f"file:{path}", "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100",
               "-t", str(MAX_DOWNLOAD_MINUTES * 60), str(target)]
    try:
        done = subprocess.run(command, capture_output=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        done = None
    if done is None or done.returncode != 0 or not target.is_file():
        target.unlink(missing_ok=True)
        if done is not None and b"No space left on device" in done.stderr:
            raise AudioError(DISK_FULL)
        return None
    return target


def local_audio(source: str, directory: Path) -> tuple[Path, VideoInfo]:
    """Check a local audio or video file and describe it like a video. Sound that cannot be read
    as it is, is decoded into `directory`."""
    import librosa

    path = Path(source).expanduser()
    if not path.is_file():
        raise AudioError(f"There is no file at {path}. Give a video link (https://...) or the path of an audio file.")
    readable = path
    try:
        duration = float(librosa.get_duration(path=str(path)))
    except Exception:
        readable = decoded(path, directory)
        duration = float(librosa.get_duration(path=str(readable))) if readable else 0.0
    if not duration:
        raise AudioError(f"{path.name} could not be read as audio. Use a WAV, MP3, FLAC, OGG, M4A or MP4 file.")
    title = re.sub(r"[_\-]+", " ", path.stem).strip().title() or "Untitled"
    return readable, VideoInfo(title=title, uploader="", duration=duration, url=str(path))


def get_audio(
    source: str,
    directory: Path,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
    max_minutes: float = MAX_MINUTES,
    start: float | None = None,
    end: float | None = None,
    check=lambda: None,
) -> tuple[Path, VideoInfo]:
    if is_url(source):
        return download_audio(source, directory, cookies_from_browser, cookies, max_minutes, start, end, check)
    path, info = local_audio(source, directory)
    check_length(info.duration, max_minutes, start, end)
    return path, info
