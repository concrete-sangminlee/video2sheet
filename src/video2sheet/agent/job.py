"""Everything known about one transcription job, shared by the tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..audio import MAX_MINUTES, VideoInfo
from ..harmony import Key
from ..notation import WrittenScore
from ..notes import Note
from ..rhythm import Meter


@dataclass
class Job:
    source: str  # the link or file the user gave; the agent cannot change it
    directory: Path
    cookies_from_browser: str | None = None
    cookies: str | None = None
    max_minutes: float = MAX_MINUTES
    max_builds: int = 12
    called: str | None = None  # the name of a file whose name on this computer says nothing

    info: VideoInfo | None = None
    audio_path: Path | None = None
    notes: list[Note] | None = None
    model: str | None = None
    meters: list[Meter] = field(default_factory=list)
    keys: list[tuple[Key, float]] = field(default_factory=list)
    score: WrittenScore | None = None
    settings: dict = field(default_factory=dict)  # how the current score was built
    svgs: list[str] = field(default_factory=list)
    builds: int = 0
    finished: dict | None = None  # set by the finish tool: files, summary, caveats

    @property
    def label(self) -> str:
        """The source as it may be shown outside this computer: the link, or the file's name without its folder."""
        from ..audio import is_url

        return self.source if is_url(self.source) else Path(self.source).name

    @property
    def title(self) -> str:
        return self.settings.get("title") or (self.info.title if self.info else "Untitled")

    @property
    def subtitle(self) -> str:
        uploader = self.info.uploader if self.info else ""
        return f"{uploader} · transcribed by video2sheet" if uploader else "Transcribed by video2sheet"
