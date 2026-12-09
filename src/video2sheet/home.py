"""Where video2sheet keeps what it remembers between runs."""

from __future__ import annotations

import os
from pathlib import Path


def state_home() -> Path:
    """~/.video2sheet, or the folder in VIDEO2SHEET_HOME (a container keeps it on a volume)."""
    home = os.environ.get("VIDEO2SHEET_HOME")
    return Path(home) if home else Path.home() / ".video2sheet"
