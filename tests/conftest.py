import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
for folder in (ROOT / "benchmarks", ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_downloaded_models(tmp_path_factory, monkeypatch):
    """Tests never use model weights downloaded on this computer (CI has none): each starts
    with an empty folder for them."""
    monkeypatch.setenv("VIDEO2SHEET_MODELS", str(tmp_path_factory.mktemp("models")))
