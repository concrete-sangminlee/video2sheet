"""Piano transcription with Transkun (https://github.com/Yujia-Yan/Transkun), an optional extra.

On piano recordings it finds notes far more reliably than the general model, but
it needs PyTorch, so it is installed separately: pip install "video2sheet[piano]".
"""

from __future__ import annotations

import importlib.util
import warnings
from functools import lru_cache
from pathlib import Path

from .notes import Note

INSTALL_HINT = (
    "The piano model is not installed. Install PyTorch and the piano extra as the README describes "
    '(pip install -e ".[piano]" from the project folder), or use --model general.'
)


def available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "transkun", "moduleconf"))


@lru_cache(maxsize=1)
def _model():
    import moduleconf
    import torch
    import transkun

    folder = Path(transkun.__file__).parent / "pretrained"
    conf = moduleconf.parseFromFile(str(folder / "2.0.conf"))
    checkpoint = torch.load(str(folder / "2.0.pt"), map_location="cpu")
    model = conf["Model"].module.TransKun(conf=conf["Model"].config)
    model.load_state_dict(checkpoint.get("best_state_dict", checkpoint.get("state_dict")), strict=False)
    model.eval()
    return model


def transcribe_piano(path: Path, start: float | None = None, end: float | None = None) -> list[Note]:
    """Transcribe a piano recording. Times are measured from the start of the file."""
    if not available():
        raise RuntimeError(INSTALL_HINT)
    import librosa
    import numpy as np
    import soundfile
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model()
        duration = None if end is None else end - (start or 0.0)
        with soundfile.SoundFile(str(path)) as file:  # see transcribe.py
            audio, _ = librosa.load(file, sr=model.fs, mono=False, offset=start or 0.0, duration=duration)
        audio = np.atleast_2d(audio).T.astype(np.float32)  # (samples, channels)
        with torch.no_grad():
            events = model.transcribe(torch.from_numpy(np.ascontiguousarray(audio)), discardSecondHalf=False)
    offset = start or 0.0
    notes = [
        Note(
            start=round(float(e.start) + offset, 4),
            end=round(float(e.end) + offset, 4),
            pitch=int(e.pitch),
            velocity=int(min(127, max(1, e.velocity))),
        )
        for e in events
        if 21 <= int(e.pitch) <= 108  # other "pitches" are pedal events
    ]
    return sorted(notes, key=lambda n: (n.start, n.pitch))
