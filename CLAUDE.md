# video2sheet

Turns a video link or a recording into sheet music. `README.md` is the user's guide;
`docs/deploy.md` covers the web page online. This file is for working on the code.

## Commands

```bash
pip install -e ".[dev]"          # add ".[dev,piano]" (after CPU PyTorch) for the piano model
pytest -q                        # the whole suite, about 30 s
ruff check .                     # lint (rules and line length 120 in pyproject.toml)
video2sheet check                # what is installed and set on this machine
```

The benchmarks are slow and need extra files; see "Develop" in the README.
`benchmarks/run.py` (synthetic pieces, needs a soundfont) and `benchmarks/real.py`
(468 recorded performances, MAESTRO MIDI + ASAP beats) are how changes to
`pulse.py`, `rhythm.py` or `notation.py` are judged: run them before and after, and
report the numbers in the pull request. Changes to `transcribe.py` or to violin parts
are also judged by `benchmarks/violin.py` and `benchmarks/bach10.py` (real recordings),
each with and without `--solo`, each also with `--room`; changes to how a single line is
followed (`pulse.single_line`, `MELODY_BEAT_BONUS`) by `real.py --melody` too; changes to
the playback violin (`voice.py`) by `benchmarks/violin_sound.py`,
with `--bach10` and with `--tunes`.
Changes to `pulse.py` or `rhythm.py` are also judged by `benchmarks/folk.py` (folk tunes from
music21's corpus, with and without `--accompanied`, and with `--given-meter`); the network that judges beats
(`models/beat_evidence.npz`) is fitted by `benchmarks/fit_evidence.py`, and must be fitted
again when `pulse.attack_features` changes.
`real.py`, `folk.py` and `bach10.py` report the held-out half by default; never tune on it.

## Layout

- `src/video2sheet/`
  - `audio.py` gets the audio (yt-dlp, ffmpeg); `transcribe.py` (Basic Pitch, ONNX)
    and `piano.py` (Transkun, optional) find the notes.
  - `pulse.py` follows the beat; `rhythm.py` ranks readings of it (meter, bar lines);
    `harmony.py` finds the key; `notation.py` writes the score (music21);
    `render.py` engraves it (Verovio). `pipeline.py` runs them in order (`quick`).
    `sound.py` plays the score back; `voice.py` is the violin sound it uses for violin
    parts (DDSP's solo-violin model in NumPy, weights fetched by `get-violin`).
  - `agent/`: the Claude agent (`make`) on Claude Managed Agents. `tools.py` is what
    it can call, `prompt.py` its instructions, `provision.py` creates or updates it,
    `runner.py` drives a session, `make.py` is the whole job.
  - `spending.py` is the monthly limit; `web.py` the password-protected page
    (`serve`), in English and Korean (`strings.py`: every sentence the page shows goes through `t` and
    needs its Korean there), with its music symbols from `glyphs.py` (outlines from the Leipzig font) and
    its fonts in `assets/`; `check.py` the readiness report; `cli.py` the commands; `home.py` where
    state is kept (`VIDEO2SHEET_HOME`, else `~/.video2sheet`).
- `deploy/`: `home/` runs the page on a computer at home (Docker Compose),
  `huggingface/` as a Space; `docs/deploy.md` walks through both.
- `demo/`: `site/` is the page saved with four finished scores, for a static host
  (Vercel); `build.py` makes it with the real page. Build it again after changing the page.
- `tests/`: `synth.py` renders test audio; `benchmarks/` is on the test path too
  (`pieces.py` is shared), see `tests/conftest.py`.

## Conventions

- Messages to the user are plain sentences that say what to do next, not stack
  traces. Errors a user can cause are `ValueError`, `RuntimeError` or `AudioError`
  with such a sentence; `cli.main` prints them.
- The agent is tested against a scripted copy of the API (`tests/test_agent.py`);
  no test may call the real Claude API or download from YouTube.
- Never write a password or API key into a file, test or log. The page password is
  only ever read from `V2S_WEB_PASSWORD`; tests use throwaway values.
- Verovio keeps its font folder per thread: every toolkit sets it (`render.py`).
- Keep `README.md` numbers in step with the benchmarks, including where a change made
  something worse.
