"""Build the static demo of the web page (demo/site), to put online where nothing can run.

    python demo/build.py [--out demo/site] [piece ...]

The page cannot download from YouTube where this is built, so each tune's recording is
played by the page's own violin (voice.py; run `video2sheet get-violin` first) from the
notes of a benchmark tune, with a player's small unevenness. The real page then makes a
violin score from each recording with the tune's time signature chosen, as it would from a
link, and what it shows is
saved as plain files: the home page (its form does nothing here) and each score's page,
with the score, both sounds and the downloads. The links are made relative, so the folder
can be served from anywhere (Vercel: see demo/README.md).
"""

from __future__ import annotations

import argparse
import http.client
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

TUNES = {  # benchmark piece -> title on the page
    "amazing_grace": "Amazing Grace",
    "greensleeves": "Greensleeves",
    "ode_to_joy": "Ode to Joy",
    "minuet_in_g": "Minuet in G",
}
FILES = {"pdf": "score.pdf", "html": "score.html", "audio": "score.mp3", "original": "original.mp3",
         "musicxml": "score.musicxml", "midi": "score.mid", "performance_midi": "performance.mid"}
LANGUAGES = {"en": "", "ko": "ko/"}  # language -> the folder its pages are in
REPOSITORY = "https://github.com/concrete-sangminlee/video2sheet"
NOTE = {"en": (
    '<p class="demo">This copy of the page has no server, so the form does nothing. The scores below '
    "are what the page wrote, given the time signature, from recordings its own violin played (YouTube cannot be "
    f'downloaded where this was built). To make your own, run the page yourself: <a href="{REPOSITORY}'
    '#the-web-page">how</a>.</p>'
), "ko": (
    '<p class="demo">이 페이지는 구경하는 데모라서 아래 양식은 동작하지 않아요. 아래 악보는 이 페이지의 바이올린이 '
    "연주한 녹음을 듣고 박자만 알려 준 채 실제로 쓴 것이에요 (이곳에서는 유튜브를 내려받을 수 없어요). 직접 만들려면 "
    f'페이지를 실행하세요: <a href="{REPOSITORY}#the-web-page">방법</a>.</p>'
)}
SCORE_NOTE = {"en": (
    '<p class="demo">A demo: the recording was played by the page\'s own violin from the tune\'s notes, '
    "and the score is what the page wrote from it, given the time signature, unedited.</p>"
), "ko": (
    '<p class="demo">데모예요. 녹음은 이 페이지의 바이올린이 연주했고, 악보는 그 녹음을 듣고 박자만 알려 준 채 쓴 '
    "그대로예요.</p>"
)}
STYLE = (".demo{color:var(--paper);font-style:italic;margin:.2em 0 1em}.demo a{color:var(--rosin)}"
         "form[inert]{opacity:.55}")


def recording(name: str, folder: Path) -> Path:
    """A tune's violin line, played by voice.py with a player's timing, as a WAV file."""
    import numpy as np
    import soundfile

    from pieces import PIECES
    from video2sheet import voice

    piece = next(p for p in PIECES if p.name == name)
    notes = [(n.start, n.end, n.pitch) for n, part in piece.perform_parts(humanize=0.6, seed=3) if part == 0]
    samples = voice.render(notes, seed=1)
    path = folder / f"{name}.wav"
    soundfile.write(path, (samples / np.abs(samples).max() * 0.8).astype(np.float32), voice.SAMPLE_RATE)
    return path


class Client:
    def __init__(self, port: int):
        self.port, self.cookie = port, ""

    def request(self, method: str, path: str, body: bytes = b"", headers: dict | None = None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        connection.request(method, path, body, {"Cookie": self.cookie, **(headers or {})})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, dict(response.getheaders()), data

    def sign_in(self, password: str) -> None:
        body = urllib.parse.urlencode({"password": password}).encode()
        _, headers, _ = self.request("POST", "/login", body, {"Content-Type": "application/x-www-form-urlencoded"})
        self.cookie = headers["Set-Cookie"].split(";")[0]

    def make(self, fields: dict[str, str], wav: Path) -> str:
        boundary = secrets.token_hex(12)
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                 for k, v in fields.items()]
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{wav.name}"\r\n'
                     "Content-Type: audio/wav\r\n\r\n".encode() + wav.read_bytes() + b"\r\n")
        body = b"".join(parts) + f"--{boundary}--\r\n".encode()
        kind = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        _, headers, _ = self.request("POST", "/jobs", body, kind)
        return headers["Location"]


def relative(page: str, up: str, home: str) -> str:
    """Links to the page's own fonts and icons, `up` ("" or "../"...) from here, and to its home page."""
    page = page.replace("url(/assets/", f"url({up}assets/").replace('href="/assets/', f'href="{up}assets/')
    for name in ("manifest.webmanifest", "icon-192.png", "apple-touch-icon.png"):
        page = page.replace(f'href="/{name}"', f'href="{up}{name}"')
    page = re.sub(r'<form method="post" action="/logout">.*?</form>', "", page)  # nobody signs in here
    return page.replace('href="/"', f'href="{home}"').replace("</style>", STYLE + "</style>", 1)


def in_the_other(page: str, language: str, up: str, where: str) -> str:
    """The link at the top to the same page in the other language."""
    other = next(one for one in LANGUAGES if one != language)
    return page.replace(f'href="?lang={other}"', f'href="{up + LANGUAGES[other] + where}"')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "site")
    parser.add_argument("pieces", nargs="*", default=list(TUNES), help=f"from: {', '.join(TUNES)}")
    args = parser.parse_args()
    from pieces import PIECES
    from video2sheet import voice

    if not voice.available():
        raise SystemExit("The violin sound is not downloaded: run `video2sheet get-violin` first.")
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        os.environ["VIDEO2SHEET_HOME"] = str(scratch / "home")  # keep this run's sign-in and jobs apart
        from video2sheet import web

        password = secrets.token_urlsafe(18)  # for this run only, never written down
        server = web.serve("127.0.0.1", 0, scratch / "jobs", password=password, max_budget=1.0)
        server.instrument = "violin"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = Client(server.server_address[1])
        client.sign_in(password)

        if args.out.exists():
            shutil.rmtree(args.out)
        (args.out / "assets").mkdir(parents=True)
        made = {}
        for name in args.pieces:
            piece = next(p for p in PIECES if p.name == name)
            wav = recording(name, scratch)
            path = client.make({"kind": "quick", "instrument": "violin", "time_signature": piece.time_signature,
                                "title": TUNES[name]}, wav)
            job = server.jobs.get(path.rsplit("/", 1)[1])
            while job.status in ("waiting", "running"):
                time.sleep(0.2)
            if job.status != "done":
                raise SystemExit(f"{name}: the score could not be made ({job.error}).")
            slug = name.replace("_", "-")
            folder = args.out / slug
            folder.mkdir()
            for key, file in FILES.items():
                if key in job.files:
                    (folder / file).write_bytes(client.request("GET", f"{path}/{key}")[2])
            for language, at in LANGUAGES.items():
                files, up = f"../../{slug}/" if at else "", "../../" if at else "../"
                page = client.request("GET", path, headers={"Accept-Language": language})[2].decode()
                for key, file in FILES.items():
                    page = page.replace(f'"{path}/{key}"', f'"{files}{file}"')
                # Writing it again and removing it need the server.
                served = r'<section class="sheet" id="correct">.*?</section>|<details class="remove">.*?</details>'
                page = re.sub(served, "", page, flags=re.DOTALL)
                page = page.replace('<a class="go" href=', SCORE_NOTE[language] + '<a class="go" href=', 1)
                page = in_the_other(relative(page, up, "../"), language, up, f"{slug}/")
                if "/jobs/" in page:
                    raise RuntimeError(f"The page of {slug} still has a link or a form that needs the server.")
                (args.out / at / slug).mkdir(parents=True, exist_ok=True)
                (args.out / at / slug / "index.html").write_text(page, encoding="utf-8")
            made[path] = slug
            print(f"{name}: {job.headline}")

        for language, at in LANGUAGES.items():
            up = "../" if at else ""
            home = client.request("GET", "/", headers={"Accept-Language": language})[2].decode()
            home = re.sub(r'<form class="sheet" id="new"[^>]*>', f'{NOTE[language]}<form class="sheet" id="new" inert>',
                          home, count=1)
            home = re.sub(r"<script>.*?</script>", "", home, flags=re.DOTALL)  # it only sends the form
            home = re.sub(r'<p class="small">.*?</p>|<span class="about">.*?</span>', "", home)  # spending, ages
            for path, slug in made.items():
                home = home.replace(f'href="{path}"', f'href="{slug}/"')
            (args.out / at / "index.html").write_text(in_the_other(relative(home, up, "./"), language, up, ""),
                                                      encoding="utf-8")
        for name in web.FONTS:
            shutil.copy(web.ASSETS / name, args.out / "assets" / name)
        shutil.copy(web.ASSETS / "GUST-FONT-LICENSE.txt", args.out / "assets")
        for icon in ("icon-192.png", "icon-512.png", "apple-touch-icon.png", "manifest.webmanifest"):
            (args.out / icon).write_bytes(client.request("GET", f"/{icon}")[2])
        (args.out / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
        server.shutdown()
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
