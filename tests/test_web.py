"""The password-protected web page, driven over real HTTP on a free port."""

import base64
import hashlib
import html
import http.client
import json
import re
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
import soundfile

import synth
from video2sheet import sound, web

PASSWORD = "correct horse battery"


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    server = web.serve("127.0.0.1", 0, tmp_path / "jobs", password=PASSWORD, max_budget=2.0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, method, path, body=b"", headers=None, cookie=None):
    connection = http.client.HTTPConnection(*server.server_address[:2], timeout=60)
    headers = dict(headers or {})
    if cookie:
        headers["Cookie"] = cookie
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    found = dict(response.getheaders())
    if "Location" in found:
        found["Location"] = found["Location"].partition("#")[0]  # as a browser asks for it
    return response.status, found, data


def sign_in(server, password=PASSWORD):
    status, headers, _ = call(server, "POST", "/login", f"password={password}".encode(),
                              {"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 303
    return headers["Set-Cookie"].split(";")[0]


def multipart(fields, file=None):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    if file:
        name, data = file
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                     "Content-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n")
    else:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename=""\r\n'
                     "Content-Type: application/octet-stream\r\n\r\n\r\n".encode())
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def wait_for(server, path, cookie, until=("done", "stopped", "failed"), seconds=120):
    deadline = time.time() + seconds
    job_id = path.rsplit("/", 1)[-1]
    while time.time() < deadline:
        job = server.jobs.get(job_id)
        if job.status in until:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job still {job.status}")


def test_nothing_works_without_the_password(server):
    status, _, page = call(server, "GET", "/")
    assert status == 200 and b'type="password"' in page and b"Make the score" not in page
    assert call(server, "GET", "/jobs/0123456789ab")[0] == 303
    body, headers = multipart({"link": "https://example.com/x", "kind": "quick"})
    assert call(server, "POST", "/jobs", body, headers)[0] == 303
    assert server.jobs.recent() == []
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    status, _, page = call(server, "POST", "/login", b"password=guess", form)
    assert status == 401 and b"Wrong password" in page
    assert call(server, "GET", "/", cookie="v2s_session=made-up")[2].count(b'type="password"') == 1
    assert call(server, "GET", "/health")[2] == b"ok"


def test_a_phone_can_be_remembered(server):
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    _, headers, _ = call(server, "POST", "/login", f"password={PASSWORD}&remember=1".encode(), form)
    assert f"Max-Age={web.REMEMBER_SECONDS}" in headers["Set-Cookie"]
    _, headers, _ = call(server, "POST", "/login", f"password={PASSWORD}".encode(), form)
    assert f"Max-Age={web.SESSION_SECONDS}" in headers["Set-Cookie"]


def test_sign_ins_outlive_a_restart_but_not_a_new_password(tmp_path):
    now = [1_000_000.0]
    gate = web.Gate(PASSWORD, clock=lambda: now[0], state=tmp_path)
    kept = gate.sign_in("a", PASSWORD, remember=True)
    gone = gate.sign_in("a", PASSWORD, remember=True)
    gate.sign_out(gone)
    restarted = web.Gate(PASSWORD, clock=lambda: now[0], state=tmp_path)
    assert restarted.valid(kept) and not restarted.valid(gone)
    assert not web.Gate("a different password", clock=lambda: now[0], state=tmp_path).valid(kept)
    assert not restarted.valid(kept[:-1] + ("0" if kept[-1] != "0" else "1"))  # tampered
    assert not restarted.valid("9999999999.made-up.0000") and not restarted.valid("garbage ü")
    now[0] += web.REMEMBER_SECONDS + 1
    assert not restarted.valid(kept)
    assert oct((tmp_path / "web-secret").stat().st_mode & 0o777) == "0o600"


def test_the_home_screen_icon_needs_no_sign_in(server):
    status, headers, data = call(server, "GET", "/manifest.webmanifest")
    assert status == 200 and headers["Content-Type"] == "application/manifest+json"
    assert b'"/icon-512.png"' in data
    for path in ("/icon-192.png", "/icon-512.png", "/apple-touch-icon.png"):
        status, headers, data = call(server, "GET", path)
        assert status == 200 and headers["Content-Type"] == "image/png" and data.startswith(b"\x89PNG")


def test_the_fonts_need_no_sign_in_and_nothing_else_is_served_with_them(server):
    page = call(server, "GET", "/")[2]
    for name in web.FONTS:
        assert f"/assets/{name}".encode() in page or name == "schola-bold.woff2"
        status, headers, data = call(server, "GET", f"/assets/{name}")
        assert status == 200 and headers["Content-Type"] == "font/woff2" and data.startswith(b"wOF2")
        assert "max-age" in headers["Cache-Control"]
    for path in ("/assets/GUST-FONT-LICENSE.txt", "/assets/../web.py", "/assets/", "/assets/%2e%2e/web.py"):
        assert call(server, "GET", path)[0] == 404


def test_the_page_writes_for_the_chosen_instrument(server, monkeypatch):
    server.instrument = "violin"
    cookie = sign_in(server)
    page = call(server, "GET", "/", cookie=cookie)[2]
    assert b'name="instrument" value="violin" checked>' in page and page.count(b' checked>') == 3  # + time, how
    # The time signature is asked next to the instrument, not folded away with the other options:
    # "Work it out" first, then each one the page knows, drawn as in a score.
    assert page.count(b'name="time_signature"') == 1 + len(web.TIME_SIGNATURES)
    assert page.rindex(b'name="time_signature"') < page.index(b"<details>")
    assert b'name="time_signature" value="" checked><span>Work it out</span>' in page
    assert b'aria-label="6/8"' in page
    seen = {}
    monkeypatch.setattr(web, "run_job", lambda job, limit: seen.update(job.options))
    body, headers = multipart({"link": "https://youtu.be/abc", "instrument": "violin"})
    assert call(server, "POST", "/jobs", body, headers, cookie)[0] == 303
    deadline = time.time() + 10
    while not seen and time.time() < deadline:
        time.sleep(0.05)
    assert seen["arrangement"] == "violin" and seen["kind"] == "quick"
    body, headers = multipart({"link": "https://youtu.be/abc", "instrument": "tuba"})
    assert b"Unknown instrument" in call(server, "POST", "/jobs", body, headers, cookie)[2]


def test_the_score_line_says_what_was_written():
    summary = {"meter": {"time_signature": "6/8", "bpm": 58.4}, "key": "D minor", "pages": 2,
               "bar_starts_s": [[0, 0.5], [1, 1.2], [2, 3.0]]}
    line = web._score_line(summary)
    assert 'aria-label="dotted quarter note"' in line and "<span>= 58</span>" in line  # the beat of 6/8
    assert 'aria-label="6/8"' in line and '<span class="key">D minor</span>' in line
    assert '<span class="size">3 bars, 2 pages</span>' in line
    assert web._first_bar(summary) == 0  # it starts with an upbeat
    line = web._score_line({"meter": {"time_signature": "2/2", "bpm": 70}, "bar_starts_s": [[1, 0.0]], "pages": 1})
    assert 'aria-label="half note"' in line and "1 bar, 1 page" in line
    assert web._score_line({}) == "" and web._score_line({"meter": "?", "key": 3, "bar_starts_s": 5}) == ""
    assert web._first_bar({}) == 1 and web._first_bar({"bar_starts_s": [["x"]]}) == 1


def test_range_notes_say_what_was_moved():
    assert web._range_notes({"octave_shift": 12, "low_notes_raised": 1}) == [
        "Moved up 1 octave to fit the violin.", "1 note below the open G string was raised an octave."]
    assert web._range_notes({"octave_shift": 0}) == []


def test_signing_in_and_out(server):
    cookie = sign_in(server)
    status, headers, page = call(server, "GET", "/", cookie=cookie)
    assert status == 200 and b"Make the score" in page
    policy = dict(rule.strip().split(" ", 1) for rule in headers["Content-Security-Policy"].split(";"))
    assert policy["script-src"] == web._SCRIPT_HASHES  # no script runs but the page's own, by its hash
    assert page.count(b"<script") == 1  # only the one that sends the form
    assert call(server, "POST", "/logout", cookie=cookie)[0] == 303
    assert b'type="password"' in call(server, "GET", "/", cookie=cookie)[2]


def test_wrong_passwords_lock_the_door():
    now = [0.0]
    gate = web.Gate(PASSWORD, clock=lambda: now[0])
    for _ in range(web.LOCK_AFTER):
        assert gate.sign_in("a", "nope") is None
    assert gate.locked("a") > 0
    assert gate.sign_in("a", PASSWORD) is None  # even the right one, while locked
    assert gate.sign_in("b", PASSWORD) is not None  # another address is not locked
    now[0] += web.LOCK_SECONDS + 1
    token = gate.sign_in("a", PASSWORD)
    assert token and gate.valid(token)
    now[0] += web.SESSION_SECONDS + 1
    assert not gate.valid(token)

    for client in range(web.OVERALL_LIMIT):  # many addresses guessing at once lock everyone out
        gate.sign_in(f"guesser{client}", "nope")
    assert gate.locked("owner") > 0


@pytest.mark.parametrize(
    "peer, headers, expected",
    [
        ("93.184.216.34", {"X-Forwarded-For": "5.6.7.8"}, "93.184.216.34"),  # direct: headers ignored
        ("93.184.216.34", {"CF-Connecting-IP": "5.6.7.8"}, "93.184.216.34"),
        ("127.0.0.1", {"CF-Connecting-IP": "5.6.7.8"}, "5.6.7.8"),  # Cloudflare Tunnel
        ("10.0.0.2", {"X-Forwarded-For": "1.2.3.4, 5.6.7.8"}, "5.6.7.8"),  # a proxy appended
        ("10.0.0.2", {"X-Forwarded-For": "5.6.7.8, 10.0.0.9"}, "5.6.7.8"),
        ("::ffff:127.0.0.1", {}, "::ffff:127.0.0.1"),
    ],
)
def test_lockouts_count_the_real_visitor(peer, headers, expected):
    class Request:
        client_address = (peer, 1234)

    Request.headers = headers
    assert web.Handler._client(Request()) == expected


def test_a_short_password_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least"):
        web.serve("127.0.0.1", 0, tmp_path, password="short")
    with pytest.raises(ValueError, match="instrument"):
        web.serve("127.0.0.1", 0, tmp_path, password=PASSWORD, instrument="tuba")


def test_bad_requests_are_explained(server):
    cookie = sign_in(server)
    for fields, problem in (
        ({"kind": "quick"}, b"Give a video link or choose an audio file"),
        ({"link": "ftp://example.com/song", "kind": "quick"}, b"must start with https://"),
        ({"link": "https://example.com/v", "kind": "quick", "bpm": "900"}, b"between 30 and 300"),
        ({"link": "https://example.com/v", "kind": "make", "budget": "50"}, b"between 0.5 and 2"),
    ):
        body, headers = multipart(fields)
        status, _, page = call(server, "POST", "/jobs", body, headers, cookie)
        assert status == 400 and problem in page
    body, headers = multipart({"kind": "quick"}, ("notes.txt", b"hello"))
    assert b"Give an audio or video file" in call(server, "POST", "/jobs", body, headers, cookie)[2]


def test_a_job_runs_and_only_its_files_can_be_downloaded(server, monkeypatch):
    seen = {}

    def fake_job(job, monthly_limit):
        seen["options"], seen["source"] = job.options, job.source
        job.log.append("Listening...")
        pdf = job.directory / "score.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        (job.directory / "secret.txt").write_text("not for download")
        job.files = {"pdf": pdf}
        job.headline = "Twinkle: 4/4, C major."
        job.status = "done"

    monkeypatch.setattr(web, "run_job", fake_job)
    cookie = sign_in(server)
    body, headers = multipart({"kind": "make", "budget": "1.5", "time_signature": "3/4", "start": "0:30",
                               "hint": "a waltz"}, ("my song.mp3", b"ID3 fake audio"))
    status, response_headers, _ = call(server, "POST", "/jobs", body, headers, cookie)
    assert status == 303
    path = response_headers["Location"]
    job = wait_for(server, path, cookie)
    assert job.status == "done" and job.label == "my song.mp3"
    assert seen["source"].endswith("recording.mp3")
    assert seen["options"]["budget"] == 1.5 and seen["options"]["time_signature"] == "3/4"
    assert seen["options"]["start"] == 30 and seen["options"]["hint"] == "a waltz"

    status, _, page = call(server, "GET", path, cookie=cookie)
    assert b"Twinkle: 4/4, C major." in page and b"Open the sheet music (PDF)" in page
    status, headers, data = call(server, "GET", f"{path}/pdf", cookie=cookie)
    assert status == 200 and data == b"%PDF-1.4 fake"
    assert headers["Content-Disposition"].startswith("inline")  # opens in the phone's PDF viewer
    assert call(server, "GET", f"{path}/pdf")[0] == 303  # not signed in
    for other in ("secret", "../secret.txt", "musicxml", "%2e%2e/secret.txt"):
        assert call(server, "GET", f"{path}/{other}", cookie=cookie)[0] == 404


def test_the_score_can_be_heard_on_the_page(server, monkeypatch):
    sound = bytes(range(256)) * 40  # stands in for the MP3: what matters is which bytes come back

    def fake_job(job, monthly_limit):
        (job.directory / "score.pdf").write_bytes(b"%PDF-1.4 fake")
        (job.directory / "score.mp3").write_bytes(sound)
        job.files = {"pdf": job.directory / "score.pdf", "audio": job.directory / "score.mp3"}
        job.status = "done"

    monkeypatch.setattr(web, "run_job", fake_job)
    cookie = sign_in(server)
    body, headers = multipart({"link": "https://example.com/v", "kind": "quick"})
    path = call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"]
    assert wait_for(server, path, cookie).status == "done"

    page = call(server, "GET", path, cookie=cookie)[2].decode()
    assert f'<audio controls preload="none" src="{path}/audio"></audio>' in page
    status, headers, data = call(server, "GET", f"{path}/audio", cookie=cookie)
    assert status == 200 and data == sound
    assert headers["Content-Type"] == "audio/mpeg" and headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Disposition"].startswith("inline")  # plays in the page

    # A phone's player fetches the sound a piece at a time.
    for asked, first, last in (("bytes=0-1", 0, 1), ("bytes=100-", 100, len(sound) - 1),
                               ("bytes=-50", len(sound) - 50, len(sound) - 1),
                               ("bytes=10000-99999", 10000, len(sound) - 1)):
        status, headers, data = call(server, "GET", f"{path}/audio", headers={"Range": asked}, cookie=cookie)
        assert status == 206 and data == sound[first:last + 1]
        assert headers["Content-Range"] == f"bytes {first}-{last}/{len(sound)}"
    status, headers, _ = call(server, "GET", f"{path}/audio", headers={"Range": "bytes=99999-"}, cookie=cookie)
    assert status == 416 and headers["Content-Range"] == f"bytes */{len(sound)}"
    status, _, data = call(server, "GET", f"{path}/audio", headers={"Range": "bytes=0-1,5-9"}, cookie=cookie)
    assert status == 200 and data == sound  # several pieces at once: the whole file
    assert call(server, "GET", f"{path}/audio", headers={"Range": "bytes=0-1"})[0] == 303  # not signed in


@pytest.mark.parametrize("with_bars", [True, False])
def test_the_page_follows_the_score_as_it_plays(server, monkeypatch, with_bars):
    def fake_job(job, monthly_limit):
        for name, data in (("score.html", b"<svg></svg>"), ("score.mp3", b"ID3 fake")):
            (job.directory / name).write_bytes(data)
        if with_bars:
            sound.bars_file(job.directory / "score.mp3").write_text(json.dumps({"bar_starts_s": [0, 2.4, 4.8]}))
        job.files = {"html": job.directory / "score.html", "audio": job.directory / "score.mp3"}
        job.status = "done"

    monkeypatch.setattr(web, "run_job", fake_job)
    cookie = sign_in(server)
    body, headers = multipart({"link": "https://example.com/v", "kind": "quick"})
    path = call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"]
    assert wait_for(server, path, cookie).status == "done"

    status, headers, page = call(server, "GET", path, cookie=cookie)
    page = page.decode()
    assert status == 200 and f'<iframe id="score" src="{path}/html"' in page
    scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
    if not with_bars:  # an older score: the sound plays, nothing is marked
        assert f'<audio id="sound" controls preload="none" src="{path}/audio"></audio>' in page and not scripts
        assert 'id="deck"' not in page
        return
    assert f'<audio id="sound" controls preload="none" src="{path}/audio" data-bars="0 2.4 4.8"></audio>' in page
    assert "tap a bar to play from there" in page
    # The page's own player: hidden until the script shows it in place of the browser's controls.
    assert '<div class="deck" id="deck" data-first="1" hidden>' in page and 'id="where">3 bars</p>' in page
    assert '<div class="strip" id="strip" role="slider" tabindex="0" aria-label="Bar" hidden>' in page
    # The browser runs the page's script only if its hash is the one the policy names.
    assert len(scripts) == 1
    digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in headers["Content-Security-Policy"]


def test_the_recording_and_the_score_can_be_heard_in_turn(server, monkeypatch):
    """A small copy of the recording is kept beside the score, with when each bar starts in it,
    so the page can switch between the two at the same bar. A score written again shares it, and
    only the scores listed on the home page keep theirs."""
    def copy(recording, path):
        path.write_bytes(b"ID3 small copy of " + recording.read_bytes())
        return path

    monkeypatch.setattr(sound, "listening_copy", copy)

    def fake_job(job, monthly_limit):
        if job.kind != "again":
            (job.directory / "audio.webm").write_bytes(b"the downloaded recording")
        for name, data in (("score.html", b"<svg></svg>"), ("score.mp3", b"ID3 fake")):
            (job.directory / name).write_bytes(data)
        sound.bars_file(job.directory / "score.mp3").write_text(
            json.dumps({"bar_starts_s": [0, 2.4, 4.8], "recording_s": [1.5, 3.9, 6.1]}))
        job.files = {"html": job.directory / "score.html", "audio": job.directory / "score.mp3"}
        web.keep_recording(job)
        job.status = "done"

    monkeypatch.setattr(web, "run_job", fake_job)
    cookie = sign_in(server)
    body, headers = multipart({"link": "https://example.com/v", "kind": "quick"})
    path = call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"]
    job = wait_for(server, path, cookie)
    assert job.status == "done" and job.files["original"] == job.directory / web.ORIGINAL

    status, headers, page = call(server, "GET", path, cookie=cookie)
    page = page.decode()
    assert (f'data-bars="0 2.4 4.8" data-played="1.5 3.9 6.1" data-score="{path}/audio" '
            f'data-recording="{path}/original"') in page
    assert 'data-source="score" aria-pressed="true">The score</button>' in page
    assert 'data-source="recording" aria-pressed="false">The recording</button>' in page
    assert "switch between them" in page and ">The recording</a>" not in page  # not among the files to save
    script = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in headers["Content-Security-Policy"]
    status, headers, data = call(server, "GET", f"{path}/original", cookie=cookie)
    assert status == 200 and data == b"ID3 small copy of the downloaded recording"
    assert headers["Content-Type"] == "audio/mpeg" and headers["Content-Disposition"].startswith("inline")
    status, _, data = call(server, "GET", f"{path}/original", headers={"Range": "bytes=0-2"}, cookie=cookie)
    assert status == 206 and data == b"ID3"
    for _ in range(50):  # the download itself goes once the job is over
        if not (job.directory / "audio.webm").exists():
            break
        time.sleep(0.1)
    assert not (job.directory / "audio.webm").exists()

    # Written again from the same notes: the same recording, not a second copy of it.
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    job.others = [{"reading": 0, "move": 1, "label": "Bar lines one beat later"}]
    again_path = call(server, "POST", f"{path}/again", b"other=0", form, cookie)[1]["Location"]
    again = wait_for(server, again_path, cookie)
    assert again.files["original"].read_bytes() == job.files["original"].read_bytes()
    assert again.files["original"].stat().st_ino == job.files["original"].stat().st_ino

    # Bars counted differently in the recording than in the score: the score's sound only.
    sound.bars_file(again.files["audio"]).write_text(json.dumps({"bar_starts_s": [0, 2.4], "recording_s": [1.5]}))
    page = call(server, "GET", again_path, cookie=cookie)[2].decode()
    assert 'data-bars="0 2.4"></audio>' in page and 'id="source"' not in page

    # Older than the scores listed on the home page: the recording goes, the score stays.
    monkeypatch.setattr(web, "RECENT", 2)
    body, headers = multipart({"link": "https://example.com/w", "kind": "quick"})
    newest = wait_for(server, call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"], cookie)
    for _ in range(50):
        if "original" not in job.files:
            break
        time.sleep(0.1)
    assert "original" not in job.files and not (job.directory / web.ORIGINAL).exists()
    assert "original" in again.files and "original" in newest.files and "html" in job.files
    assert call(server, "GET", f"{path}/original", cookie=cookie)[0] == 404
    page = call(server, "GET", path, cookie=cookie)[2].decode()
    assert 'data-bars="0 2.4 4.8"></audio>' in page and 'id="source"' not in page


def test_a_real_quick_job_from_an_upload(server, tmp_path):
    recording = tmp_path / "twinkle.wav"
    synth.render(synth.twinkle(bpm=100), recording)
    cookie = sign_in(server)
    body, headers = multipart({"kind": "quick", "model": "general", "title": "Twinkle", "time_signature": "4/4"},
                              ("twinkle.wav", recording.read_bytes()))
    status, response_headers, _ = call(server, "POST", "/jobs", body, headers, cookie)
    assert status == 303
    job = wait_for(server, response_headers["Location"], cookie)
    assert job.status == "done", job.error
    assert job.label == "Twinkle" and job.headline.endswith("1 page(s).")
    status, headers, data = call(server, "GET", response_headers["Location"] + "/pdf", cookie=cookie)
    assert status == 200 and data.startswith(b"%PDF")
    status, headers, data = call(server, "GET", response_headers["Location"] + "/html", cookie=cookie)
    assert status == 200 and b"<svg" in data and "inline" in headers["Content-Disposition"]
    status, headers, data = call(server, "GET", response_headers["Location"] + "/audio", cookie=cookie)
    assert status == 200 and headers["Content-Type"] in ("audio/mpeg", "audio/x-wav", "audio/wav") and data
    # Each bar's start in the score's sound and in the recording, and a small copy of the recording.
    bars = json.loads(sound.bars_file(job.files["audio"]).read_text())
    assert len(bars["recording_s"]) == len(bars["bar_starts_s"]) > 1
    assert bars["recording_s"] == sorted(bars["recording_s"]) and bars["recording_s"][0] >= 0
    assert bars["recording_s"][-1] < soundfile.info(str(recording)).duration
    assert ("original" in job.files) == bool(sound.shutil.which("ffmpeg"))
    assert not (job.directory / "recording.wav").exists()

    # Bar lines in the wrong place: write it again from the same notes with another placing.
    path = response_headers["Location"]
    page = call(server, "GET", path, cookie=cookie)[2].decode()
    assert "Bar lines in the wrong place?" in page and job.others
    assert f'action="{path}/again#correct"' in page and html.escape(job.others[0]["label"]) in page
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    status, again_headers, _ = call(server, "POST", f"{path}/again", b"other=0", form, cookie)
    assert status == 303 and again_headers["Location"] != path
    again = wait_for(server, again_headers["Location"], cookie)
    assert again.status == "done", again.error
    assert again.kind == "again" and again.label == "Twinkle" and again.directory != job.directory
    assert f"Written again: {job.others[0]['label']}." in again.notes
    assert call(server, "GET", again_headers["Location"] + "/pdf", cookie=cookie)[2].startswith(b"%PDF")
    for bad in (b"other=99", b"other=-1", b"other=x", b""):
        status, _, page = call(server, "POST", f"{path}/again", bad, form, cookie)
        assert status == 400 and b"can no longer be written again" in page
    assert call(server, "POST", "/jobs/000000000000/again", b"other=0", form, cookie)[0] == 400
    assert call(server, "POST", f"{path}/again", b"other=0", form)[0] == 303  # not signed in: to the sign-in page

    # Out of step from some bar on: move the bar lines from that bar on.
    page = call(server, "GET", path, cookie=cookie)[2].decode()
    assert 'name="bar"' in page and '<option value="1">one beat later</option>' in page
    assert '<option value="-3">three beats earlier</option>' in page
    status, moved_headers, _ = call(server, "POST", f"{path}/again", b"bar=2&beats=2", form, cookie)
    assert status == 303
    moved = wait_for(server, moved_headers["Location"], cookie)
    assert moved.status == "done", moved.error
    assert "Written again: from bar 2 on, bar lines two beats later." in moved.notes
    assert len(moved.options["realign"]) == 1 and moved.options["realign"][0][1] == 2
    status, twice_headers, _ = call(server, "POST", moved_headers["Location"] + "/again", b"bar=3&beats=-1", form,
                                    cookie)
    twice = wait_for(server, twice_headers["Location"], cookie)
    assert twice.status == "done" and [beats for _, beats in twice.options["realign"]] == [2, -1]
    status, other_headers, _ = call(server, "POST", twice_headers["Location"] + "/again", b"other=0", form, cookie)
    assert wait_for(server, other_headers["Location"], cookie).options["realign"] == []  # another reading: afresh
    for bad, message in ((b"bar=999&beats=1", b"Give the number of a bar"), (b"bar=x&beats=1", b"Give the number"),
                         (b"bar=2&beats=4", b"can move by 1 to 3 beats"), (b"bar=2&beats=0", b"can move by 1 to 3")):
        status, _, page = call(server, "POST", f"{path}/again", bad, form, cookie)
        assert status == 400 and message in page


def test_scores_outlive_a_restart_and_their_audio_is_freed(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))

    def fake_job(job, monthly_limit):
        job.directory.mkdir(parents=True, exist_ok=True)
        (job.directory / "audio.wav").write_bytes(b"RIFF big audio")
        pdf = job.directory / "score.pdf"
        pdf.write_bytes(b"%PDF-1.4 kept")
        job.files, job.headline, job.status = {"pdf": pdf}, "Twinkle: 4/4, C major.", "done"
        job.others = [{"reading": 0, "move": 1, "label": "Bar lines one beat later"}]

    monkeypatch.setattr(web, "run_job", fake_job)
    first = web.serve("127.0.0.1", 0, tmp_path / "jobs", password=PASSWORD)
    threading.Thread(target=first.serve_forever, daemon=True).start()
    body, headers = multipart({"link": "https://youtu.be/abc"})
    path = call(first, "POST", "/jobs", body, headers, sign_in(first))[1]["Location"]
    job = wait_for(first, path, None)
    assert (job.directory / "job.json").is_file() and (job.directory / "score.pdf").is_file()
    assert not (job.directory / "audio.wav").exists()  # the audio is not needed once the score is written
    first.shutdown()
    first.server_close()

    # A job that was still running when the page stopped, and two folders it must not trust.
    jobs = tmp_path / "jobs"
    unfinished = web.WebJob("0123456789ab", "quick", "half done", "https://youtu.be/x", jobs / "0123456789ab", {},
                            status="running")
    web.save_job(unfinished)
    (unfinished.directory / "audio.wav").write_bytes(b"RIFF")
    (tmp_path / "jobs" / "secret.txt").write_text("not for download")
    tampered = web.WebJob("ba9876543210", "quick", "tampered", "x", tmp_path / "jobs" / "ba9876543210", {},
                          status="done", files={"pdf": tmp_path / "jobs" / "ba9876543210" / "score.pdf"})
    web.save_job(tampered)
    record = json.loads((tampered.directory / "job.json").read_text())
    record["files"] = {"pdf": "../secret.txt", "secret": "score.pdf"}
    (tampered.directory / "job.json").write_text(json.dumps(record))
    (tampered.directory / "score.pdf").write_bytes(b"%PDF")
    copied = tmp_path / "jobs" / "cccccccccccc"
    copied.mkdir()
    (copied / "job.json").write_text((tampered.directory / "job.json").read_text())  # its id is not its folder's

    again = web.serve("127.0.0.1", 0, tmp_path / "jobs", password=PASSWORD)
    threading.Thread(target=again.serve_forever, daemon=True).start()
    try:
        cookie = sign_in(again)
        home = call(again, "GET", "/", cookie=cookie)[2].decode()
        assert f'href="{path}"' in home and "half done" in home and "cccccccccccc" not in home
        page = call(again, "GET", path, cookie=cookie)[2].decode()
        assert "Twinkle: 4/4, C major." in page and "Bar lines one beat later" in page
        assert call(again, "GET", f"{path}/pdf", cookie=cookie)[2] == b"%PDF-1.4 kept"
        stopped = again.jobs.get("0123456789ab")
        assert stopped.status == "failed" and "restarted" in stopped.error
        assert not (unfinished.directory / "audio.wav").exists()
        assert again.jobs.get("ba9876543210").files == {}
        assert call(again, "GET", "/jobs/ba9876543210/pdf", cookie=cookie)[0] == 404
    finally:
        again.shutdown()
        again.server_close()


FORM = {"Content-Type": "application/x-www-form-urlencoded"}


@pytest.fixture
def quick(server, tmp_path):
    """A real score on the page, with its path and the cookie to see it."""
    recording = tmp_path / "twinkle.wav"
    synth.render(synth.twinkle(bpm=100), recording)
    cookie = sign_in(server)
    body, headers = multipart({"kind": "quick", "model": "general", "instrument": "violin", "time_signature": "4/4"},
                              ("My_little star.wav", recording.read_bytes()))
    path = call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"]
    job = wait_for(server, path, cookie)
    assert job.status == "done", job.error
    return job, path, cookie


def visible(page: str) -> str:
    """The words of a page: what is between the tags, and what is read out or shown as a placeholder."""
    page = re.sub(r"<(script|style|svg|pre)\b.*?</\1>", " ", page, flags=re.DOTALL)
    said = re.findall(r'(?:placeholder|aria-label|title)="([^"]*)"', page)
    return html.unescape(" | ".join([*re.sub(r"<[^>]+>", "|", page).split("|"), *said]))


def test_a_score_is_corrected_and_removed(server, quick):
    job, path, cookie = quick
    assert job.label == "My little star"  # the file's name is the title of a quick score
    summary = json.loads((job.directory / "summary.json").read_text())
    page = call(server, "GET", path, cookie=cookie)[2].decode()
    assert f'<option value="{summary["key"]}" selected>' in page and '<option value="4/4" selected>4/4' in page
    same = f"time_signature=4/4&key={summary['key']}&title=My+little+star".encode()
    status, _, refused = call(server, "POST", f"{path}/again", same, FORM, cookie)
    assert b'id="score"' in refused  # said on the score's own page, not over the form for a new one
    assert call(server, "GET", f"{path}/again", cookie=cookie)[1]["Location"] == path  # reloaded
    assert status == 400 and b"Change the time signature, the key or the title first." in refused
    for bad in (b"time_signature=7/8", b"time_signature=4/4&key=H+major"):
        assert call(server, "POST", f"{path}/again", bad, FORM, cookie)[0] == 400

    change = b"time_signature=2/4&key=A+major&title=Twinkle"
    fixed_path = call(server, "POST", f"{path}/again", change, FORM, cookie)[1]["Location"]
    fixed = wait_for(server, fixed_path, cookie)
    assert fixed.status == "done", fixed.error
    written = json.loads((fixed.directory / "summary.json").read_text())
    assert (written["meter"]["time_signature"], written["key"], written["title"]) == ("2/4", "A major", "Twinkle")
    assert fixed.options["again"] == "2/4; A major; new title"
    home = call(server, "GET", "/", cookie=cookie)[2].decode()
    assert "2/4; A major; new title, just now" in home  # the list tells the two apart

    assert call(server, "POST", f"{path}/remove")[0] == 303 and job.directory.is_dir()  # not signed in
    assert call(server, "POST", f"{path}/remove", cookie=cookie)[0] == 303
    assert not job.directory.exists() and call(server, "GET", path, cookie=cookie)[0] == 404
    assert call(server, "GET", f"{fixed_path}/pdf", cookie=cookie)[2].startswith(b"%PDF")  # it stands on its own


def test_a_score_in_use_is_not_removed(server, tmp_path):
    jobs = server.jobs
    done = web.WebJob("a" * 12, "quick", "x", "x", tmp_path / ("a" * 12), {}, status="done")
    again = web.WebJob("b" * 12, "again", "x", str(done.directory), tmp_path / ("b" * 12), {}, status="running")
    done.directory.mkdir()
    jobs._jobs.update({done.id: done, again.id: again})
    with pytest.raises(ValueError, match="being written from this one"):
        jobs.remove(done)
    with pytest.raises(ValueError, match="stop it first"):
        jobs.remove(again)
    again.status = "done"
    jobs.remove(done)
    assert not done.directory.exists() and jobs.get(done.id) is None


def test_a_running_job_can_be_stopped(server, monkeypatch):
    def slow_job(job, monthly_limit):
        for _ in range(400):
            job.check()
            time.sleep(0.05)

    monkeypatch.setattr(web, "run_job", slow_job)
    cookie = sign_in(server)
    body, headers = multipart({"link": "Listen! https://youtu.be/abc?si=1"})  # as a phone shares it
    path = call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"]
    wait_for(server, path, cookie, until=("running",))
    page = call(server, "GET", path, cookie=cookie)[2].decode()
    assert "<h1>YouTube video</h1>" in page and "https://youtu.be/abc?si=1" in page
    assert call(server, "POST", f"{path}/stop", cookie=cookie)[0] == 303
    job = wait_for(server, path, cookie, seconds=10)
    assert job.status == "failed" and job.error == "You stopped this one."


@pytest.mark.parametrize("text, link", [
    ("https://youtu.be/abc", "https://youtu.be/abc"),
    ("A song - https://www.youtube.com/watch?v=abc&t=3 via @x", "https://www.youtube.com/watch?v=abc&t=3"),
    ("m.youtube.com/watch?v=abc", "https://m.youtube.com/watch?v=abc"),
    ("notyoutube.com/watch", "notyoutube.com/watch"),
])
def test_the_link_is_found_in_what_a_phone_shares(text, link):
    assert web._shared_link(text) == link


def test_a_bad_time_is_explained_and_a_korean_one_is_read(server, monkeypatch):
    seen = {}
    monkeypatch.setattr(web, "run_job", lambda job, limit: seen.update(job.options))
    cookie = sign_in(server)
    body, headers = multipart({"link": "https://youtu.be/abc", "start": "soon"})
    status, _, page = call(server, "POST", "/jobs", body, headers, cookie)
    assert status == 400 and b"Cannot read the time" in page
    body, headers = multipart({"link": "https://youtu.be/abc", "start": "1분 30초", "end": "2m5s"})
    assert call(server, "POST", "/jobs", body, headers, cookie)[0] == 303
    deadline = time.time() + 10
    while not seen and time.time() < deadline:
        time.sleep(0.05)
    assert (seen["start"], seen["end"]) == (90, 125)


def test_the_page_speaks_korean(server, quick):
    _, path, cookie = quick
    phone = {"Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8"}
    assert "비밀번호" in call(server, "GET", "/", headers=phone)[2].decode()
    assert "비밀번호가 맞지 않아요." in call(server, "POST", "/login", b"password=guess", {**FORM, **phone})[2].decode()
    moved = call(server, "POST", f"{path}/again", b"bar=2&beats=1", FORM, cookie)[1]["Location"]
    assert wait_for(server, moved, cookie).status == "done"
    kept = {"video", "sheet", "English", "Claude", "API", "MusicXML", "MuseScore", "Sibelius", "Dorico", "Finale",
            "MIDI", "PDF", "https", "youtu", "be", "My", "little", "star"}
    for where in ("/", path, moved):
        page = call(server, "GET", where, headers=phone, cookie=cookie)[2].decode()
        assert '<html lang="ko">' in page and 'data-words="{' in page
        left = set(re.findall(r"[A-Za-z]{2,}", visible(page))) - kept
        assert not left, f"{where}: still in English: {left}"
        progress = html.unescape(" ".join(re.findall(r"<pre>(.*?)</pre>", page, re.DOTALL)))
        assert not re.search("[A-Za-z]{3,}", progress.replace("My little star", "")), progress
    assert "2마디부터 마디줄을 한 박 뒤로" in page
    refused = call(server, "POST", f"{path}/again", b"bar=2&beats=4", {**FORM, **phone}, cookie)[2].decode()
    assert "마디줄은 1박에서 3박까지 옮길 수 있어요." in refused
    body, headers = multipart({})
    page = call(server, "POST", "/jobs", body, {**headers, **phone}, cookie)[2].decode()
    assert "영상 링크를 붙여 넣거나 녹음 파일을 골라 주세요." in page

    # The link at the top changes it, and the choice outweighs the phone's language.
    status, headers, _ = call(server, "GET", f"{path}?lang=en", headers=phone, cookie=cookie)
    assert status == 303 and headers["Location"] == path
    chosen = headers["Set-Cookie"].split(";")[0]
    assert b"Make another" in call(server, "GET", path, headers=phone, cookie=f"{cookie}; {chosen}")[2]
    assert call(server, "GET", "//evil.example/?lang=ko", cookie=cookie)[1]["Location"] == "/"


def test_a_waiting_job_stops_at_once_and_leaves_the_queue(server, monkeypatch):
    done = threading.Event()
    monkeypatch.setattr(web, "run_job", lambda job, limit: done.wait(20))
    cookie = sign_in(server)
    body, headers = multipart({"link": "https://youtu.be/abc"})
    paths = [call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"]]
    wait_for(server, paths[0], cookie, until=("running",))
    paths += [call(server, "POST", "/jobs", body, headers, cookie)[1]["Location"] for _ in range(web.MAX_WAITING)]
    assert call(server, "POST", "/jobs", body, headers, cookie)[0] == 400  # full
    call(server, "POST", f"{paths[1]}/stop", cookie=cookie)
    job = server.jobs.get(paths[1].rsplit("/", 1)[1])
    assert job.status == "failed" and job.error == "You stopped this one."
    assert call(server, "POST", f"{paths[1]}/remove", cookie=cookie)[0] == 303
    assert call(server, "POST", "/jobs", body, headers, cookie)[0] == 303  # room again
    done.set()
    wait_for(server, paths[-1], cookie, until=("running", "failed", "done"), seconds=10)
    assert not job.directory.exists()  # its turn passed without it


def test_scores_keep_their_files_in_a_relative_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = web.Path("jobs") / ("a" * 12)
    folder.mkdir(parents=True)
    (folder / "score.pdf").write_bytes(b"%PDF")
    job = web.WebJob("a" * 12, "quick", "x", "x", folder, {}, status="done", files={"pdf": folder / "score.pdf"})
    for _ in range(3):  # saved, loaded and saved again
        web.save_job(job)
        job = web.load_job(folder)
        assert list(job.files) == ["pdf"]


def test_an_upload_after_the_sign_in_ran_out_is_read_before_the_answer(server):
    body, headers = multipart({"kind": "quick"}, ("long.wav", bytes(6_000_000)))
    status, headers, _ = call(server, "POST", "/jobs", body, headers)  # a reset connection would raise
    assert status == 303 and headers["Location"] == "/"


@pytest.mark.parametrize("length, status", [("-1", 400), ("1e9", 400), ("150000000", 413)])
def test_a_sign_in_cannot_send_more_than_a_password(server, length, status):
    connection = http.client.HTTPConnection(*server.server_address[:2], timeout=10)
    connection.putrequest("POST", "/login")
    connection.putheader("Content-Length", length)
    connection.endheaders()
    assert connection.getresponse().status == status
    connection.close()


def test_an_empty_file_and_times_the_wrong_way_round_are_explained(server):
    cookie = sign_in(server)
    body, headers = multipart({"kind": "quick"}, ("empty.mp3", b""))
    assert b"That file is empty" in call(server, "POST", "/jobs", body, headers, cookie)[2]
    body, headers = multipart({"link": "https://youtu.be/abc", "start": "0:15", "end": "0:05"})
    assert b"must be later than the start time" in call(server, "POST", "/jobs", body, headers, cookie)[2]


def test_what_went_wrong_is_said_without_commands():
    from video2sheet import piano, spending
    from video2sheet.agent.make import NotSignedIn

    full = OSError(28, "No space left on device")
    for error in (full, NotSignedIn(), spending.LimitReached("--monthly-limit"), RuntimeError(piano.INSTALL_HINT)):
        said = web._explain(error)
        assert "--" not in said and "`" not in said and "Errno" not in said
        assert said in web.strings.KOREAN


def test_the_agents_own_words_are_not_half_translated():
    web.strings.speak("ko")
    try:
        job = web.WebJob("a" * 12, "make", "x", "x", web.Path("x"), {}, status="done",
                         headline="A waltz. Confidence: high. Cost: $0.42 at list prices.",
                         notes=["Bar lines may be off later.", "Its last draft was saved, unreviewed."])
        page = web._job_page(job, 0).decode()
    finally:
        web.strings.speak("en")
    assert "Bar lines may be off later." in page and "마지막 초안을 저장했어요" in page
    assert "A waltz. 확신: 높음. 비용: $0.42" in page


def test_the_demo_has_nothing_that_needs_the_server():
    pages = list((web.Path(__file__).parents[1] / "demo" / "site").rglob("index.html"))
    assert len(pages) == 10
    for page in pages:
        assert "/jobs/" not in page.read_text(encoding="utf-8"), page


def test_a_refused_claude_sign_in_is_said_without_commands(capsys):
    anthropic = pytest.importorskip("anthropic")
    answer = SimpleNamespace(status_code=401, headers={}, request=None)
    said = web._explain(anthropic.AuthenticationError("bad key", response=answer, body=None))
    assert said == web.AGENT_NOT_READY and said in web.strings.KOREAN
    assert "bad key" in capsys.readouterr().err  # the owner can still see why
