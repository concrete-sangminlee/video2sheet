"""The password-protected web page, driven over real HTTP on a free port."""

import http.client
import threading
import time
import uuid

import pytest

import synth
from video2sheet import web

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
    return response.status, dict(response.getheaders()), data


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


def test_signing_in_and_out(server):
    cookie = sign_in(server)
    status, headers, page = call(server, "GET", "/", cookie=cookie)
    assert status == 200 and b"Make the score" in page
    assert "script-src 'none'" in headers["Content-Security-Policy"]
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
    assert b"Twinkle: 4/4, C major." in page and b"Sheet music (PDF)" in page
    status, headers, data = call(server, "GET", f"{path}/pdf", cookie=cookie)
    assert status == 200 and data == b"%PDF-1.4 fake" and "attachment" in headers["Content-Disposition"]
    assert call(server, "GET", f"{path}/pdf")[0] == 303  # not signed in
    for other in ("secret", "../secret.txt", "musicxml", "%2e%2e/secret.txt"):
        assert call(server, "GET", f"{path}/{other}", cookie=cookie)[0] == 404


def test_a_real_quick_job_from_an_upload(server, tmp_path):
    recording = tmp_path / "twinkle.wav"
    synth.render(synth.twinkle(bpm=100), recording)
    cookie = sign_in(server)
    body, headers = multipart({"kind": "quick", "model": "general", "title": "Twinkle"},
                              ("twinkle.wav", recording.read_bytes()))
    status, response_headers, _ = call(server, "POST", "/jobs", body, headers, cookie)
    assert status == 303
    job = wait_for(server, response_headers["Location"], cookie)
    assert job.status == "done", job.error
    assert job.headline.startswith('"Twinkle"')
    status, headers, data = call(server, "GET", response_headers["Location"] + "/pdf", cookie=cookie)
    assert status == 200 and data.startswith(b"%PDF")
    status, headers, data = call(server, "GET", response_headers["Location"] + "/html", cookie=cookie)
    assert status == 200 and b"<svg" in data and "inline" in headers["Content-Disposition"]
