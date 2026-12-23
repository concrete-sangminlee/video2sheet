import io
from types import SimpleNamespace

from video2sheet import audio, check, cli
from video2sheet.agent.make import NotSignedIn


def test_check_reports_what_is_there_and_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path))
    monkeypatch.setenv("V2S_MONTHLY_LIMIT", "200")
    monkeypatch.delenv("V2S_WEB_PASSWORD", raising=False)
    monkeypatch.setattr(check.shutil, "which", lambda name: None)
    monkeypatch.setattr(audio, "_bundled_deno", lambda: None)

    def signed_out():
        raise NotSignedIn

    out = io.StringIO()
    assert check.run(online=False, connect=signed_out, out=out) == 0  # nothing essential is missing
    text = out.getvalue()
    assert "NO  ffmpeg" in text and "https://ffmpeg.org" in text
    assert "NO  violin sound" in text and "video2sheet get-violin" in text
    assert "NO  JavaScript runtime" in text and "deno.com" in text
    assert "NO  Claude API sign-in" in text and "ant auth login" in text
    assert "$0.00 spent" in text and "of $200.00" in text
    assert "Not ready for:" in text and "video links" in text and "make" in text

    accepted = SimpleNamespace(api_key="sk-test", models=SimpleNamespace(list=lambda limit: []))
    out = io.StringIO()
    check.run(online=True, connect=lambda: accepted, out=out)
    assert "ok  Claude API sign-in" in out.getvalue() and "accepted by the API" in out.getvalue()


def test_check_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_client", lambda: SimpleNamespace(api_key="sk-test"))
    assert cli.main(["check", "--offline"]) == 0
    printed = capsys.readouterr().out
    assert "general note model" in printed and "not tried, --offline" in printed


def test_any_javascript_runtime_will_do(monkeypatch):
    monkeypatch.setattr(check.shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)
    monkeypatch.setattr(audio, "_bundled_deno", lambda: None)
    found = check._javascript()
    assert found.ok and found.detail.startswith("node:")


def test_the_deno_that_comes_with_video2sheet_is_found_off_the_path(monkeypatch):
    monkeypatch.setattr(check.shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)
    monkeypatch.setattr(audio, "_bundled_deno", lambda: "/venv/bin/deno")
    assert audio.javascript_runtimes() == {"deno": "/venv/bin/deno", "node": "/usr/bin/node"}
    assert audio._options(None, None)["js_runtimes"] == {"deno": {"path": "/venv/bin/deno"},
                                                         "node": {"path": "/usr/bin/node"}}
    assert check._javascript().detail.startswith("deno: /venv/bin/deno")


def test_missing_fonts_are_reported(monkeypatch):
    """Without a font the PDF has no title, silently; without a Korean one, empty boxes or nothing."""
    def draws(known):
        def svg_to_png(svg, width):
            text = svg.split('70px">')[1].split("<")[0]
            return (text if text in known else "").encode()
        monkeypatch.setattr("video2sheet.render.svg_to_png", svg_to_png)
        return check._fonts()

    assert "fonts-liberation" in draws("").detail
    assert "fonts-noto-cjk" in draws("A").detail
    assert draws("A가힣").ok
