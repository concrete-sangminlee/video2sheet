import io
from types import SimpleNamespace

from video2sheet import check, cli
from video2sheet.agent.make import NotSignedIn


def test_check_reports_what_is_there_and_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path))
    monkeypatch.setenv("V2S_MONTHLY_LIMIT", "200")
    monkeypatch.delenv("V2S_WEB_PASSWORD", raising=False)
    monkeypatch.setattr(check.shutil, "which", lambda name: None)

    def signed_out():
        raise NotSignedIn

    out = io.StringIO()
    assert check.run(online=False, connect=signed_out, out=out) == 0  # nothing essential is missing
    text = out.getvalue()
    assert "NO  ffmpeg" in text and "https://ffmpeg.org" in text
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
