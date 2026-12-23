"""The agent's tools and session loop, driven by a scripted stand-in for the Claude API."""

import base64
import json
from types import SimpleNamespace

import pytest

import synth
from video2sheet import cli, pipeline
from video2sheet.agent import provision
from video2sheet.agent.job import Job
from video2sheet.agent.prompt import kickoff
from video2sheet.agent.runner import run_session
from video2sheet.agent.tools import TOOLS, run_tool
from video2sheet.audio import Stopped


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "twinkle_twinkle.wav"
    synth.render(synth.twinkle(bpm=100), path)
    return path


def tool_use(event_id, name, arguments=None):
    return SimpleNamespace(id=event_id, type="agent.custom_tool_use", name=name, input=arguments or {})


def message(event_id, text):
    return SimpleNamespace(id=event_id, type="agent.message", content=[SimpleNamespace(type="text", text=text)])


def idle(event_id, reason):
    return SimpleNamespace(id=event_id, type="session.status_idle", stop_reason=SimpleNamespace(type=reason))


class FakeStream:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for event in self.events:
            if isinstance(event, BaseException):
                raise event
            yield event


class FakeClient:
    """Plays back scripted streams and records everything sent to it."""

    def __init__(self, *streams):
        self.streams = list(streams)
        self.sent = []
        self.delivered = []
        self.cost_cents = None
        self.created = {"sessions": [], "agents": [], "agent_updates": [], "environments": []}
        client = self

        class Events:
            def stream(self, session_id):
                events = client.streams.pop(0)
                client.delivered.extend(e for e in events if not isinstance(e, BaseException))
                return FakeStream(events)

            def send(self, session_id, events):
                client.sent.extend(events)

            def list(self, session_id):
                echoed = [
                    SimpleNamespace(id=f"sent_{i}", type=e["type"], custom_tool_use_id=e.get("custom_tool_use_id"))
                    for i, e in enumerate(client.sent)
                ]
                return client.delivered + echoed

        class Sessions:
            events = Events()

            def create(self, **kwargs):
                client.created["sessions"].append(kwargs)
                return SimpleNamespace(id="sesn_test")

            def retrieve(self, session_id):
                cost = SimpleNamespace(amount=client.cost_cents, currency="USD") if client.cost_cents else None
                return SimpleNamespace(usage=SimpleNamespace(list_cost=cost))

        class Agents:
            def create(self, **kwargs):
                client.created["agents"].append(kwargs)
                return SimpleNamespace(id="agent_test", version=1)

            def update(self, agent_id, **kwargs):
                client.created["agent_updates"].append((agent_id, kwargs))
                return SimpleNamespace(id=agent_id, version=kwargs["version"] + 1)

        class Environments:
            def create(self, **kwargs):
                client.created["environments"].append(kwargs)
                return SimpleNamespace(id="env_test")

        self.beta = SimpleNamespace(sessions=Sessions(), agents=Agents(), environments=Environments())

    def results(self):
        return [e for e in self.sent if e["type"] == "user.custom_tool_result"]


CONFIG = {"agent_id": "agent_test", "agent_version": 3, "environment_id": "env_test"}
FULL_RUN = [
    tool_use("e1", "get_source_info"),
    idle("i1", "requires_action"),
    tool_use("e2", "transcribe", {"model": "general"}),
    idle("i2", "requires_action"),
    tool_use("e3", "build_score", {"key": "C major"}),
    tool_use("e4", "view_pages", {"pages": [1], "bars": [1, 4]}),
    tool_use("e5", "finish",
             {"summary": "A nursery tune in C.", "confidence": "medium", "caveats": ["Bar 7 looks thin."]}),
    message("m1", "Done."),
    idle("i3", "end_turn"),
]


def test_tool_definitions_are_well_formed():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names)) == 6
    for tool in TOOLS:
        assert tool["type"] == "custom"
        assert tool["input_schema"]["type"] == "object"
        assert len(tool["description"]) > 200  # says what it does, when to use it and what comes back
        assert not tool["name"].startswith(("mcp__", "ant__"))
    json.dumps(TOOLS)  # must be plain data


def test_session_runs_tools_here_and_saves_the_score(recording, tmp_path):
    client = FakeClient(FULL_RUN)
    job = Job(source=str(recording), directory=tmp_path)
    outcome = run_session(client, job, CONFIG, kickoff(["The key is C major."]), 3.0)

    assert outcome.stop_reason == "end_turn"
    assert outcome.messages == ["Done."]
    assert outcome.tool_calls == 5
    session = client.created["sessions"][0]
    assert session["agent"] == {"type": "agent", "id": "agent_test", "version": 3}
    assert session["environment_id"] == "env_test"
    assert session["budget"] == {"type": "limit", "max_list_cost": {"amount": "300", "currency": "USD"}}

    assert client.sent[0]["type"] == "user.message"
    assert "The key is C major." in client.sent[0]["content"][0]["text"]
    results = client.results()
    assert [r["custom_tool_use_id"] for r in results] == ["e1", "e2", "e3", "e4", "e5"]
    assert not any(r["is_error"] for r in results)
    assert "Twinkle Twinkle" in results[0]["content"][0]["text"]
    assert str(recording.parent) not in json.dumps(client.sent)  # local folders are not passed on
    assert client.created["sessions"][0]["title"] == "video2sheet: twinkle_twinkle.wav"
    assert "Rhythm readings" in results[1]["content"][0]["text"]
    page = results[2]["content"][1]
    assert page["type"] == "image" and page["source"]["media_type"] == "image/png"
    assert base64.standard_b64decode(page["source"]["data"])[:4] == b"\x89PNG"
    assert "bar 1 | RH:" in results[3]["content"][0]["text"]

    assert job.finished["confidence"] == "medium"
    for name in ("pdf", "html", "musicxml", "midi", "audio"):
        assert job.finished["files"][name].stat().st_size > 0
    assert not (tmp_path / "draft.musicxml").exists()


def test_a_dropped_connection_does_not_repeat_work(recording, tmp_path, monkeypatch):
    calls = []
    real = pipeline.transcribe
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: calls.append(1) or real(*a, **k))
    from video2sheet.agent import runner

    monkeypatch.setattr(runner, "RECONNECT_DELAY", 0)
    client = FakeClient([*FULL_RUN[:4], ConnectionError("reset")], FULL_RUN[4:])
    job = Job(source=str(recording), directory=tmp_path)
    outcome = run_session(client, job, CONFIG, kickoff([]), 1.0)
    assert outcome.stop_reason == "end_turn"
    assert len(calls) == 1
    assert [r["custom_tool_use_id"] for r in client.results()] == ["e1", "e2", "e3", "e4", "e5"]
    assert sum(1 for e in client.sent if e["type"] == "user.message") == 1


def test_stopping_early_is_reported(recording, tmp_path):
    client = FakeClient([*FULL_RUN[:5], idle("i9", "budget_reached")])
    job = Job(source=str(recording), directory=tmp_path)
    outcome = run_session(client, job, CONFIG, kickoff([]), 0.5)
    assert outcome.stop_reason == "budget_reached"
    assert job.finished is None and job.score is not None


def test_the_page_can_stop_the_agent_and_keep_its_draft(recording, tmp_path):
    client = FakeClient(FULL_RUN)
    client.cost_cents = "17"
    job = Job(source=str(recording), directory=tmp_path)

    def check():
        if job.score is not None:
            raise Stopped("You stopped this one.")

    outcome = run_session(client, job, CONFIG, kickoff([]), 0.5, check=check)
    assert client.sent[-1] == {"type": "user.interrupt"}  # or it would go on costing money
    assert outcome.stop_reason == "interrupted" and outcome.cost == 0.17
    assert job.score is not None and job.finished is None


def test_the_agent_keeps_to_the_length_limit(recording, tmp_path):
    job = Job(source=str(recording), directory=tmp_path, max_minutes=0.1)
    run_tool(job, "get_source_info", {})
    refused = run_tool(job, "transcribe", {"model": "general"})
    assert refused.is_error and "limit" in refused.text


def test_tool_mistakes_come_back_as_errors(recording, tmp_path):
    job = Job(source=str(recording), directory=tmp_path, max_builds=1)
    assert run_tool(job, "build_score", {}).is_error  # nothing transcribed yet
    assert run_tool(job, "view_pages", {"pages": [1]}).is_error
    assert run_tool(job, "finish", {"summary": "x", "confidence": "low"}).is_error
    assert run_tool(job, "play_it_again", {}).is_error
    assert not run_tool(job, "transcribe", {"model": "general"}).is_error
    assert run_tool(job, "transcribe", {"start": 9, "end": 3}).is_error
    assert run_tool(job, "find_rhythm", {"bpm": 900}).is_error
    assert run_tool(job, "build_score", {"meter": 42}).is_error
    assert run_tool(job, "build_score", {"key": "H major"}).is_error
    assert not run_tool(job, "find_rhythm", {"time_signature": "4/4", "bpm": 100}).is_error
    assert run_tool(job, "build_score", {"write_as": "3/8"}).is_error  # four beats cannot become three
    assert not run_tool(job, "find_rhythm", {"time_signature": "2/4", "bpm": 100}).is_error
    built = run_tool(job, "build_score", {"write_as": "2/2", "arrangement": "melody"})
    assert not built.is_error and len(built.images) == 1 and "2/2" in built.text
    assert run_tool(job, "build_score", {}).is_error  # over the build limit
    assert run_tool(job, "view_pages", {"pages": [7]}).is_error
    assert run_tool(job, "view_pages", {}).is_error
    missing = Job(source=str(tmp_path / "nothing.wav"), directory=tmp_path)
    assert "no file" in run_tool(missing, "get_source_info", {}).text


def test_agent_is_created_once_then_updated_in_place(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path))
    client = FakeClient()
    first = provision.ensure(client)
    again = provision.ensure(client)
    assert first == again == provision.load()
    assert len(client.created["agents"]) == len(client.created["environments"]) == 1
    agent = client.created["agents"][0]
    assert agent["model"] == {"id": "claude-opus-5-5", "effort": "high"}
    assert agent["tools"] == TOOLS
    assert client.created["environments"][0]["config"] == {"type": "cloud", "networking": {"type": "limited"}}

    monkeypatch.setattr(provision, "SYSTEM_PROMPT", "A new prompt.")
    updated = provision.ensure(client)
    assert len(client.created["agents"]) == 1
    agent_id, sent = client.created["agent_updates"][0]
    assert agent_id == "agent_test" and sent["version"] == 1 and sent["system"] == "A new prompt."
    assert updated["agent_version"] == 2


def test_make_command(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    client = FakeClient(FULL_RUN)
    monkeypatch.setattr(cli, "_client", lambda: client)
    out = tmp_path / "out"
    code = cli.main(["make", str(recording), "-o", str(out), "--bpm", "100", "--hint", "It is a nursery rhyme."])
    printed = capsys.readouterr()
    assert code == 0
    assert "Confidence: medium" in printed.out and "Bar 7 looks thin." in printed.out
    assert "sesn_test" in printed.out
    first = client.sent[0]["content"][0]["text"]
    assert "about 100 beats per minute" in first and "It is a nursery rhyme." in first
    report = (out / "report.md").read_text()
    assert "A nursery tune in C." in report and "Bar 7 looks thin." in report
    assert (out / "score.pdf").exists()


def test_make_saves_the_draft_when_the_budget_runs_out(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    client = FakeClient([*FULL_RUN[:5], idle("i9", "budget_reached")])
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out"), "--budget", "0.5"]) == 2
    assert "budget" in capsys.readouterr().out
    assert (tmp_path / "out" / "score.pdf").exists()

    client = FakeClient([tool_use("e1", "get_source_info"), idle("i9", "retries_exhausted")])
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out2")]) == 1
    assert "before writing a score" in capsys.readouterr().err


def test_a_missing_file_never_starts_a_session(tmp_path, monkeypatch, capsys):
    client = FakeClient()
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(tmp_path / "nothing.wav")]) == 1
    assert "no file" in capsys.readouterr().err
    assert client.created["sessions"] == []


def test_missing_sign_in_is_explained(recording, tmp_path, monkeypatch, capsys):
    import os

    for name in [n for n in os.environ if n.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))  # no saved sign-in either
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 1
    assert "ant auth login" in capsys.readouterr().err
    assert cli.main(["setup"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "home" / "agent.json").exists()


def test_api_refusals_say_what_to_do(recording, tmp_path, monkeypatch, capsys):
    import anthropic
    import httpx2

    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/sessions")

    def refusing(error_class, status):
        client = FakeClient()
        error = error_class("no", response=httpx2.Response(status, request=request), body=None)

        def refuse(**kwargs):
            raise error

        client.beta.sessions.create = refuse
        return client

    monkeypatch.setattr(cli, "_client", lambda: refusing(anthropic.NotFoundError, 404))
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 1
    assert "setup --new" in capsys.readouterr().err
    monkeypatch.setattr(cli, "_client", lambda: refusing(anthropic.PermissionDeniedError, 403))
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 1
    assert "video2sheet quick" in capsys.readouterr().err
    monkeypatch.setattr(cli, "_client", lambda: refusing(anthropic.AuthenticationError, 401))
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 1
    assert "ant auth login" in capsys.readouterr().err

    # `setup --new` leaves the old agent alone and stores a fresh one.
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "elsewhere"))
    client = FakeClient()
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["setup"]) == 0 and cli.main(["setup"]) == 0
    assert len(client.created["agents"]) == 1
    assert cli.main(["setup", "--new"]) == 0
    assert len(client.created["agents"]) == len(client.created["environments"]) == 2


def test_stopping_with_ctrl_c_stops_the_session_too(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    client = FakeClient([*FULL_RUN[:5], KeyboardInterrupt()])
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 130
    assert client.sent[-1] == {"type": "user.interrupt"}
    assert "you stopped it" in capsys.readouterr().out
    assert (tmp_path / "out" / "score.pdf").exists()


def test_the_cost_is_reported(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    client = FakeClient(FULL_RUN)
    client.cost_cents = "87"
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 0
    assert "$0.87 at list prices" in capsys.readouterr().out
    assert "$0.87" in (tmp_path / "out" / "report.md").read_text()


def test_giving_up_after_repeated_disconnects(recording, tmp_path, monkeypatch):
    from video2sheet.agent import runner

    monkeypatch.setattr(runner, "RECONNECT_DELAY", 0)
    drops = [[ConnectionError("reset")] for _ in range(runner.MAX_RECONNECTS + 1)]
    client = FakeClient(*drops)
    outcome = run_session(client, Job(source=str(recording), directory=tmp_path), CONFIG, kickoff([]), 1.0)
    assert outcome.stop_reason == "disconnected" and not client.streams
    assert sum(1 for e in client.sent if e["type"] == "user.message") == 1


def test_requests_through_the_real_sdk(recording, tmp_path, monkeypatch):
    """The same flow through the Anthropic SDK itself, with the network replaced by a script."""
    import anthropic
    import httpx2

    from video2sheet.agent import runner

    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(runner, "RECONNECT_DELAY", 0)
    use = {"id": "evt_1", "type": "agent.custom_tool_use", "name": "get_source_info", "input": {}}
    streams = [
        [use],  # the connection closes before the session has finished
        [
            {"id": "evt_3", "type": "agent.message", "content": [{"type": "text", "text": "Nothing more to do."}]},
            {"id": "evt_4", "type": "session.status_idle", "stop_reason": {"type": "end_turn"}},
        ],
    ]
    requests = []

    def respond(request):
        body = json.loads(request.content) if request.content else None
        requests.append((request.method, request.url.path, body, request.headers.get("anthropic-beta")))
        path = request.url.path
        if path.endswith("/events/stream"):
            lines = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in streams.pop(0))
            return httpx2.Response(200, content=lines.encode(), headers={"content-type": "text/event-stream"})
        if path.endswith("/events") and request.method == "GET":
            sent = [b["events"][0] for m, p, b, _ in requests if m == "POST" and p.endswith("/events")]
            echoed = [dict(e, id=f"evt_sent_{i}") for i, e in enumerate(sent)]
            return httpx2.Response(200, json={"data": [use, *echoed], "next_page": None})
        if path.endswith("/events"):
            return httpx2.Response(200, json={"data": body["events"]})
        if path == "/v1/environments":
            return httpx2.Response(200, json={"id": "env_1", "type": "environment", "name": body["name"]})
        if path == "/v1/agents":
            return httpx2.Response(200, json={"id": "agent_1", "type": "agent", "version": 1, "name": body["name"]})
        if path == "/v1/sessions":
            return httpx2.Response(200, json={"id": "sesn_1", "type": "session", "status": "idle"})
        if path == "/v1/sessions/sesn_1":
            usage = {"list_cost": {"amount": "12", "currency": "USD"}, "input_tokens": 1000}
            return httpx2.Response(200, json={"id": "sesn_1", "type": "session", "status": "idle", "usage": usage})
        return httpx2.Response(404, json={"type": "error", "error": {"type": "not_found_error", "message": path}})

    client = anthropic.Anthropic(
        api_key="test-key", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(respond))
    )
    config = provision.ensure(client)
    assert config["agent_id"] == "agent_1" and config["environment_id"] == "env_1"
    job = Job(source=str(recording), directory=tmp_path)
    outcome = run_session(client, job, config, kickoff([]), 2.5)

    assert outcome.stop_reason == "end_turn" and outcome.messages == ["Nothing more to do."]
    assert outcome.tool_calls == 1 and outcome.cost == 0.12
    assert all(beta and "managed-agents" in beta for _, _, _, beta in requests)
    posted = {path: body for method, path, body, _ in requests if method == "POST" and not path.endswith("/events")}
    assert posted["/v1/agents"]["model"] == {"id": "claude-opus-5-5", "effort": "high"}
    assert [t["name"] for t in posted["/v1/agents"]["tools"]] == [t["name"] for t in TOOLS]
    assert posted["/v1/environments"]["config"]["networking"] == {"type": "limited"}
    assert posted["/v1/sessions"]["agent"] == {"type": "agent", "id": "agent_1", "version": 1}
    assert posted["/v1/sessions"]["budget"]["max_list_cost"] == {"amount": "250", "currency": "USD"}
    sent = [body["events"][0] for method, path, body, _ in requests if method == "POST" and path.endswith("/events")]
    assert [e["type"] for e in sent] == ["user.message", "user.custom_tool_result"]  # each exactly once
    assert sent[1]["custom_tool_use_id"] == "evt_1" and sent[1]["is_error"] is False


def test_make_keeps_to_the_monthly_limit(recording, tmp_path, monkeypatch, capsys):
    from video2sheet import spending

    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    spending.settle(spending.reserve(9.6, "earlier.mp3"), 9.6)
    client = FakeClient(FULL_RUN)
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out"), "--monthly-limit", "10"]) == 1
    assert "used up" in capsys.readouterr().err
    assert client.created["sessions"] == []

    client.cost_cents = "55"
    monkeypatch.setenv(spending.LIMIT_VARIABLE, "12")
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 0
    assert "lowered to $2.40" in capsys.readouterr().err
    assert client.created["sessions"][0]["budget"]["max_list_cost"]["amount"] == "240"
    month = spending.month_summary(12)
    assert month.runs == 2 and month.spent == pytest.approx(10.15)  # the run is counted at what it cost


def test_a_refused_session_costs_nothing_in_the_record(recording, tmp_path, monkeypatch, capsys):
    import anthropic
    import httpx2

    from video2sheet import spending

    monkeypatch.setenv("VIDEO2SHEET_HOME", str(tmp_path / "home"))
    client = FakeClient()
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/sessions")
    error = anthropic.PermissionDeniedError("no", response=httpx2.Response(403, request=request), body=None)

    def refuse(**kwargs):
        raise error

    client.beta.sessions.create = refuse
    monkeypatch.setattr(cli, "_client", lambda: client)
    assert cli.main(["make", str(recording), "-o", str(tmp_path / "out")]) == 1
    month = spending.month_summary(None)
    assert month.runs == 1 and month.spent == 0


def test_the_agent_can_listen_for_a_violin_part(recording, tmp_path, monkeypatch):
    from video2sheet.transcribe import options_for

    seen = []
    real = pipeline.transcribe
    monkeypatch.setattr(pipeline, "transcribe", lambda path, model, options, **k: seen.append(options) or real(
        path, model, options, **k))
    job = Job(source=str(recording), directory=tmp_path)
    assert not run_tool(job, "transcribe", {"model": "general", "violin": True}).is_error
    assert not run_tool(job, "transcribe", {"model": "general"}).is_error
    assert seen == [options_for("violin"), options_for("piano")]


def test_the_agent_can_move_the_bar_lines(recording, tmp_path):
    job = Job(source=str(recording), directory=tmp_path)
    assert not run_tool(job, "transcribe", {"model": "general"}).is_error
    assert not run_tool(job, "find_rhythm", {"time_signature": "4/4", "bpm": 100}).is_error
    assert not run_tool(job, "build_score", {}).is_error
    first = job.score.meter.first_bar_line(job.notes[0].start)
    assert not run_tool(job, "build_score", {"move_bar_lines": 1}).is_error
    moved = job.score.meter
    assert moved.beats is job.meters[0].beats and moved.downbeat == (job.meters[0].downbeat + 1) % 4
    assert moved.first_bar_line(job.notes[0].start) != first
    assert job.settings["move_bar_lines"] == 1
