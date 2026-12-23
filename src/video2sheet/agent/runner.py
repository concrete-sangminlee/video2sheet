"""Run one transcription job as a Claude Managed Agents session.

Anthropic hosts the agent loop. This process creates the session, executes each
tool the agent asks for on this computer, and sends the result back.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field

from ..audio import Stopped
from .job import Job
from .tools import ToolResult, run_tool

CONSOLE_URL = "https://platform.claude.com/workspaces/default/sessions/{session_id}"
MAX_RECONNECTS = 5  # in a row, without any progress in between
RECONNECT_DELAY = 2.0  # seconds, multiplied by the number of failures so far


@dataclass
class Outcome:
    session_id: str
    stop_reason: str  # end_turn, budget_reached, retries_exhausted, refusal, terminated, interrupted, disconnected
    messages: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    tool_calls: int = 0
    cost: float | None = None  # dollars at list prices, when the API reports it

    @property
    def trace_url(self) -> str:
        return CONSOLE_URL.format(session_id=self.session_id)


def _result_event(tool_use_id: str, result: ToolResult) -> dict:
    content: list[dict] = [{"type": "text", "text": result.text}]
    for png in result.images:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(png).decode(),
                },
            }
        )
    return {
        "type": "user.custom_tool_result",
        "custom_tool_use_id": tool_use_id,
        "content": content,
        "is_error": result.is_error,
    }


def _dollars(amount) -> float | None:
    """A monetary amount from the API (minor units as a string) in dollars."""
    try:
        return int(amount.amount) / 100
    except (AttributeError, TypeError, ValueError):
        return None


def _dropped(error: BaseException) -> bool:
    """Whether an error means the connection was lost, as opposed to the request being refused."""
    import anthropic

    if isinstance(error, (ConnectionError, TimeoutError, anthropic.APIConnectionError)):
        return True
    # The HTTP library's own errors reach us unwrapped when a stream breaks while it is being read.
    return any(cls.__name__ == "TransportError" for cls in type(error).__mro__)


def _budget(dollars: float) -> dict:
    return {"type": "limit", "max_list_cost": {"amount": str(max(1, int(round(dollars * 100)))), "currency": "USD"}}


def run_session(
    client,
    job: Job,
    config: dict,
    first_message: str,
    budget_dollars: float,
    log=lambda message: None,
    started=lambda session_id: None,
    check=lambda: None,
) -> Outcome:
    """Drive a session to its end. Returns how it ended; the score itself is in `job`.
    `started` is told the session's id as soon as it exists; `check` is called before each
    event is handled and raises Stopped when the person wants no more of it."""
    session = client.beta.sessions.create(
        agent={"type": "agent", "id": config["agent_id"], "version": config["agent_version"]},
        environment_id=config["environment_id"],
        title=f"video2sheet: {job.label}"[:120],
        budget=_budget(budget_dollars),
    )
    started(session.id)
    outcome = Outcome(session_id=session.id, stop_reason="disconnected")
    log(f"Session {session.id} (watch it at {outcome.trace_url})")

    seen: set[str] = set()  # event ids already handled, so a reconnect never repeats work
    answered: set[str] = set()  # tool calls that already have a result
    events = client.beta.sessions.events

    def handle(event) -> bool:
        """Process one event. Returns True when the session has stopped for good."""
        event_id = getattr(event, "id", None)
        if event_id in seen:
            return False
        check()
        seen.add(event_id)
        if event.type == "agent.message":
            text = "".join(block.text for block in event.content if block.type == "text").strip()
            if text:
                outcome.messages.append(text)
                log(text)
        elif event.type == "user.custom_tool_result":
            answered.add(event.custom_tool_use_id)
        elif event.type == "agent.custom_tool_use":
            if event.id not in answered:
                log(f"  -> {event.name} {event.input or ''}".rstrip())
                result = run_tool(job, event.name, dict(event.input or {}))
                events.send(session_id=session.id, events=[_result_event(event.id, result)])
                answered.add(event.id)
                outcome.tool_calls += 1
                if result.is_error:
                    log(f"     {result.text}")
        elif event.type == "session.usage":
            outcome.cost = _dollars(getattr(event.usage, "list_cost", None)) or outcome.cost
        elif event.type == "session.error":
            message = getattr(event.error, "message", None) or getattr(event.error, "type", "unknown error")
            outcome.errors.append(str(message))
            log(f"Session error: {message}")
        elif event.type == "session.status_idle":
            if event.stop_reason.type != "requires_action":
                outcome.stop_reason = event.stop_reason.type
                return True
        elif event.type == "session.status_terminated":
            outcome.stop_reason = "terminated"
            return True
        return False

    def drive() -> None:
        sent = False
        failures = 0
        attempt = 0
        while failures <= MAX_RECONNECTS:
            if failures:
                time.sleep(RECONNECT_DELAY * failures)
            attempt += 1
            try:
                # Open the stream before sending, so nothing the agent does is missed.
                with events.stream(session_id=session.id) as stream:
                    if attempt > 1:
                        # After a dropped connection: note what already reached the session,
                        # then catch up on anything that happened in the meantime.
                        history = list(events.list(session.id))
                        for event in history:
                            if event.type == "user.custom_tool_result":
                                answered.add(event.custom_tool_use_id)
                            elif event.type == "user.message":
                                sent = True
                        if any(handle(event) for event in history):
                            return
                    if not sent:
                        events.send(
                            session_id=session.id,
                            events=[{"type": "user.message", "content": [{"type": "text", "text": first_message}]}],
                        )
                        sent = True
                    for event in stream:
                        known = len(seen)
                        if handle(event):
                            return
                        if len(seen) > known:
                            failures = 0
            except Exception as error:
                if not _dropped(error):
                    raise
                log(f"Connection lost ({type(error).__name__}); reconnecting...")
            else:
                log("The event stream ended early; reconnecting...")
            failures += 1

    try:
        drive()
    except (KeyboardInterrupt, Stopped):
        # The session lives on Anthropic's side; stop it there too rather than leave it waiting.
        outcome.stop_reason = "interrupted"
        try:
            events.send(session_id=session.id, events=[{"type": "user.interrupt"}])
        except Exception:
            log(f"Could not stop the session; stop it at {outcome.trace_url}")

    try:
        usage = client.beta.sessions.retrieve(session.id).usage
        outcome.cost = _dollars(getattr(usage, "list_cost", None)) or outcome.cost
    except Exception:
        pass  # the cost is a courtesy; the result does not depend on it
    return outcome
