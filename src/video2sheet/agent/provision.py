"""Create the agent and its environment once, and keep them in step with this code.

Agents are stored objects on Anthropic's side. Their IDs are saved in a small
file so every run reuses them; the agent is updated in place when the prompt or
the tool list in this package changes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .prompt import AGENT_NAME, MODEL, SYSTEM_PROMPT
from .tools import TOOLS

ENVIRONMENT_NAME = "video2sheet"


def config_path() -> Path:
    home = os.environ.get("VIDEO2SHEET_HOME")
    return (Path(home) if home else Path.home() / ".video2sheet") / "agent.json"


def _fingerprint() -> str:
    spec = json.dumps({"model": MODEL, "system": SYSTEM_PROMPT, "tools": TOOLS}, sort_keys=True)
    return hashlib.sha256(spec.encode()).hexdigest()[:16]


def load() -> dict | None:
    path = config_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _save(config: dict) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def ensure(client, log=lambda message: None, fresh: bool = False) -> dict:
    """Return {agent_id, agent_version, environment_id}, creating or updating as needed.

    `fresh` ignores the saved IDs and creates new objects, for when the saved ones
    were deleted or belong to another account. Nothing is deleted on Anthropic's side.
    """
    config = {} if fresh else (load() or {})
    if not config.get("environment_id"):
        # The agent's own sandbox is never used (every tool runs on this computer), so it gets no network.
        environment = client.beta.environments.create(
            name=ENVIRONMENT_NAME, config={"type": "cloud", "networking": {"type": "limited"}}
        )
        config["environment_id"] = environment.id
        log(f"Created environment {environment.id}")
        _save(config)

    fingerprint = _fingerprint()
    if not config.get("agent_id"):
        agent = client.beta.agents.create(
            name=AGENT_NAME,
            description="Turns a music recording into sheet music with tools that run on the user's computer.",
            model=MODEL,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
        )
        config.update({"agent_id": agent.id, "agent_version": agent.version, "fingerprint": fingerprint})
        log(f"Created agent {agent.id}")
        _save(config)
    elif config.get("fingerprint") != fingerprint:
        agent = client.beta.agents.update(
            config["agent_id"], version=config["agent_version"], model=MODEL, system=SYSTEM_PROMPT, tools=TOOLS
        )
        config.update({"agent_version": agent.version, "fingerprint": fingerprint})
        log(f"Updated agent {agent.id} to version {agent.version}")
        _save(config)
    return config
