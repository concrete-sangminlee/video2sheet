"""What `make` has spent this month on this computer, and a monthly limit.

Each agent session is written down before it starts, at its budget (the most it can
cost), and corrected to what it really cost when it ends. A session whose cost never
arrived (the computer was switched off, the API did not report it) keeps counting at
its budget, so the total errs on the high side.

This only counts runs from this computer. The Claude Console's own spend limit covers
the whole account and is the one to rely on; this one stops a run before it starts.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .home import state_home

LIMIT_VARIABLE = "V2S_MONTHLY_LIMIT"
SMALLEST_BUDGET = 0.5  # dollars: less than this is not enough for a useful session


class LimitReached(Exception):
    """This month's limit leaves too little for another session."""


def ledger_path() -> Path:
    return state_home() / "spending.json"


def this_month(now: float | None = None) -> str:
    return datetime.fromtimestamp(now if now is not None else time.time(), UTC).strftime("%Y-%m")


def limit_from_environment() -> float | None:
    value = os.environ.get(LIMIT_VARIABLE, "").strip()
    if not value:
        return None
    try:
        limit = float(value)
    except ValueError as error:
        raise ValueError(f"{LIMIT_VARIABLE} must be a number of dollars, not {value!r}.") from error
    if limit <= 0:
        raise ValueError(f"{LIMIT_VARIABLE} must be more than 0.")
    return limit


def _load(path: Path) -> list[dict]:
    try:
        runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
        for run in runs:
            _counted(run)
        return list(runs)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as error:
        raise RuntimeError(f"The spending record {path} cannot be read ({error}). Fix or delete it.") from error


def _save(path: Path, runs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}-{secrets.token_hex(4)}.tmp")
    temporary.write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def _alone(path: Path):
    """Keep other processes from changing the record while this one does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    for _ in range(500):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 5:  # left behind by a process that was stopped
                    lock.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            time.sleep(0.02)
    else:
        raise RuntimeError(f"The spending record is in use. If nothing else is running, delete {lock}.")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _counted(run: dict) -> float:
    return float(run["cost"] if run.get("cost") is not None else run["budget"])


@dataclass
class Month:
    month: str
    spent: float  # dollars, counting unfinished runs at their budget
    runs: int
    limit: float | None

    @property
    def left(self) -> float | None:
        return None if self.limit is None else max(0.0, self.limit - self.spent)


def month_summary(limit: float | None = None, path: Path | None = None, now: float | None = None) -> Month:
    month = this_month(now)
    runs = [r for r in _load(path or ledger_path()) if r.get("month") == month]
    return Month(month, sum(_counted(r) for r in runs), len(runs), limit)


def allowed_budget(budget: float, limit: float | None, path: Path | None = None, now: float | None = None) -> float:
    """The budget a new session may have: as asked, or less to stay within the limit."""
    if limit is None:
        return budget
    left = month_summary(limit, path, now).left or 0.0
    if left < SMALLEST_BUDGET:
        raise LimitReached(
            f"This month's limit of ${limit:.2f} is used up (${limit - left:.2f} spent from this computer). "
            f"Raise it with --monthly-limit or {LIMIT_VARIABLE}, or wait for next month."
        )
    return min(budget, left)


def reserve(budget: float, label: str, path: Path | None = None, now: float | None = None) -> str:
    """Write a session down at its budget before it starts. Returns its entry id."""
    path = path or ledger_path()
    entry = secrets.token_hex(6)
    stamp = now if now is not None else time.time()
    run = {
        "id": entry,
        "month": this_month(stamp),
        "started": datetime.fromtimestamp(stamp, UTC).isoformat(timespec="seconds"),
        "label": label[:120],
        "budget": round(budget, 2),
        "cost": None,
    }
    with _alone(path):
        _save(path, [*_load(path), run])
    return entry


def settle(entry: str, cost: float | None, session_id: str | None = None, path: Path | None = None) -> None:
    """Record what a session really cost (None: unknown, so it keeps counting at its budget)."""
    path = path or ledger_path()
    with _alone(path):
        runs = _load(path)
        for run in runs:
            if run.get("id") == entry:
                if cost is not None:
                    run["cost"] = round(cost, 2)
                if session_id:
                    run["session"] = session_id
        _save(path, runs)
