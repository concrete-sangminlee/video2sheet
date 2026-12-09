import json
from datetime import datetime, timezone

import pytest

from video2sheet import spending

DECEMBER = datetime(2026, 12, 9, tzinfo=timezone.utc).timestamp()
JANUARY = datetime(2027, 1, 2, tzinfo=timezone.utc).timestamp()


def test_runs_count_at_their_budget_until_their_cost_is_known(tmp_path):
    ledger = tmp_path / "spending.json"
    assert spending.month_summary(200, ledger, DECEMBER).spent == 0
    first = spending.reserve(3.0, "a.mp3", ledger, DECEMBER)
    second = spending.reserve(2.0, "b.mp3", ledger, DECEMBER)
    assert spending.month_summary(200, ledger, DECEMBER).spent == pytest.approx(5.0)
    spending.settle(first, 0.87, "sesn_1", ledger)
    spending.settle(second, None, "sesn_2", ledger)  # the cost never came: keep counting the budget
    month = spending.month_summary(200, ledger, DECEMBER)
    assert month.spent == pytest.approx(2.87) and month.runs == 2 and month.left == pytest.approx(197.13)
    runs = json.loads(ledger.read_text())["runs"]
    assert [r["session"] for r in runs] == ["sesn_1", "sesn_2"]
    assert spending.month_summary(200, ledger, JANUARY).spent == 0  # a new month starts from nothing


def test_the_limit_lowers_the_budget_then_stops_new_runs(tmp_path):
    ledger = tmp_path / "spending.json"
    assert spending.allowed_budget(3.0, None, ledger, DECEMBER) == 3.0
    spending.settle(spending.reserve(8.0, "x", ledger, DECEMBER), 8.0, path=ledger)
    assert spending.allowed_budget(3.0, 10.0, ledger, DECEMBER) == pytest.approx(2.0)
    spending.settle(spending.reserve(1.8, "y", ledger, DECEMBER), 1.8, path=ledger)
    with pytest.raises(spending.LimitReached, match="limit of \\$10.00 is used up"):
        spending.allowed_budget(3.0, 10.0, ledger, DECEMBER)
    assert spending.allowed_budget(3.0, 10.0, ledger, JANUARY) == 3.0


def test_the_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(spending.LIMIT_VARIABLE, raising=False)
    assert spending.limit_from_environment() is None
    monkeypatch.setenv(spending.LIMIT_VARIABLE, "200")
    assert spending.limit_from_environment() == 200.0
    for bad in ("two hundred", "0", "-5"):
        monkeypatch.setenv(spending.LIMIT_VARIABLE, bad)
        with pytest.raises(ValueError):
            spending.limit_from_environment()


def test_a_damaged_record_is_reported(tmp_path):
    ledger = tmp_path / "spending.json"
    ledger.write_text("{not json")
    with pytest.raises(RuntimeError, match="cannot be read"):
        spending.month_summary(None, ledger)
