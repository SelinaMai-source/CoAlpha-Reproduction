"""No remote calls. Exercise the meter before the client reserves a request."""

from types import SimpleNamespace
import pytest
from coalpha.state import Blocked
from studies.intraday_pro.pace import Admission, capacity
from studies.intraday_pro.__main__ import MODEL, WORK, SCOPE
from studies.intraday_v2 import mine


def usage():
    return {
        "unit": "USD",
        "isValid": True,
        "subscription": {"daily_limit_usd": 100, "daily_usage_usd": 68},
        "model_stats": [{"model": MODEL, "actual_cost": 30, "requests": 2}],
    }


def test_independent_pro():
    assert MODEL == "deepseek-v4-pro"
    assert WORK != mine.WORK and SCOPE != mine.SCOPE
    assert capacity(usage(), MODEL) == 2


@pytest.mark.parametrize("window", ["daily", "weekly", "monthly"])
def test_closed_windows(window):
    response = usage()
    response["subscription"].update({window + "_limit_usd": 50, window + "_usage_usd": 51})
    with pytest.raises(Blocked, match="limit reached"):
        capacity(response, MODEL)


def test_no_remaining_or_unverified():
    for row in ({}, {"unit": "USD", "isValid": True}, usage() | {"isValid": False}):
        with pytest.raises(Blocked):
            capacity(row, MODEL)


def test_queue_stops_before_reservation(monkeypatch):
    monkeypatch.setattr("studies.intraday_pro.pace.time.sleep", lambda s: None)
    calls = []

    def chat():
        calls.append(1)
        raise Blocked("API_RATE_LIMITED", "429")

    config = SimpleNamespace(endpoint="https://example.invalid", model=MODEL, key=None)
    gate = Admission(SimpleNamespace(config=config, chat=chat), lambda *a: usage())
    for _ in range(3):
        with pytest.raises(Blocked, match="API_RATE_LIMITED"):
            gate()
    assert len(calls) == 1


def test_wrong_model_and_endpoint():
    config = SimpleNamespace(endpoint="http://example.invalid", model=MODEL, key=None)
    gate = Admission(SimpleNamespace(config=config, chat=None), lambda *a: usage())
    with pytest.raises(Blocked, match="BLOCKED_MODEL"):
        gate.check()
    config.endpoint = "https://example.invalid"
    config.model = "unexpected"
    with pytest.raises(Blocked, match="BLOCKED_MODEL"):
        gate.check()
