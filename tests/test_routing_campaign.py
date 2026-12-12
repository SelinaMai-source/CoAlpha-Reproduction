from types import SimpleNamespace

import pytest

from coalpha.routing_campaign import Campaign, _definition
from coalpha.state import Blocked, read


def test_dependency_limit_counts_history_of_aggregated_input():
    spec = {"code": "def factor(df):\n    return df['g_flow'].rolling(61).mean()\n",
            "fields": ["g_flow"], "window": 61, "mechanism": "past relative opening gap"}
    assert _definition(spec, "flow_payoff", {"g_flow": {"history": 60}}).window == 61
    with pytest.raises(ValueError, match="exceed 120"):
        _definition(spec, "flow_payoff", {"g_flow": {"history": 61}})


def test_blocked_request_keeps_successful_sibling_and_resumes(tmp_path):
    hub = Campaign.__new__(Campaign)
    hub.out = tmp_path
    hub.fields = {name: {"history": 1} for name in (
        "g_flow", "p_flow", "g_seal", "p_seal", "outside_reference_fraction", "normalized_location_shift")}
    hub.reference_amount = 1000
    hub.client = SimpleNamespace(config=SimpleNamespace(concurrency=1))
    blocked = True

    def ask(key, _):
        if blocked and key == "b00001-g0-0-0-generate":
            raise Blocked("API_RATE_LIMITED", "test rejection")
        return {"request": key, "text": '{"proposals":[{"code":"retained"}]}'}

    hub.ask = ask
    hub.slot = lambda key, *args: {"id": key, "family": args[1], "status": "REJECTED"}
    hub._review = lambda *args: None
    with pytest.raises(Blocked, match="API_RATE_LIMITED"):
        hub.batch(1)
    assert read(tmp_path/"received/b00001-g0-1-0-0.json")["payload"]["code"] == "retained"
    assert not (tmp_path/"batches/00001.json").exists()
    blocked = False
    assert len(hub.batch(1)) == 50
    assert len(read(tmp_path/"batches/00001.json")["trials"]) == 50
