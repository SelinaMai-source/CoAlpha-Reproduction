import numpy as np
import pandas as pd
import pytest

from coalpha.panel_mining import event_fitness
from coalpha.fitness import EVENT_METRICS


def test_frozen_direction_top_five_and_years():
    x = pd.DataFrame(
        dict(
            date=np.repeat(pd.to_datetime(["2021-01-07", "2022-01-07"]), 6),
            instrument_id=list("abcdef") * 2,
            value=[6, 5, 4, 3, 2, 1] * 2,
        )
    )
    y = x.drop(columns="value").assign(target=[6, 5, 4, 3, 2, 100, 1, 2, 3, 4, 5, 6])
    result = event_fitness(x, y, 2, direction=1)
    assert result["direction"] == 1 and result["score"]["rank_ic"] < 0
    assert result["score"]["annual_rank_sign_rate"] == 0.5
    assert result["head_pairs"] == 20 and result["score"]["head_pair_accuracy"] == 0.5
    assert set(result["score"]) == set(EVENT_METRICS)
    assert result == event_fitness(x.iloc[::-1], y, 2, direction=1)
    with pytest.raises(ValueError):
        event_fitness(x, y, 2, direction=0)


def test_ties_and_short_lists():
    x = pd.DataFrame(
        dict(date=pd.Timestamp("2021-02-01"), instrument_id=list("abcd"), value=[3, 3, 2, 1])
    )
    y = x.drop(columns="value").assign(target=[4, 3, 2, 2])
    result = event_fitness(x, y, 2)
    assert result["head_pairs"] == 5
    assert result["score"]["head_pair_accuracy"] == pytest.approx(0.9)


def test_scoped_transport_budget(monkeypatch):
    from types import SimpleNamespace
    from coalpha.llm import receipt_policy
    from studies.intraday.mine import SCOPE, PLAN

    monkeypatch.setenv("COALPHA_DEFER_RECEIPTS", "1")
    client = SimpleNamespace(
        require_reconciled=True,
        validation_scope=SCOPE,
        attempt_limit=PLAN["max_transport_attempts"],
        ledger=SimpleNamespace(unlimited=True, uncertainty=lambda: False),
    )
    assert receipt_policy(client) == "retain_unknown_skip_slot"
    client.attempt_limit = 401
    with pytest.raises(ValueError):
        receipt_policy(client)
    client.attempt_limit = 400
    client.validation_scope = "formal:panel:elsewhere"
    with pytest.raises(ValueError):
        receipt_policy(client)
