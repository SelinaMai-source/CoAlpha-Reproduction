from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from coalpha.factor import Factor
from coalpha.prompts import AGENTS
from studies.full_market.freeze import choose, screen
from studies.full_market.mine import PLAN, MarketPrompts, Preflight
from studies.full_market.replay import identical


def example():
    return {
        period: {
            "target_5": {
                "valid_dates": days,
                "ic": -0.01,
                "rank_ic": -0.01,
                "rank_icir": -0.1,
                "coverage": 0.93,
                "value_coverage": 0.9,
            }
        }
        for period, days in zip(("train", "validation"), (1250, 400))
    }


@pytest.mark.parametrize(
    "field,value,gate",
    [
        ("rank_ic", 0.0, "SIGN"),
        ("rank_ic", 0.01, "SIGN"),
        ("rank_ic", -0.01, "PASS"),
        ("coverage", 0.65, "COVERAGE"),
        ("valid_dates", 349, "COVERAGE"),
    ],
)
def test_validation_gate(field, value, gate):
    v = example()
    v["validation"]["target_5"][field] = value
    assert screen(v) == gate
    weak = deepcopy(v)
    weak["train"]["target_5"]["rank_ic"] = 0.004
    if gate != "COVERAGE":
        assert screen(weak) == "WEAK_TRAIN"


def test_strict_corr_and_layer_cycle():
    ids = list("abcde")
    corr = pd.DataFrame(np.eye(len(ids)), index=ids, columns=ids)
    corr.loc["b", "a"] = -0.60
    corr.loc["c", "d"] = np.nan
    corr.loc["e", "a"] = 0.59
    rows = [{"factor_id": k, "layer": l} for k, l in zip(ids, ["I", "I", "I", "II", "III"])]
    keep, reasons = choose(rows, corr)
    assert keep == ["a", "d", "e"]
    assert reasons["c"] == reasons["b"] != "FROZEN"


def test_replay_must_be_exact_including_nulls():
    x = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=2),
            "instrument_id": ["a", "a"],
            "value": [np.nan, 1.0],
        }
    )
    identical(x, x.copy())
    for y in [x.iloc[::-1], x.fillna(0), x.assign(value=[np.nan, np.nextafter(1.0, 2.0)])]:
        with pytest.raises(ValueError):
            identical(x, y)


def test_protocol_and_input_contract(tmp_path):
    assert PLAN["enable_llm_review"] and len({k for k, _ in AGENTS}) == 7
    assert "Reject" in MarketPrompts().quality("judge_agent", "def factor(df): pass")
    s = Preflight(tmp_path)
    f = Factor(
        """def factor(df):
    '''Read price.'''
    return df['amount']
""",
        "mechanism",
        ("close",),
        1,
        stock_scope="instrument",
        dependency="finite",
    )
    with pytest.raises(ValueError, match="literal indexing"):
        s.validate_values(f, None)
