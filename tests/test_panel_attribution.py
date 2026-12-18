import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "gates", Path(__file__).parents[1] / "scripts/diagnose_panel_gates.py"
)
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


def test_opportunities_average_over_days_not_observations():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-05-01", "2022-05-01", "2022-05-03", "2022-05-03"]),
            "instrument_id": ["a", "b", "a", "b"],
            "eligible": [True, True, True, False],
            "forward_return": [0.02, 0.02, -0.08, 1.0],
        }
    )
    df["matured_on"] = df.date + pd.Timedelta(days=2)
    result = gates.opportunity(df)
    assert result["pooled"]["net"] == pytest.approx(-0.03) and result["pooled"]["safety"] == 0.5
    df.loc[0, "matured_on"] = pd.Timestamp("2024-01-02")
    with pytest.raises(ValueError, match="truncated"):
        gates.opportunity(df)


def test_overlapping_rejections_and_unscored_are_separate():
    t = [
        {"status": "EVALUATED", "score": {"a": -1, "b": 0}},
        {"status": "EVALUATED", "score": {"a": 0, "b": 2}},
        {"status": "REPAIR_FAILED", "phase": "schema"},
    ]
    r = gates.reasons(t, ["a", "b"], [[0, 1], [1, 2]])
    assert r["scored"] == 2 and r["phases_for_unscored"] == {"schema": 1}
    assert r["floors_before_percentiles"]["parent"] == {
        "fail_count": {"a": 1, "b": 1},
        "pass_all_floors": 1,
    }
