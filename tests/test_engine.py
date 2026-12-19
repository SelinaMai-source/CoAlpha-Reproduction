from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coalpha.data import paper_panel
from coalpha.factor import Factor, Sandbox, inspect
from coalpha.fitness import metrics, moving_block_ci, select
from coalpha.state import Blocked, Ledger

ROOT = Path(__file__).resolve().parents[1]


def stock_data(n=50):
    dates = pd.bdate_range("2020-01-01", periods=n)
    frames = [pd.DataFrame({"date": dates, "instrument_id": name, "open": sequence, "high": sequence + 1,
                            "low": sequence - 1, "close": sequence + .2, "volume": 100.})
              for name, sequence in (("AA", np.arange(n) + 1.), ("ZZ", 3. * np.arange(n) + 50.))]
    return pd.concat(frames, ignore_index=True), dates


def test_label_exchange_shift_and_maturity():
    frame, dates = stock_data()
    frame = frame.loc[~(frame.date.eq(dates[3]) & frame.instrument_id.eq("AA"))]
    panel = paper_panel(frame, dates, 2)
    row = panel.labels.iloc[0]
    assert not row.valid
    assert row.matured_at.normalize() == dates[3]
    labels = panel.known(dates[0], dates[9], asof=dates[5])
    assert labels.matured_at.max() < dates[5]
    assert labels.loc[labels.instrument_id.eq("ZZ")].iloc[0].target == pytest.approx(59/53-1)
    with pytest.raises(ValueError, match="Duplicate"):
        paper_panel(pd.concat([frame, frame.iloc[:1]]), dates, 2)


@pytest.mark.parametrize("expr", ["df.close.shift(-1)", "df.close.bfill()",
                                  "df.close.rolling(3, center=True).mean()", "pd.read_csv('/etc/passwd')"])
def test_unsafe_input_patterns(expr):
    with pytest.raises(ValueError):
        inspect(f"def signal(df):\n    return {expr}")


def sandbox():
    runner = Sandbox(ROOT)
    try:
        assert runner.probe() == "VERIFIED"
    except Blocked:
        pytest.skip("Host has no supported sandbox")
    return runner


def test_real_isolation_and_group_boundary():
    runner = sandbox()
    data, dates = stock_data()
    spec = Factor("def signal(df):\n    return df.close.groupby(level='instrument_id').diff()",
                  "Close price change within instrument", ("close",), 2)
    values, audit = runner.validate_values(spec, data)
    np.testing.assert_allclose(values.loc[values.date.gt(dates[0]) & values.instrument_id.eq('ZZ'), 'value'], 3)
    assert values.loc[values.date.eq(dates[0]), "value"].isna().all()
    assert audit["valid_rows"] == 98
    future = Factor("def signal(df):\n    return df.close - df.close.mean()",
                    "Uses full history", ("close",), 2)
    with pytest.raises(AssertionError):
        runner.validate_values(future, data)


def test_missing_output_and_date_only():
    runner = sandbox()
    stock, _ = stock_data()
    spec = Factor("def signal(df):\n    return df.close / 0", "Unstable", ("close",), 1)
    with pytest.raises(ValueError, match="Nonfinite"):
        runner.compute(spec, stock)
    timing = Factor("def signal(df):\n    return df.close.diff()", "One value per date",
                    ("close",), 2, "TIMING_DAY", "close", "T1")
    with pytest.raises(ValueError, match="keys"):
        runner.compute(timing, stock)
    assert len(runner.compute(timing, stock.drop_duplicates("date"))) == 50


def test_metrics_pool_and_blocks():
    frame = pd.DataFrame({"date": pd.Timestamp("2020-01-01"), "value": [0, 1, 2, 3], "target": [1, 3, 5, 7]})
    result = metrics(frame, with_mi=False)
    assert result["ic"] == pytest.approx(1)
    assert result["rank_ic"] == pytest.approx(1)
    assert result["icir"] is None
    assert moving_block_ci([.01] * 60) == pytest.approx([.01, .01])
    one = {"factor_id": "a", "ast_hash": "a", "score": dict(ic=.2, rank_ic=.2, icir=1, rank_icir=2, mi=.1)}
    low = {"factor_id": "b", "ast_hash": "b", "score": dict(ic=.1, rank_ic=.1, icir=.5, rank_icir=1, mi=.05)}
    pool, elite, _, decisions = select([one, low], (.65, .8), ([0]*5, [0]*5), 2)
    assert pool == elite == [one] and decisions["elite"] == ["a"]


def test_ledger_reservation_restart_and_unknown(tmp_path):
    p = tmp_path / "billing"
    caps = {"paper": 17, "other": 3, "total": 20}
    ledger = Ledger(p, caps)
    attempt, _, _ = ledger.start("paper", "one", 8, 2)
    ledger.finish(attempt, "done", 5, {"text": "x"}, input_tokens=1)
    ledger = Ledger(p, caps)
    assert ledger.start("paper", "one", 8, 2)[1] == {"text": "x"}
    unknown, _, _ = ledger.start("paper", "two", 8, 2)
    ledger.finish(unknown, "unknown", None)
    with pytest.raises(Blocked, match="uncertain"):
        Ledger(p, caps).start("paper", "two", 8, 2)
    with pytest.raises(Blocked, match="remaining"):
        ledger.start("paper", "three", 5, 2)
    assert ledger.summary()["paper"]["reserved_cny"] == .000008


def test_unlimited_gateway_keeps_unpriced_requests_and_cache(tmp_path, monkeypatch):
    from coalpha import llm

    monkeypatch.setattr(llm, "_env", lambda _path, _extra=(): ({
        "DEEPSEEK_API_KEY": "local-test-placeholder",
        "DEEPSEEK_BASE_URL": "https://gateway.example/v1",
        "DEEPSEEK_MODEL": "deepseek-v4-pro",
        "COALPHA_UNLIMITED_API_BUDGET": "1",
        "COALPHA_TOTAL_BUDGET_CNY": "0",
    }, {}))
    calls = []

    def response(*args):
        if args[3] == "/usage":
            return {"isValid": True, "remaining": 0}
        calls.append(args[-1])
        return {"model": "deepseek-v4-pro", "usage": {"prompt_tokens": 6, "completion_tokens": 1},
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(llm, "call_http", response)
    client = llm.settings(tmp_path, "paper", discover=False)
    assert client.gateway_usage_hint() == {"status": "USAGE_REPORTS_NONPOSITIVE"}
    assert client.chat("System", "Prompt", "run")[0]["text"] == "OK"
    assert client.chat("System", "Prompt", "run")[1]["cached"]
    assert len(calls) == 1
    summary = client.ledger.summary()["total"]
    assert summary["cost_cny"] is None and summary["remaining_cny"] is None
    assert summary["unpriced_calls"] == 1 and summary["input_tokens"] == 6
    capped = Ledger(client.ledger.path, client.ledger.caps)
    with pytest.raises(Blocked, match="Reconcile unpriced calls"):
        capped.start("paper", "another", 1, 2)


def test_rate_limited_request_resumes_only_after_gateway_cooldown(tmp_path, monkeypatch):
    from coalpha import state

    ledger = Ledger(tmp_path / "billing", {"paper": 10, "total": 10})
    for status in ("rejected", "rejected", "rate_limited"):
        attempt, _, _ = ledger.start("paper", "one", 1, 2)
        ledger.finish(attempt, status, 0, retry_not_before=100)
    monkeypatch.setattr(state.time, "time", lambda: 90)
    with pytest.raises(Blocked, match="cooldown"):
        ledger.start("paper", "one", 1, 2)
    monkeypatch.setattr(state.time, "time", lambda: 110)
    assert ledger.start("paper", "one", 1, 2)[0] > attempt


def test_execution_timeout_cleans_scratch_area():
    runner = sandbox()
    data, _ = stock_data()
    runner.timeout = .02
    spec = Factor("def signal(df):\n    return df.close", "Identity used only to verify the deadline",
                  ("close",), 1)
    cache = ROOT / ".local/sandbox-work"
    before = {path.name for path in cache.iterdir()}
    with pytest.raises(ValueError, match="timeout"):
        runner.compute(spec, data)
    assert {path.name for path in cache.iterdir()} == before


def test_halt_and_missing_quote_are_retained_for_label_accounting():
    dates = pd.bdate_range("2020-01-01", periods=7)
    bars = pd.DataFrame({"date": dates, "instrument_id": "A", "open": 1.0, "high": 1.0,
                         "low": 1.0, "close": 1.0, "volume": 10.0, "member": True,
                         "paused": pd.Series([False, True, None, False, False, False, False], dtype="boolean"),
                         "quote_missing": [False, True, True, False, False, False, False]})
    bars.loc[1:2, ["open", "high", "low", "close", "volume"]] = np.nan
    panel = paper_panel(bars, dates, 1)
    assert len(panel.inputs) == 7
    assert panel.features().date.tolist() == [dates[i] for i in (0, 3, 4, 5, 6)]
    assert not panel.labels.loc[panel.labels.date.le(dates[2]), "valid"].any()


@pytest.mark.parametrize("complete", [False, True])
def test_quality_order_and_incomplete_review_do_not_trigger_code_repair(tmp_path, complete):
    from coalpha.prompts import Prompts
    from coalpha.search import Search
    from coalpha.paper import paper_task

    events = []
    panel, _ = stock_data()
    spec = {"code": "def signal(df):\n    return df.close", "mechanism": "close", "expected_sign": 1, "fields": ["close"], "window": 1}

    class LocalRunner:
        def validate_values(self, factor, frame, *, enforce_window):
            assert not enforce_window
            events.append("local")
            return frame.assign(value=frame.close), {"rows": len(frame)}

    class ReviewClient:
        def chat(self, system, prompt, identity, **options):
            events.append(identity[-1][-1])
            assert options["json_mode"]
            import json
            response = json.loads(prompt.splitlines()[-1])["required_response"]
            for item in response["reviews"]:
                item.update(verdict="PASS", reason="verified")
            return {"text": json.dumps(response) if complete else "", "complete": complete}, {
                "finish_reason": "stop" if complete else "length", "model": "fixture", "response_id": "test"}

    prompts = Prompts(ROOT, ("close",), 10)
    prompt = prompts.generate("market_cycle", 1)
    assert 'JSON object with a "factors" array' in prompt
    assert "Output format specification" not in prompt
    search = Search(tmp_path, ReviewClient(), prompts, LocalRunner(), {"stock": panel}, lambda *_: {"original": {"rank_ic": 1.0}, "direction": 1},
                    {"run_identity": "one", "json_mode": True, "model": "fixture"}, task_spec=paper_task("paper_reference", 10))
    row = search.check(["test", 0], spec, "market_cycle", (), "initial", {})
    assert events == (["local", "code_quality_agent", "judge_agent"] if complete else ["local", "code_quality_agent"])
    assert row["status"] == ("EVALUATED" if complete else "LOGIC_UNVERIFIED")
    assert bool(list(search.gates.glob("*.json"))) == complete


def test_bounded_window_and_missing_input_is_not_zero():
    runner = sandbox()
    data, dates = stock_data()
    false_bound = Factor("def signal(df):\n    return df.close.groupby(level='instrument_id').diff(2)",
                         "Two-session change declared as two observations", ("close",), 2)
    with pytest.raises(ValueError, match="dependency exceeds"):
        runner.validate_values(false_bound, data, enforce_window=True)
    missing=Factor("def f(df):\n    return df['missing']", "Missing input", ("close",), 1)
    with pytest.raises(ValueError,match="KeyError, source line 2.*missing"):
        runner.compute(missing,data)
    data.loc[data.date.eq(dates[5]), "close"] = np.nan
    fill = Factor("def signal(df):\n    return df.close.fillna(0)", "Exercise the raw input mask", ("close",), 1)
    one = runner.compute(fill, data)
    assert one.loc[one.date.eq(dates[5]), "value"].isna().all()


def test_sparse_instrument_window_uses_its_own_observations():
    from dataclasses import replace
    runner = sandbox()
    data, dates = stock_data()
    sparse = data[~(data.instrument_id.eq("AA") & data.date.isin(dates[[19,36]]))].copy()
    sparse["scope_member"] = True
    spec = Factor("def signal(df):\n    w = 2\n    _tmp = df.close.diff(w)\n    return _tmp",
                  "Two-observation lag", ("close",), 3, dependency="finite",stock_scope="instrument")
    values, _ = runner.validate_values(spec, sparse, enforce_window=True)
    assert values.loc[values.date.eq(dates[20]) & values.instrument_id.eq("AA"),"value"].item() == pytest.approx(3)
    _,audit = runner.validate_values(replace(spec,window=2), sparse)
    assert "dependency exceeds" in audit["window_warning"]
    with pytest.raises(ValueError,match="dependency exceeds"):
        runner.validate_values(replace(spec,window=2), sparse, enforce_window=True)
