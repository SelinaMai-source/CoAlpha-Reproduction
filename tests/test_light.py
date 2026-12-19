"""Deterministic engineering fixtures. No historical market results or provider calls."""

import json
import re
import numpy as np
import pandas as pd
import pytest
from coalpha.fitness import select, metrics, daily_spearman, PoolNovelty
from coalpha.state import digest, read
from coalpha.search import Search, paper_fitness
from coalpha.prompts import Prompts
from coalpha.paper import paper_task, OHLCV
from test_engine import sandbox, ROOT


def test_composite_percentile_and_absolute_floors():
    names = ["ic", "rank_ic", "icir", "rank_icir"]
    rows = [
        dict(factor_id=str(i), ast_hash=str(i), score=dict(zip(names, v)))
        for i, v in enumerate([(4, 4, 4, 1), (3, 3, 3, 2), (2, 2, 2, 3), (1, 1, 1, 4)])
    ]

    def selected(mode, low=0.1):
        return select(
            rows, [0.65, 0.8], [[0.1] * 4, [0.1, 0.1, 0.1, low]], 4, selection_mode=mode
        )

    assert selected("strict_all")[0] == []
    assert selected("composite_percentile")[1] == rows[:1]
    assert not selected("composite_percentile", 1.1)[1]
    assert not select(rows, [0.65, 0.8], [[0] * 5] * 2, 4, use_mi=True)[0]


def test_sampled_mi_and_common_ranks():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "date": np.repeat(pd.date_range("2020-01-01", periods=10), 25),
            "instrument_id": np.tile(np.arange(25), 10),
            "value": rng.normal(size=250),
            "target": rng.normal(size=250),
        }
    )
    off = metrics(x)
    on = metrics(x, use_mi=True, mi_sample_dates=3)
    assert off["mi"] is None and on["mi_dates"] == 3 and off["rank_ic"] == on["rank_ic"]
    assert metrics(x, use_mi=True, mi_sample_dates=3) == on
    series = x.set_index(["date", "instrument_id"]).value
    corr, n = daily_spearman(series, -series.iloc[::2].pow(3))
    assert corr == pytest.approx(-1) and n == 10
    pool = PoolNovelty()
    pool.remember("a", x)
    pool.selected([{"factor_id": "a"}], [])
    assert pool.compare(x.assign(value=-3 * x.value))["mean_spearman"] == pytest.approx(-1)


class ControlledClient:
    """Generate a few distinct signals and deliberate repeats to exercise both duplicate gates."""

    def __init__(self):
        self.ledger = self
        self.calls = []
        self.initial = 0
        self.new = set()

    def summary(self):
        return {"mock_requests": len(self.calls)}

    def chat(self, system, prompt, request, **kw):
        assert not re.search(r"\b[0-9a-f]{64}\b", prompt + system)
        self.calls.append(request[-1])
        step = request[-1]
        if not kw["json_mode"]:
            raw = "Use the available numeric columns only."
        else:
            out = json.loads(prompt.splitlines()[-1])["required_response"]
            for review in out.get("reviews", []):
                review.update(verdict="PASS", reason="Controlled response")
            for row in out.get("factors", []):
                expr = "df.close"
                if step[0] == "initial":
                    expr = (
                        ["df.close", "df.open", "df.high", "df.low", "-df.close"][self.initial]
                        if self.initial < 5
                        else "df.close"
                    )
                    self.initial += 1
                elif (
                    len(step) > 5
                    and step[2] == "generation"
                    and step[5] == "mutation"
                    and step[3] not in self.new
                ):
                    self.new.add(step[3])
                    expr = [
                        "df.close+df.open",
                        "df.high+df.low",
                        "df.volume",
                        "df.volume+df.high",
                    ][step[3] - 1]
                fields = sorted(set(re.findall(r"df\.(\w+)", expr)))
                expr = expr.replace("df.open", "df['open']")
                row.update(
                    code="def signal(df):\n    return " + expr,
                    fields=fields,
                    expected_sign=-1 if expr.startswith("-") else 1,
                    mechanism="Generated from an offline test distribution",
                )
            raw = json.dumps(out)
        key = digest(request)
        return {"complete": True, "text": raw}, {
            "request_hash": key,
            "model": "mock",
            "response_id": key,
        }


def test_full_light_with_real_sandbox(tmp_path):
    cfg = read(ROOT / "configs/profiles.json")["gf_light"] | dict(
        run_identity="engineering", model="mock", json_mode=True, format_corrections=1
    )
    rng = np.random.default_rng(19)
    x = pd.DataFrame(rng.standard_normal((512, 5)), columns=OHLCV)
    x["date"] = np.repeat(pd.date_range("2020-01-01", periods=16), 32)
    x["instrument_id"] = np.tile([str(i) for i in range(32)], 16)
    x["scope_member"] = True
    y = x[["date", "instrument_id"]].assign(
        target=(
            0.8 * x.close
            + 0.6 * x.open
            + 0.4 * x.high
            + 0.27 * x.low
            + 0.15 * x.volume
            + 0.35 * rng.normal(size=len(x))
        )
    )
    client = ControlledClient()
    run = Search(
        tmp_path,
        client,
        Prompts(ROOT, OHLCV, 10),
        sandbox(),
        {"stock": x},
        paper_fitness(y, cfg),
        cfg,
        task_spec=paper_task("gf_light", 10),
    )
    pool, status = run.execute("gf_light")
    receipt = read(tmp_path / "status.json")
    coverage = read(tmp_path / "coverage.json")
    print(
        json.dumps(
            {
                "mode": "OFFLINE_MOCK",
                "status": status,
                "coverage": coverage,
                "states": receipt["trial_states"],
                "requests": len(client.calls),
                "final_pool": len(pool),
            }
        )
    )
    assert status == "COMPLETE" and pool and client.initial == 16
    assert coverage["recorded_generations"] == 4 and coverage["evaluated_children"] > 0
    assert (
        receipt["trial_states"]["CORR_DUPLICATE"] >= 1
        and len(client.calls) <= cfg["max_transport_attempts"]
    )
    assert not receipt["trial_states"].get("REPAIR_FAILED")
    assert all(r["review_status"] == "REVIEW_PASSED" and r["score"]["mi"] is None for r in pool)
    dup = next(t for t in run.all_trials() if t["status"] == "CORR_DUPLICATE")
    assert not any(s[:-1] == dup["trial"] and s[-1].endswith("_agent") for s in client.calls)
