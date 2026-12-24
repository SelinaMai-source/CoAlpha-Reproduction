"""Offline tests of the pre-review gate across independent search workers."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pandas as pd
import pytest

from coalpha.contracts import TaskSpec, identity
from coalpha.factor import Factor
from coalpha.panel_mining import PanelPrompts
from coalpha.search import Search
from coalpha.state import digest, read, freeze
from studies.intraday_pro import dedup
from studies.intraday_pro.dedup import MonotonicGate
from studies.intraday_v2 import evaluate, mine
from test_review_and_cycles import FakeClient


X, Y = "mins_3pct_to_limit", "touch_limit_mins"
TASK = TaskSpec(
    "method_reproduction",
    {
        f: dict(meaning=f, unit="minutes", visible_at="close", history=1, role="STOCK_INPUT")
        for f in (X, Y)
    },
    dict(
        role="STOCK_FORWARD_RETURN",
        meaning="future return",
        horizon=2,
        costs="net",
        normalization="daily ranks",
        maturity="second close",
    ),
    ["Synthetic training events"],
    ["Timing may predict future returns."],
)
TRANSFORMS = {
    "x": lambda x: x,
    "-x": lambda x: -x,
    "1 / (x + 1)": lambda x: 1 / (x + 1),
    "np.log1p(x)": np.log1p,
    "(x - 9.5).abs()": lambda x: (x - 9.5).abs(),
}


def training(size=20):
    dates = pd.date_range("2020-03-02", periods=6, freq="B")
    df = pd.MultiIndex.from_product(
        [dates, [f"S{i:02d}" for i in range(size)]], names=["date", "instrument_id"]
    ).to_frame(index=False)
    df[X] = np.tile(np.arange(size, dtype=float), len(dates))
    df[Y] = df[X]
    df["scope_member"] = True
    return df


class OfflineSandbox:
    def compute(self, spec, frame):
        # Match a known transform without executing the proposed text.
        expr = spec.code.split("return ")[-1]
        value = TRANSFORMS[expr](frame[spec.fields[0]])
        return frame[["date", "instrument_id"]].assign(value=value)

    def validate_values(self, spec, frame, **_):
        result = self.compute(spec, frame)
        return result, {"missing_fraction": float(result.value.isna().mean())}


def submit(tmp_path, gate, df, agent, expr="x", field=X, barrier=None):
    client = FakeClient()
    opts = dict(
        model="fixture",
        run_identity="offline",
        json_mode=True,
        enable_llm_review=True,
        deferred_fitness=True,
        enforce_expected_sign=True,
    )
    search = Search(
        tmp_path / agent,
        client,
        PanelPrompts(TASK),
        OfflineSandbox(),
        {"stock": df},
        lambda *_: {"stage": "preflight_only"},
        opts,
        task_spec=TASK,
        pre_review=gate,
    )
    trial = ["initial", "timing", agent, 0]
    code = f'def factor(df):\n    """Event timing."""\n    x = df["{field}"]\n    return {expr}'
    item = dict(
        code=code,
        fields=[field],
        window=1,
        expected_sign=1,
        mechanism="Timing may predict future returns.",
        stock_scope="instrument",
        dependency="finite",
    )
    if barrier:
        barrier.wait(timeout=10)
    row = search.check(trial, item, agent, [], "initial", {"model": "fixture"})
    assert digest(read(search.trials / f"{digest(trial)}.json")) == digest(row)
    assert client.calls == (
        [trial + ["code_quality_agent"], trial + ["judge_agent"]]
        if row["status"] == "EVALUATED"
        else []
    )
    return row


def start(tmp_path, df):
    gate = MonotonicGate(df, OfflineSandbox(), pre_review_max_abs_spearman=0.90)
    first = submit(tmp_path, gate, df, "first")
    assert first["review_status"] == "REVIEW_PASSED"
    return gate, digest(first["trial"])


def duplicate(row, reference, days=6):
    assert row["status"] == "MONOTONIC_DUPLICATE"
    assert row["duplicate_of"] == reference
    assert row["pre_review_check"]["mean_abs_spearman"] == pytest.approx(1)
    assert row["pre_review_check"]["common_dates"] == days


def test_cross_agent_monotone_skips_both_reviews_and_repair(tmp_path):
    df = training()
    gate, reference = start(tmp_path, df)
    for i, expr in enumerate(("-x", "1 / (x + 1)", "np.log1p(x)")):
        duplicate(submit(tmp_path, gate, df, f"other{i}", expr), reference)
    distinct = submit(tmp_path, gate, df, "distinct", "(x - 9.5).abs()")
    assert distinct["status"] == "EVALUATED"
    assert distinct["review_status"] == "REVIEW_PASSED"


def test_daily_absolute_correlations_do_not_cancel(tmp_path):
    df = training()
    reverse = df.date.isin(df.date.unique()[::2])
    df.loc[reverse, Y] = 19 - df.loc[reverse, X]
    gate, reference = start(tmp_path, df)
    duplicate(submit(tmp_path, gate, df, "reverse", field=Y), reference)


def test_rerank_common_observations_and_skip_empty_dates(tmp_path):
    df = training()
    # Common X ranks [1,2,3,4,5,20] must become [1,2,3,4,5,6].
    df.loc[df[X].between(5, 18) | df.date.eq(df.date.max()), Y] = np.nan
    gate, reference = start(tmp_path, df)
    duplicate(submit(tmp_path, gate, df, "sparse", field=Y), reference, days=5)


def test_strict_boundary_is_not_a_duplicate(tmp_path):
    df = training(5)
    # A single adjacent swap gives 1 - 6 * 2 / (5 * 24) = 0.90 each day.
    df[Y] = df[X].replace({0.0: 1.0, 1.0: 0.0})
    gate, _ = start(tmp_path, df)
    row = submit(tmp_path, gate, df, "boundary", field=Y)
    assert row["status"] == "EVALUATED"
    assert row["pre_review_check"]["mean_abs_spearman"] == pytest.approx(0.90)


def test_simultaneous_agents_admit_exactly_one_reference(tmp_path):
    df = training()
    gate = MonotonicGate(df, OfflineSandbox(), pre_review_max_abs_spearman=0.90)
    barrier = Barrier(4)
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(submit, tmp_path, gate, df, f"agent{i}", expr, X, barrier)
            for i, expr in enumerate(("x", "-x", "1 / (x + 1)", "np.log1p(x)"))
        ]
        rows = [j.result(timeout=20) for j in jobs]
    (winner,) = [r for r in rows if r["status"] == "EVALUATED"]
    for row in rows:
        if row is not winner:
            duplicate(row, digest(winner["trial"]))


def test_restore_across_agents_respects_train_tradability_and_pending_review(
    tmp_path, monkeypatch
):
    frame = training().drop(columns="scope_member")
    frame = frame.assign(
        **{k: 1.0 for k in mine.UNITS if k not in frame}, tradable=True, label=0.0
    )
    frame.loc[0, "tradable"] = False
    panel = tmp_path / "dev.parquet"
    pd.concat(
        [frame, frame.iloc[:1].assign(date=pd.Timestamp("2022-03-01"), tradable=True)]
    ).to_parquet(panel, index=False)
    monkeypatch.setattr(mine, "WORK", tmp_path)
    monkeypatch.setattr(mine, "PANEL", panel)
    monkeypatch.setattr(dedup, "PanelSandbox", lambda *_: OfflineSandbox())
    freeze(tmp_path / "identity.json", {"study": "fixture"})
    code = f'def factor(df):\n    """Timing."""\n    x = df["{X}"]\n    return x'
    spec = Factor(
        code, "Timing", (X,), 1, stock_scope="instrument", dependency="finite", expected_sign=1
    )
    trial = ["initial", "timing", "first", 0]
    key = digest(trial)
    path = tmp_path / "agents/first/trials" / f"{key}.json"
    freeze(
        path,
        dict(
            spec.registered(),
            **identity(key, code, mine.TASK, spec.registered()),
            trial=trial,
            factor_id=key,
            model=mine.MODEL,
            agent="first",
            status="REPAIR_PARENT",
            local_validation={},
        ),
    )
    before = path.read_bytes()
    gate = dedup.restore_gate()
    assert len(gate.frame) == len(frame) - 1 and gate.frame.date.max().year == 2020
    assert "label" not in gate.frame and "tradable" not in gate.frame
    # Allow an explanation-only repair. Simulate interruption before the review completed.
    repair = trial + ["repair", 1]
    assert gate.check(repair, spec) == {}
    restored = dedup.restore_gate()
    assert set(restored.values) == {key, digest(repair)}
    assert restored.check(repair, spec) == {}
    other = ["initial", "timing", "second", 0]
    assert restored.check(other, spec)["reference"] == key
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        dedup.restore_gate(0.95)


def test_duplicate_is_a_terminal_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(
        evaluate, "PLAN", dict(agents=[["timing", "second"]], candidates_per_agent=1)
    )
    trial = ["initial", "timing", "second", 0]
    row = dict(
        trial=trial, agent="second", factor_id=digest(trial), status="MONOTONIC_DUPLICATE"
    )
    path = tmp_path / "second/trials" / f"{digest(trial)}.json"
    assert evaluate.complete_slots([path], [row]) == 1


def test_partially_reviewed_slot_has_priority_until_terminal(tmp_path):
    pair = ("I", "first")
    trial = ["initial", *pair, 0]
    key = digest(trial)
    freeze(tmp_path / "reviews/first.json", {"candidate_id": key})
    freeze(tmp_path / "interrupted.json", {"status": "API_RATE_LIMITED"})
    assert mine._pending_review(tmp_path)
    assert not mine._finished(tmp_path, pair, 1)
    assert (tmp_path / "interrupted.json").exists()
    freeze(
        tmp_path / "trials" / f"{key}.json", {"trial": trial, "status": "MONOTONIC_DUPLICATE"}
    )
    assert not mine._pending_review(tmp_path)
    assert mine._finished(tmp_path, pair, 1)
    assert not (tmp_path / "interrupted.json").exists()
    assert (tmp_path / "resumed.json").exists()


def test_only_pointwise_log1p_is_allowed():
    for expr in ["np.log1p(x)", "np.log1p(x, out=x)", "np.log1p(x, x)"]:
        code = f'def factor(df):\n    """Timing."""\n    x = df["{X}"]\n    return {expr}'
        spec = Factor(
            code,
            "Timing",
            (X,),
            1,
            stock_scope="instrument",
            dependency="finite",
            expected_sign=1,
        )
        if expr == "np.log1p(x)":
            mine.check_inputs(spec)
        else:
            with pytest.raises(ValueError):
                mine.check_inputs(spec)
