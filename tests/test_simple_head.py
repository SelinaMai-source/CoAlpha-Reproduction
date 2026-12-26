"""Independent fixtures for the short-form language, two masks and publication gate."""

import ast
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from coalpha.factor import Factor
from coalpha.state import Blocked, digest, file_hash, freeze, read
from studies.simple_head import __main__ as cli
from studies.simple_head import mine, provider, score
from studies.simple_head.panel import FIELDS, KEYS, LABELS
from studies.simple_head.rules import ALLOWED, LocalGate, check_formula


def spec(expression):
    code = 'def factor(df):\n    """Measured imbalance."""\n    return ' + expression
    fields = tuple(
        sorted(
            {n.slice.value for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Subscript)}
        )
    )
    return Factor(
        code,
        "Directional differentiation",
        fields,
        1,
        stock_scope="instrument",
        dependency="finite",
        expected_sign=1,
    )


UP = "df['up_min_volume']"
DOWN = "df['down_min_volume']"


def test_single_arithmetic_return():
    expression = f"({UP}-{DOWN})/({UP}+{DOWN})"
    assert check_formula(spec(expression), "B") == {"distinct_inputs": 2, "operations": 3}
    assert (
        check_formula(spec("df['prev_close'] / (df['high_120']-df['low_60'])"), "A")[
            "distinct_inputs"
        ]
        == 3
    )


@pytest.mark.parametrize(
    "expr",
    [
        UP,
        f"{UP}/({DOWN}+1)",
        f"{UP} - {DOWN}*0.25",
        f"{UP}.abs() - {DOWN}",
        f"{UP}**{DOWN}",
        f"{UP} / {DOWN} / {UP} / {DOWN}",
        f"{UP}.shift(1) + {DOWN}",
        f"({UP}+{DOWN})/({UP}+{DOWN})",
        f"{UP} + df['down_min_amount']",
        f"({UP}+{DOWN}) / (df['up_min_amount'] + df['down_min_amount'])",
        f"{UP} + df['prev_close']",
        f"{UP} + df['target']",
    ],
)
def test_reject_before_execution(expr):
    with pytest.raises(ValueError):
        LocalGate("B").validate_values(spec(expr), pd.DataFrame())


def test_physical_whitelist_and_boundary(tmp_path, monkeypatch):
    assert ALLOWED["B"] == {
        "up_min_volume",
        "down_min_volume",
        "up_min_amount",
        "down_min_amount",
    }
    assert len(ALLOWED["A"]) == 13 and not ALLOWED["A"] & ALLOWED["B"]
    monkeypatch.setattr(mine, "WORK", tmp_path)
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-01-11"]),
            "instrument_id": ["A"],
            "target": [0.1],
            "tradable": [True],
            "matured_on": pd.to_datetime(["2021-01-13"]),
        }
    )
    frame = frame.assign(**{k: 1.0 for k in FIELDS["B"]})
    path = tmp_path / "B.parquet"
    frame.to_parquet(path, index=False)
    freeze(tmp_path / "inputs.json", {"units": FIELDS, "panels": {"B": file_hash(path)}})
    projection = mine.load("B")
    assert set(projection).isdisjoint(LABELS)
    assert set(projection) == ALLOWED["B"] | set(KEYS) | {"scope_member"}
    frame.assign(extra=1).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="physical"):
        mine.load("B")
    frame.assign(date=pd.Timestamp("2023-12-30")).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="time boundary"):
        mine.load("B")


def test_negative_sign_and_overlap_cannot_be_reinterpreted():
    days = [*pd.bdate_range("2018-02-01", periods=5), *pd.bdate_range("2022-06-02", periods=5)]
    base = pd.DataFrame(
        [(d, str(i), i if d.year < 2022 else -i) for d in days for i in range(8)],
        columns=KEYS + ["target"],
    ).assign(tradable=True)
    values = base[KEYS].assign(value=np.tile(np.arange(8), 10))
    assert score.metrics(base, values, 1, "train")["status"] == "PASS"
    result = score.metrics(base, values, 1, "validation")
    assert result["status"] == "DIRECTION" and result["head_pair_accuracy"] == 0
    assert not score.independent({"p": {"mean_abs": 0.60}})
    assert not score.independent({"p": {"mean_abs": None}})
    assert score.independent({"p": {"mean_abs": 0.5999}})
    assert mine.PLAN["pre_review_max_abs_spearman"] == 0.85


def test_pre_review_uses_whole_training_cohort(tmp_path, monkeypatch):
    days = pd.bdate_range("2021-06-01", periods=10)
    frame = pd.DataFrame([(d, str(i)) for d in days for i in range(10)], columns=KEYS)
    ref = frame.assign(value=np.tile(np.arange(10), 10))
    path = tmp_path / "prior.parquet"
    ref.to_parquet(path, index=False)
    monkeypatch.setattr(mine, "WORK", tmp_path)
    monkeypatch.setattr(mine, "historical", lambda: ({"id": "prior"}, path))
    cohort = mine.Cohort({"A": frame, "B": frame})
    monkeypatch.setattr(cohort, "_vector", lambda _: -ref.set_index(KEYS).value)
    match = cohort.check(["initial", "B", "agent", 0], spec(f"{UP}-{DOWN}"))
    assert match["threshold"] == 0.85 and match["mean_abs_spearman"] == 1.0
    assert match["reference"] == "prior" and match["common_dates"] == 10


def test_no_model_mixing_or_excess_allowance(tmp_path, monkeypatch):
    monkeypatch.setattr(provider, "WORK", tmp_path)
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    report = {
        "isValid": True,
        "unit": "USD",
        "daily_usage": [{"date": today}],
        "subscription": {
            **{k + "_limit_usd": 500 for k in ("daily", "weekly", "monthly")},
            **{k + "_usage_usd": 450 for k in ("daily", "weekly", "monthly")},
        },
        "model_stats": [
            {"model": provider.PRO, "requests": 10, "actual_cost": 150},
            {"model": provider.FLASH, "requests": 2, "actual_cost": 1},
        ],
    }
    fake = SimpleNamespace(
        config=SimpleNamespace(
            endpoint="https://example.test/v1", model=provider.FLASH, key="fixture"
        ),
        chat=None,
    )
    check = provider.Meter(fake, lambda *_: report)
    with pytest.raises(Blocked, match="PRO_AVAILABLE"):
        check.check()
    fake.config.model = provider.PRO
    check.check()
    assert check.remaining == 3
    monkeypatch.setattr(provider, "used", lambda: {provider.PRO: 3, provider.FLASH: 0})
    with pytest.raises(Blocked, match="API_RATE_LIMITED"):
        check.check()
    monkeypatch.setattr(
        provider, "used", lambda: {provider.PRO: provider.LIMIT, provider.FLASH: 0}
    )
    with pytest.raises(Blocked, match="ATTEMPT_LIMIT"):
        check.check()


def test_readonly_delivery_requires_matching_commitment(tmp_path, monkeypatch):
    folder = tmp_path / "repository"
    folder.mkdir()
    monkeypatch.setattr(cli, "WORK", folder)
    monkeypatch.setattr(cli, "ROOT", folder)
    monkeypatch.setattr(cli, "contract", lambda: {"phase": "fixture"})
    old = folder / "11111111.parquet"
    pd.DataFrame(
        {"date": [pd.Timestamp("2018-04-02")], "instrument_id": ["A"], "value": [0.2]}
    ).to_parquet(old, index=False)
    row = {
        "id": "11111111" + "a" * 56,
        "short_id": "11111111",
        "file": old.name,
        "sha256": file_hash(old),
        "oriented": True,
        "expected_sign": -1,
        "rows": 1,
        "origin": "historical_reassessment",
    }
    monkeypatch.setattr(cli, "historical", lambda: (row, old))
    seal = {"protocol": digest(cli.contract()), "definitions": []}
    freeze(folder / "validation_seal.json", seal)
    dest = tmp_path / "outside"
    with pytest.raises(ValueError):
        cli.publish(dest, {"seal": {}, "factors": [row]})
    cli.publish(dest, {"seal": seal, "factors": [row]})
    try:
        assert dest.stat().st_mode & 0o777 == 0o555
        assert all(x.stat().st_mode & 0o777 == 0o444 for x in dest.iterdir())
        assert read(dest / "manifest.json")["factors"] == [row]
        assert file_hash(dest / old.name) == file_hash(old)
    finally:
        dest.chmod(0o700)


def test_one_signed_exchange_duplicate_skips_both_reviews(tmp_path, monkeypatch):
    """Synthetic-only transport and known test operations, with real ledger and binders."""
    import json

    from coalpha import llm
    from coalpha.state import Ledger
    from studies.intraday_pro.dedup import MonotonicGate

    for module in (mine, provider, score):
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setattr(mine, "contract", lambda: {"fixture": True})
    monkeypatch.setattr(score, "contract", mine.contract)
    model = provider.PRO
    ledger = Ledger(provider.ledger_path(model), {"total": 0, "paper": 0}, unlimited=True)
    cfg = llm.APIConfig(
        "https://example.test/v1",
        model,
        "fixture-credential",
        timeout=60,
        concurrency=1,
        pricing=None,
        reasoning_effort="none",
        stream=True,
    )
    client = llm.Client(cfg, ledger, "paper")
    client.validation_scope = provider.scope(model)
    calls = []

    def mock_http(url, key, timeout, route, body):
        assert url == "https://example.test/v1" and route == "/chat/completions"
        schema = json.loads(body["messages"][-1]["content"].splitlines()[-1])[
            "required_response"
        ]
        if "reviews" in schema:
            calls.append("review")
            for review in schema["reviews"]:
                review.update(verdict="PASS", reason="Consistent with fixture.")
        else:
            calls.append("generate")
            for i, r in enumerate(schema["factors"]):
                expr = f"{UP}-{DOWN}" if i == 0 else f"{DOWN}-{UP}"
                r.update(
                    code=spec(expr).code,
                    expected_sign=1 if i == 0 else -1,
                    mechanism="Directional imbalance distinguishes leaders.",
                )
        return {
            "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            "choices": [{"message": {"content": json.dumps(schema)}, "finish_reason": "stop"}],
            "id": "fixture-" + str(len(calls)),
            "model": model,
        }

    monkeypatch.setattr(llm, "call_http", mock_http)
    frame = pd.DataFrame(
        [
            (d, str(i), i + 1, 101 - i)
            for d in pd.bdate_range("2020-05-01", periods=12)
            for i in range(100)
        ],
        columns=KEYS + ["up_min_volume", "down_min_volume"],
    )
    frame["scope_member"] = True

    class Known:
        def compute(self, spec, data):
            # Values are derived directly from the two fixed fixture branches.
            return data[KEYS].assign(
                value=spec.expected_sign * (data.up_min_volume - data.down_min_volume)
            )

        def validate_values(self, spec, data, **kwargs):
            check_formula(spec, "B")
            return self.compute(spec, data), {"rows": len(data)}

    cohort = MonotonicGate(frame, Known(), 0.85, directory=tmp_path / "screen")
    runner = mine.engine(model, "B", "fixture", client, {"B": frame}, cohort)
    runner.sandbox = Known()
    runner.generate(["initial", "B", "fixture"], "fixture", 2)
    assert calls == ["generate", "review", "review"]
    assert provider.audit()[model] == {"done": 3}
    assert {r["status"] for r in runner.all_trials()} == {"EVALUATED", "MONOTONIC_DUPLICATE"}
    assert len(list(score.verified(model))) == 1
    runner.generate(["initial", "B", "fixture"], "fixture", 2)
    assert len(calls) == 3


def test_rebind_rejected_envelope_without_changing_body_sign_or_slot(tmp_path, monkeypatch):
    import json

    from studies.simple_head import envelope

    label = ["initial", "B", "fixture"]
    task = mine.task("B")
    checked = []
    search = SimpleNamespace(
        out=tmp_path / "fixture",
        trials=tmp_path / "trials",
        request_dir=tmp_path / "requests",
        task_spec=task,
        config={"run_identity": "fixed", "model": provider.PRO},
        check=lambda *args: checked.append(args),
    )
    original = {"status": "INVALID_RESPONSE"}
    failed = search.trials / (digest([*label, "parse"]) + ".json")
    freeze(failed, original)
    freeze(
        search.out / "batches" / (digest(label) + ".json"),
        {"label": label, "bound_count": 0, "requested_count": 1},
    )
    receipt = {
        "step": label,
        "task_hash": task.hash,
        "status": "COMPLETE",
        "response_sha256": "saved",
    }
    freeze(search.request_dir / (digest(["fixture", "fixed", label]) + ".json"), receipt)
    source = spec(f"{UP}-{DOWN}").code
    row = {
        "slot_index": 0,
        "code": source,
        "expected_sign": -1,
        "mechanism": "Demand exhaustion",
    }
    raw = json.dumps({"factors": [row]}).replace('"expected_sign"', r"\"expected_sign\"")
    monkeypatch.setattr(envelope, "restored", lambda *_: ({"complete": True, "text": raw}, {}))
    assert envelope.recover(search, label, 1)
    assert read(failed) == original
    assert checked[0][0] == [*label, 0]
    result = checked[0][1]
    assert (
        result["code"] == source
        and result["mechanism"] == row["mechanism"]
        and result["expected_sign"] == -1
    )
    assert read(search.out / "recovered.json")["slot_ids"] == [digest([*label, 0])]
    raw = raw.replace("-1", "0")
    with pytest.raises(ValueError):
        envelope.recover(search, label, 1)
    assert len(checked) == 1
