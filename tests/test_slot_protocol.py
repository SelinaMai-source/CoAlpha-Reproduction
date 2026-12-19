"""Protocol and execution invariants, using temporary files and an offline client."""

import json
import sqlite3
import time

import pytest

from coalpha import contracts, cli
from coalpha.exchange import analyses
from coalpha.factor import inspect
from coalpha.paper import paper_task
from coalpha.state import Ledger
from test_review_and_cycles import make_search, FakeClient

TASK = paper_task("deepseek_reproduction", 10)
CODE = "def f(df):\n    return df.close"
PROP = dict(code=CODE, fields=["close"], mechanism="fixture", window=1, expected_sign=1)


def test_generation_formats_and_binding():
    for raw in [
        CODE,
        json.dumps({"code": CODE}),
        "<function 1>" + CODE + "</function 1>",
        json.dumps({"factors": [{"code": CODE}]}),
    ]:
        row = contracts.bind_proposals(raw, TASK, ["a"])["a"]
        assert row["fields"] == ["close"] and row["code"] == CODE
    swapped = {"factors": [dict(slot_index=1, code=CODE), dict(slot_index=0, code=CODE + "+1")]}
    assert contracts.bind_proposals(json.dumps(swapped), TASK, ["a", "b"])["a"][
        "code"
    ].endswith("+1")
    for bad in [True, -1, 0, 2, "1"]:
        swapped["factors"][0]["slot_index"] = bad
        with pytest.raises(ValueError):
            contracts.bind_proposals(json.dumps(swapped), TASK, ["a", "b"])
    with pytest.raises(ValueError):
        contracts.bind_proposals("<function 1>" + CODE + "</function 2>", TASK, ["a"])
    with pytest.raises(ValueError):
        contracts.bind_proposals(
            '{"factors":[{"code":"def f(df): return df.close","code":"junk"}]}', TASK, ["a"]
        )


def test_local_identity_and_semantic_verdict():
    binding = contracts.identity("candidate", CODE, TASK, PROP)
    review = {"slot_index": 0, "verdict": "PASS", "reason": "yes"}
    raw = lambda: json.dumps({"reviews": [review]})
    assert (
        contracts.bind_review(raw(), TASK, binding)["definition_hash"]
        == binding["definition_hash"]
    )
    review["target_role"] = "incorrect"
    assert contracts.bind_review(raw(), TASK, binding)["verdict"] == "FLAG"
    review["definition_hash"] = "fake"
    with pytest.raises(ValueError):
        contracts.bind_review(raw(), TASK, binding)
    assert (
        analyses(
            '{"summary":"ok","analyses":[{"slot_index":0,"analysis":"reason"}]}', [binding]
        )["analyses"][0]["candidate_id"]
        == "candidate"
    )
    assert contracts.bind_proposals(CODE + "+1", TASK, ["candidate"], repair=binding)[
        "code"
    ].endswith("+1")


def test_failure_repaired_before_review_and_max_two(tmp_path):
    hub = make_search(tmp_path, 1, FakeClient())
    attempts = []

    def fail(*_, **kw):
        raise ValueError("future perturbation changed an earlier value")

    hub.sandbox.validate_values = fail

    def ask(step, body, **kw):
        assert "future perturbation changed" in body and TASK.hash not in body
        attempts.append(step[-1])
        return json.dumps(
            {"slot_index": 0, "replacement": PROP | {"code": CODE + "+" + str(len(attempts))}}
        ), {}

    hub.ask = ask
    assert hub.check(["a"], PROP, "creative", (), "initial", {})["status"] == "REJECTED"
    assert attempts == ["code_repair_agent"] * 2


def test_disable_review_does_not_forge_pass(tmp_path):
    client = FakeClient()
    hub = make_search(tmp_path, 1, client, enable_llm_review=False)
    row = hub.check(["x"], PROP, "creative", (), "initial", {})
    assert row["review_status"] == "LOCAL_ONLY" and row["status"] == "EVALUATED"
    assert not client.calls and not (tmp_path / "reviews").exists()
    assert hub.sort([row])[0]


def test_local_constants_and_negative_or_reassigned_lag():
    for op in ("shift", "diff", "pct_change"):
        inspect(f"def f(df):\n    w=5\n    _eps=1e-6\n    return df.close.{op}(w)+_eps")
        inspect(f"def f(df): w = 5; return df.close.{op}(periods=w)")
        for assignment in ("w=-5", "w=2; w=-1", "w=len(df)", "w=1; w+=2"):
            with pytest.raises(ValueError):
                inspect(f"def f(df):\n    {assignment}\n    return df.close.{op}(w)")
    with pytest.raises(ValueError):
        inspect("def f(df): return df.__class__")


def test_ledger_reconcile_age_state_audit_and_idempotence(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/profiles.json").write_text("{}")
    path = tmp_path / ".local/billing.sqlite3"
    ledger = Ledger(path, {"paper": 1000, "total": 1000})
    for i, state in enumerate(["unknown", "unknown", "done", "inflight"]):
        request, *_ = ledger.start("paper", str(i), 10, 10)
        if state != "inflight":
            ledger.finish(request, state, 1 if state == "done" else None, http_status=502)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE requests SET metadata=? WHERE id=1",
            (json.dumps({"finished_at": time.time() - 4000, "http_status": 502}),),
        )
    cmd = [
        "--root",
        str(tmp_path),
        "ledger",
        "reconcile",
        "--older-than-minutes",
        "30",
        "--mark",
        "failed",
    ]
    assert cli.main(cmd + ["--dry-run"]) == 0
    assert ledger.uncertainty() == {"unknown": 2, "inflight": 1}
    assert cli.main(cmd) == cli.main(cmd) == 0
    snapshot = ledger.summary()["paper"]
    assert snapshot["reserved_cny"] == pytest.approx(0.00003)
    assert snapshot["cost_cny"] is None and snapshot["unpriced_calls"] == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT state FROM requests ORDER BY id").fetchall() == [
            ("failed",),
            ("unknown",),
            ("done",),
            ("inflight",),
        ]
        assert conn.execute(
            "SELECT previous_state,new_state,previous_reserved FROM reconciliation_audit"
        ).fetchall() == [("unknown", "failed", 10)]
        assert (
            json.loads(conn.execute("SELECT metadata FROM requests WHERE id=1").fetchone()[0])[
                "http_status"
            ]
            == 502
        )


def test_styles_from_full_initial_label(tmp_path):
    from coalpha.prompts import AGENTS, STYLES
    from coalpha.state import digest

    search = make_search(tmp_path, 1, FakeClient(), diversified=True)
    modes = []

    def guide(agent, mode):
        modes.append(mode)
        return "guide"

    search.prompts.guide = guide
    search._batch = lambda *a, **kw: []
    for _, agent in AGENTS:
        label = ["initial", agent]
        search.generate(label, agent, 1)
        assert (
            modes[-1]
            == STYLES[int(digest([search.config["seed"], label, agent]), 16) % len(STYLES)]
        )
    assert len(set(modes)) > 1


def test_legacy_unknown_without_timestamp(tmp_path):
    import os

    path = tmp_path / "ledger"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE requests(id INTEGER PRIMARY KEY, state TEXT, metadata TEXT, reserved INTEGER, cost INTEGER)"
        )
        db.execute("INSERT INTO requests VALUES(1,'unknown','{}',12,NULL)")
    db.close()
    assert Ledger.reconcile_file(path, 30, mark="failed")["updated"] == 0
    past = time.time() - 3600
    os.utime(path, (past, past))
    assert (
        Ledger.reconcile_file(path, 30, mark="failed", dry_run=True)["legacy_age_bounds"] == 1
    )
    assert Ledger.reconcile_file(path, 30, mark="failed")["updated"] == 1


def test_schema_helpers_do_not_request_internal_identity():
    binding = contracts.identity("identifier", CODE, TASK, PROP)
    schema = contracts.generation_schema(TASK, ["identifier"], PROP)
    review = contracts.review_schema(TASK, [binding])
    for body in (schema, review):
        text = TASK.annotate("instructions", body)
        assert "slot_index" in text and all(key not in text for key in binding)
        assert all(value not in text for value in binding.values())
    assert (
        contracts.proposals(json.dumps(schema), TASK, ["identifier"])["identifier"]["code"]
        == CODE
    )
