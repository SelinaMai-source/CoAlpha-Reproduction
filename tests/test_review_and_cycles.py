"""ENGINEERING_TEST fixtures. No market return or gateway output is represented."""

from collections import Counter
import json
from pathlib import Path

import pandas as pd
import pytest

from coalpha import contracts
from coalpha.paper import paper_task
from coalpha.prompts import Prompts, STYLES
from coalpha.routing_campaign import Campaign
from coalpha.search import Search
from coalpha.state import Blocked, Ledger, digest, read

ROOT = Path(__file__).resolve().parents[1]


def routing_task():
    return contracts.TaskSpec("routing_research",
        {"gap": {"meaning": "matched high minus low opening gap", "unit": "return decimal",
                 "history": 60, "visible_at": "previous mature close", "role": "STATE_INPUT"}},
        {"role": "EXPERT_B_MINUS_A", "meaning": "mean B minus A cohort payoff", "horizon": 20,
         "costs": "net ledger fees", "normalization": "fixed reference amount", "maturity": "cohort exits"},
        ["A and B share all policy details except the stated input."],
        ["Gap dispersion may predict when the input adds information."],
        {"A": "unchanged model", "B": "same model retrained after dropping the input",
         "only_difference": "one dropped input"})


@pytest.mark.parametrize("kind", ["missing", "placeholder", "unknown", "repeated", "empty",
                                  "truncated", "verdict", "stale", "task_mismatch", "flag", "semantic", "pass"])
def test_review_gate_blocks_bad_candidates_from_parents_and_archive(tmp_path, kind):
    task = routing_task()
    hub = Campaign.__new__(Campaign)
    hub.out, hub.task = tmp_path, task
    records = [{"id": key, "family": "flow_payoff", "status": "NUMERIC_PIT_VALID",
                "definition": {"code": f"def f(df):\n    return df.gap + {i}"},
                "development": [{"pass": True, "bucket_gap": 1}, {"pass": True, "bucket_gap": 2}]}
               for i, key in enumerate(("slot-001", "slot-002"))]
    a, b = [contracts.identity(r["id"], r["definition"]["code"], task) for r in records]

    def ask(key, body):
        assert body["review"][0]["slot_index"] == 0 and a["source_hash"] not in json.dumps(body)
        assert "high-low group statistic" in body["checks"][-1]
        assert task.hash not in json.dumps(body)
        expected = [x | {"verdict": "PASS"} for x in body["output"]["reviews"]]
        changes = {
            "missing": [expected[0]], "placeholder": [expected[0] | {"candidate_id": "candidate"}, expected[1]],
            "unknown": [expected[0] | {"candidate_id": "made-up"}, expected[1]],
            "repeated": [expected[0], expected[0]], "verdict": [expected[0] | {"verdict": "OK"}, expected[1]],
            "stale": [expected[0] | {"source_hash": "old"}, expected[1]],
            "task_mismatch": [expected[0] | {"task_hash": "old"}, expected[1]],
            "flag": [expected[0] | {"verdict": "FLAG"}, expected[1]],
            "semantic": [expected[0] | {"inputs_are_expert_returns": True}, expected[1]],
        }
        return {"request": key, "complete": kind != "truncated",
                "text": "" if kind == "empty" else json.dumps({"reviews": changes.get(kind, expected)})}

    hub.ask = ask
    hub._review("first", "flow_payoff", records)
    passed = [r["id"] for r in hub.development_pool(records)]
    parents, operation = hub._parents("flow_payoff", records, "crossover")
    assert passed == (["slot-001", "slot-002"] if kind == "pass" else
                      ["slot-002"] if kind in {"flag", "semantic"} else [])
    assert [x["id"] for x in parents] == (passed if kind == "pass" else [])
    assert operation == ("crossover" if kind == "pass" else "initial")
    if kind == "semantic":
        assert read(tmp_path / "review_status/slot-001.json")["semantics_match"] is False


def test_missing_ab_semantics_and_identity_restart(tmp_path):
    spec = routing_task()
    with pytest.raises(ValueError, match="A/B"):
        contracts.TaskSpec.from_dict(spec.as_dict() | {"comparison": None})
    cfg = {"framework": {"tree": "one"}, "data": {"snapshot": "real-placeholder"},
           "config": {"seed": 1}, "model": {"requested": "fixture"}}
    p = tmp_path / "identity.json"
    one = contracts.bind_run(p, task=spec, **cfg)
    assert one == contracts.bind_run(p, task=spec, **cfg)
    with pytest.raises(Blocked, match="RUN_IDENTITY_MISMATCH"):
        contracts.bind_run(p, task=spec, **(cfg | {"framework": {"tree": "two"}}))
    with pytest.raises(Blocked, match="RUN_IDENTITY_MISMATCH"):
        contracts.bind_run(p, task=spec, **(cfg | {"config": {"seed": 2}}))


class FakeClient:
    def __init__(self):
        self.calls = []
        self.cache = {}
        self.ledger = self

    def summary(self):
        return {"ENGINEERING_TEST": len(self.calls)}

    def chat(self, _system, prompt, request, **opts):
        key = digest(request)
        if key in self.cache:
            return self.cache[key]
        step = request[-1]
        self.calls.append(step)
        if opts["json_mode"]:
            output = json.loads(prompt.splitlines()[-1])["required_response"]
            if "reviews" in output:
                for row in output["reviews"]:
                    row["verdict"] = "PASS"
            elif "analyses" in output:
                for row in output["analyses"]:
                    row["analysis"]="Fixture analysis of this exact definition"
            else:
                for row in output["factors"]:
                    n = int(digest([key,row["slot_index"]])[:8], 16)
                    row.update(code=f"def signal(df):\n    return df.close + {n}", fields=["close"])
            text = json.dumps(output)
        else:
            text = "Controlled guideline and feedback"
        reply = ({"text": text, "complete": True}, {"model": "fixture", "response_id": key, "request_hash": key})
        self.cache[key] = reply
        return reply


class FakeSandbox:
    def validate_values(self, _, frame, *, enforce_window):
        assert not enforce_window
        return frame.assign(value=frame.close), {"missing_fraction": 0}


def make_search(tmp_path, H, client, **overrides):
    config = read(ROOT / "configs/profiles.json")["paper_reference"] | {
        "run_identity": "engineering-only", "model": "fixture", "json_mode": True, "initial": 4,
        "parent_pool": 2, "initial_agents": 2, "leaders": ["creative"], "generations": 8, "subcycle": H,
    } | overrides
    data = pd.DataFrame({"date": [pd.Timestamp("2020-01-01")], "instrument_id": ["ONE"], "close": [1.]})
    return Search(tmp_path, client, Prompts(ROOT, ["close"], 10), FakeSandbox(), {"stock": data},
                  lambda *_: {"direction": 1, "original": {"rank_ic": 1.0}, "score": dict.fromkeys(("ic","rank_ic","icir","rank_icir","mi"), 1.0)},
                  config, task_spec=paper_task("paper_reference", 10))


def test_cycle_restarts_and_parent_sources(tmp_path):
    results = []
    for H in (2, 8):
        out = tmp_path / str(H)
        client = FakeClient()
        test = make_search(out, H, client)
        first, status = test.execute("ENGINEERING_TEST")
        assert status == "COMPLETE" and first
        calls = len(client.calls)
        second, status = make_search(out, H, client).execute("ENGINEERING_TEST")
        assert counters(first) == counters(second)
        assert len(client.calls) == calls
        assert all(r["review_status"] == "REVIEW_PASSED" for r in second)
        starts = [read(p) for p in sorted((out / "cycles").glob("*-start.json"))]
        stops = [read(p) for p in sorted((out / "cycles").glob("*-end.json"))]
        assert len(starts) == len(stops) == 8 // H
        for entry, stop in zip(starts, stops, strict=True):
            assert stop["last_generation"] == entry["planned_end"]
            assert entry["parent_ids"]
        for entry in starts[1:]:
            assert entry["parent_source"] == "previous_elites_plus_fresh_task_seeds"
            assert set(entry["parent_ids"]) <= set(entry["elite_inherited"] + entry["fresh_ids"])
            assert entry["requested_count"] == entry["received_count"] == 6
        gen = read(out / "generations/creative-02.json")
        assert gen["injection"] and gen["elite_inherited"] and gen["fitness_qualified_count"] > 0
        assert {"mutation", "crossover", "crossover_mutation"} <= {r["operation"] for r in first + test.all_trials()}
        assert any("feedback" in x for x in client.calls)
        assert any("rewrite" in x and x[-1] in STYLES for x in client.calls)
        results.append(starts)
    assert [s["start"] for s in results[0]] == [1,3,5,7]
    assert [s["start"] for s in results[1]] == [1]


def counters(rows):
    return Counter(r["factor_id"] for r in rows)


def test_ablation_bypasses_generation_hooks(tmp_path):
    client = FakeClient()
    runner = make_search(tmp_path, 2, client, hierarchy=False, diversified=False,
                         adaptive=False, evolution=False)
    assert runner.run_paper()
    assert not (tmp_path/"cycles").exists()
    assert all("rewrite" not in c and "feedback" not in c and c[:2] == ["initial", "creative"]
               for c in client.calls)


def test_scope_counts_failed_transports_and_cached_replies(tmp_path):
    ledger = Ledger(tmp_path/"ledger.db", {"total": 2000, "paper": 1000})
    for i in range(20):
        request, _, _ = ledger.start("paper", f"request-{i}", 0, 1, validation_scope="same")
        ledger.finish(request, "done" if i == 0 else "rejected", 0, {"value": 1})
    assert ledger.start("paper", "request-0", 0, 1, validation_scope="same")[0] is None
    with pytest.raises(Blocked, match="LIVE_REQUEST_LIMIT"):
        ledger.start("paper", "request-20", 0, 1, validation_scope="same")
    request, _, _ = ledger.start("paper", "other", 0, 1)
    ledger.finish(request, "unknown", None)
    with pytest.raises(Blocked, match="API_RECONCILIATION_REQUIRED"):
        ledger.start("paper", "next", 0, 1, require_reconciled=True)


@pytest.mark.parametrize("failed_role", ["code_quality_agent", "judge_agent"])
def test_repair_repeats_local_and_logic_review(tmp_path, failed_role):
    events = []
    runner = make_search(tmp_path, 8, FakeClient())
    original = {"code": "def signal(df):\n    return df.close", "fields": ["close"],
                "mechanism": "fixture", "expected_sign": 1, "window": 1}

    class Runner(FakeSandbox):
        def validate_values(self, spec, frame, *, enforce_window):
            events.append("numeric")
            return super().validate_values(spec, frame, enforce_window=enforce_window)

    def answer(label, prompt, **_):
        role = label[-1]
        events.append(role)
        necessary = json.loads(prompt.splitlines()[-1])["required_response"]
        if "replacement" in necessary:
            assert necessary["slot_index"] == 0 and "source_hash" not in necessary
            necessary["replacement"] = original | {"code": "def signal(df):\n    return df.close + 1"}
        else:
            for check in necessary["reviews"]:
                check["verdict"] = "FLAG" if role == failed_role and "repair" not in label else "PASS"
        return json.dumps(necessary), {"request_hash": "fixture"}

    runner.sandbox = Runner()
    runner.ask = answer
    row = runner.check(["test", 0], original, "creative", (), "initial", {})
    assert row["status"] == "EVALUATED" and row["review_status"] == "REVIEW_PASSED"
    assert events.count("numeric") == 2 and events[-3:] == ["numeric", "code_quality_agent", "judge_agent"]
    assert events.count("code_repair_agent" if failed_role == "code_quality_agent" else "logic_improvement_agent") == 1
    assert len(row["parents"]) == 1


def test_plateau_closes_actual_cycle(tmp_path):
    runner = make_search(tmp_path, 8, FakeClient(), plateau_window=2)
    runner.run_paper()
    close = read(tmp_path / "cycles/creative-01-end.json")
    assert close["reason"] == "plateau" and close["last_generation"] == 4


def test_matrix_legacy_is_read_only_and_version_changes_require_new_id(tmp_path, monkeypatch):
    import shutil
    from coalpha import paper

    for name in ("docs/reproduction_matrix.csv", "configs/profiles.json", "configs/datasets.json"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    def controlled(*args):
        return {"ENGINEERING_TEST": True}
    monkeypatch.setattr(paper, "_run_matrix", controlled)
    old = tmp_path / ".local/runs/deepseek_reproduction/old-T1-22"
    old.mkdir(parents=True)
    receipt = old / "matrix_status.json"
    receipt.write_text('{"status": "historic"}')
    with pytest.raises(Blocked, match="Legacy matrix is read-only"):
        paper.run_matrix(tmp_path, "deepseek_reproduction", "T1-22", "old")
    assert receipt.read_text() == '{"status": "historic"}'
    for experiment in ("T1-22", "T3-01"):
        assert paper.run_matrix(tmp_path, "deepseek_reproduction", experiment, "new", parent_run_id="old")
    cfg = tmp_path / "configs/profiles.json"
    cfg.write_text(cfg.read_text() + "\n")
    with pytest.raises(Blocked, match="changed"):
        paper.run_matrix(tmp_path, "deepseek_reproduction", "T1-22", "new", parent_run_id="old")


def test_strict_generation_audit_and_replay(tmp_path):
    from coalpha.state import write
    client = FakeClient()
    def run():
        return make_search(tmp_path,2,client,generations=2,pool_size=2,strict_scale=True,
            saturate_schedule=True,format_corrections=1,diversified=False)
    first,status = run().execute("ENGINEERING_TEST")
    assert status=="COMPLETE"
    desc=read(tmp_path/"coverage.json")
    assert desc["generated_children"]==desc["planned_children"]==desc["evaluated_children"]==12
    assert not desc["deviations"]
    # An independent, empty client must not have to fetch a single exchange.
    client=FakeClient()
    second,status=run().execute("ENGINEERING_TEST")
    assert status=="COMPLETE" and not client.calls and counters(first)==counters(second)
    before=read(tmp_path/"candidate_pool.json")
    sample=next((tmp_path/"exchanges").glob("*.json"))
    doc=read(sample)
    doc["meta"]["response_id"]="different"
    write(sample,doc)
    _, status=run().execute("ENGINEERING_TEST")
    assert status=="CHECKPOINT_INTEGRITY"
    assert before==read(tmp_path/"candidate_pool.json")


def test_strict_scale_sparse_parent_never_self_crosses(tmp_path):
    from coalpha.schedule import slots
    one=[{"factor_id":"a"}]
    assert [x[1] for x in slots(one,3,saturate=True)]==["mutation"]*3
    pairs=list(slots(one+[{"factor_id":"b"}],32,saturate=True))
    assert len(pairs)==96 and all(a!=b for _,op,a,b in pairs if op!="mutation")
    test=make_search(tmp_path,1,FakeClient(),strict_scale=True,saturate_schedule=True,
                     initial=1,initial_agents=1,generations=1,pool_size=1,format_corrections=1)
    _,status=test.execute("ENGINEERING_TEST")
    assert status=="UNDERFILLED"
    report=read(tmp_path/"coverage.json")
    assert report["generated_children"]==2 and "CHILDREN_UNDERFILLED" in report["deviations"]


def test_bounded_contract_correction_and_transport(tmp_path):
    from coalpha.exchange import exchange, document, analyses
    from coalpha.state import Blocked
    runner=make_search(tmp_path,1,FakeClient(),format_corrections=1)
    calls=[]
    def wrong_then_valid(step,prompt,**opts):
        calls.append(step)
        return ('{"a":1,"a":2}' if len(calls)==1 else '{"a":2}'),{"request_hash":"mock"}
    runner.ask=wrong_then_valid
    result,_=exchange(runner,["generate"],"description\n{}",document)
    assert result=={"a":2} and calls==[["generate"],["generate","format_correction",1]]
    assert len(list((tmp_path/"protocol_errors").glob("*.json")))==1
    def failed(step,*args,**opts):
        calls.append(step)
        raise Blocked("API_RECONCILIATION_REQUIRED","Unknown billing")
    runner.ask=failed
    with pytest.raises(Blocked):
        exchange(runner,["review"],"text\n{}",document)
    assert len(calls)==3
    with pytest.raises(ValueError):
        analyses('{"analyses":[],"summary":"ignored definition"}',[{"candidate_id":"x","definition_hash":"y"}])


def test_wrong_archive_receipt_refused(tmp_path,monkeypatch):
    from coalpha import archive
    monkeypatch.setattr(archive,"load",lambda *_: ({"origin":"MANUAL"},{"example":{}}))
    with pytest.raises(ValueError,match="search-generated"):
        archive.reviewed_parent(ROOT,tmp_path,None,None)


def test_matrix_and_account_failures_propagate_to_shell(monkeypatch):
    from coalpha import cli
    monkeypatch.setattr(cli,"run_matrix",lambda *a,**kw:{"test":{"status":"BLOCKED_MODEL"}})
    assert cli.main(["--root",str(ROOT),"reproduce","--profile","paper_reference","--run-id","blocked"])==2
    monkeypatch.setattr(cli,"evaluate",lambda *a,**kw:{"measured":{"account_status":"BLOCKED_DATA"}})
    assert cli.main(["--root",str(ROOT),"evaluate","--profile","paper_reference","--run-id","blocked"])==2
