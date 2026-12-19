"""Specific regressions from the whole-paper audit."""
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coalpha import contracts
from coalpha.data import MEMBER_SCOPE, OHLCV, paper_panel
from coalpha.factor import Factor, Sandbox
from coalpha.fitness import metrics
from coalpha.paper import account_metrics
from coalpha.prompts import AGENTS, STYLES, Prompts
from coalpha.snapshot import prefix_identity, provider_identity, require_prefix
from coalpha.state import Blocked, Ledger, read, write

from test_review_and_cycles import FakeClient, make_search

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def panel_inputs():
    days = pd.bdate_range("2020-01-01", periods=110)
    rows = []
    for name, step, base in (("A", 1, 10), ("B",3,200), ("C",2,55)):
        for i, day in enumerate(days):
            member = name == "A" or (name == "B" and 32 <= i < 78) or name == "C"
            rows.append({"date": day, "instrument_id": name, "member": member, "paused": i==2,
                         "quote_missing": False, **dict.fromkeys(OHLCV, float(base+step*i))})
    return pd.DataFrame(rows), days


def sandbox():
    runner = Sandbox(ROOT)
    try:
        runner.probe()
    except Blocked:
        pytest.skip("Isolated runtime unavailable")
    return runner


def test_recursive_and_finite_window(panel_inputs):
    bars, days = panel_inputs
    inputs = paper_panel(bars,days,10).features(scoped=True)
    runner = sandbox()
    factor = Factor("def f(df):\n    return df.close.ewm(span=15,adjust=False).mean()", "test",
                    ("close",),15,dependency="recursive",warmup=15,initialization="fixed_origin",stock_scope="instrument")
    values,_ = runner.validate_values(factor,inputs,enforce_window=True)
    assert values.query("instrument_id=='A'").value.notna().sum()==95
    with pytest.raises(ValueError,match="Recursive operator"):
        replace(factor,dependency="finite").validate(("close",))
    with pytest.raises(ValueError,match="Actual dependency"):
        runner.validate_values(replace(factor,code="def f(df):\n    return df.close.shift(5)",window=2,
                                       dependency="finite"),inputs,enforce_window=True)
    with pytest.raises(ValueError):
        replace(factor,code="def f(df):\n    return df.close.shift(-1)").validate(("close",))


def test_member_prefix_and_stock_history(panel_inputs):
    bars, days = panel_inputs
    data=paper_panel(bars,days,10)
    inputs=data.features(scoped=True)
    factor=Factor("def f(df):\n    return df.close-cs_mean(df.close)", "test",("close",),1,
                  dependency="finite",stock_scope="member_panel")
    runner=sandbox()
    values,_=runner.validate_values(factor,inputs,enforce_window=True)
    first=days[32]
    last=days[78]
    series=values.set_index(["date","instrument_id"]).value
    assert series.at[days[31],"A"] == 41-(41+117)/2
    assert series.at[first,"A"] == 42-(42+296+119)/3
    assert series.at[last,"A"] == 88-(88+211)/2
    assert np.isnan(series.at[last,"B"])
    stock=replace(factor,code="def f(df):\n    return df.close.shift(1)",window=2,stock_scope="instrument")
    assert runner.compute(stock,inputs).set_index(["date","instrument_id"]).value.at[first,"B"] == 293
    pd.testing.assert_frame_equal(data.features(first,scoped=True),inputs[inputs.date.le(first)].reset_index(drop=True))
    with pytest.raises(ValueError,match="Use cs_"):
        replace(factor,code="def f(df):\n    return df.close-np.nanmean(df.close)").validate(("close",))


def test_repair_mechanism_rechecks_both_roles_and_rejects_stale_hash(tmp_path):
    class RepairClient(FakeClient):
        def chat(self, system, prompt, request, **kwargs):
            schema=json.loads(prompt.splitlines()[-1])["required_response"]
            step=request[-1][-1]
            self.calls.append(step)
            if step == "logic_improvement_agent":
                payload=schema | {"replacement": proposal | {"mechanism":"correct close observable rationale"}}
            else:
                verdict="FLAG" if step=="judge_agent" and "correct close observable rationale" not in prompt else "PASS"
                payload={"reviews":[dict(row,verdict=verdict) for row in schema["reviews"]]}
            return {"text":json.dumps(payload),"complete":True}, {"model":"fixture","response_id":str(len(self.calls))}
    proposal={"code":"def f(df):\n    return df.close", "fields":["close"],"window":1,"mechanism":"incorrect","expected_sign":1}
    client=RepairClient()
    runner=make_search(tmp_path,2,client)
    row=runner.check(["origin"],proposal,"creative",(),"initial",{})
    history=runner.all_trials()
    assert row["review_status"]=="REVIEW_PASSED"
    parent=next(x for x in history if x["status"]=="REPAIR_PARENT")
    assert row["ast_hash"]==parent["ast_hash"] and row["definition_hash"]!=parent["definition_hash"]
    assert client.calls.count("judge_agent")==client.calls.count("code_quality_agent")==2
    bound=contracts.identity("id",row["code"],runner.task_spec,row)
    stale=contracts.review_schema(runner.task_spec,[bound])
    local=stale["reviews"][0]
    assert local.pop("slot_index")==0
    local.update(bound, definition_hash=parent["definition_hash"], verdict="PASS")
    with pytest.raises(ValueError):
        contracts.reviews(json.dumps(stale),runner.task_spec,[bound])
    assert runner.check(["other"],proposal,"creative",(),"initial",{})["status"]=="DUPLICATE"


def test_prompt_coverage_and_feedback_samples(tmp_path):
    prompts=Prompts(ROOT,OHLCV,10)
    for _, agent in AGENTS:
        for style in STYLES:
            guide=prompts.guide(agent,style)
            rendered=prompts.generate(agent,1,guide=guide)
            assert style in guide and "stock_scope=instrument or member_panel" in rendered
            assert "instrument_id" in rendered and "{forecast_horizon}" not in rendered
    for role in ("code_quality_agent","code_repair_agent","judge_agent","logic_improvement_agent"):
        message=prompts.quality(role,"def f(df):\n    return df.close",definition={"mechanism":"defined"})
        assert "date, ticker" not in message and '"mechanism": "defined"' in message
    runner=make_search(tmp_path,2,FakeClient())
    common={"code":"def f(df):\n    return df.close","mechanism":"test",
            "definition_hash":"definition","original":{"ic":.1},"score":{"ic":.1}}
    evidence=[common | {"factor_id":str(i),"status":"EVALUATED","fitness_class":"rejected"} for i in range(4)]
    evidence += [common | {"factor_id":str(i),"status":"REJECTED"} for i in range(4,9)]
    _, result=runner.feedback(["gen"],evidence)
    # Only compact indices reach downstream prompts, original evidence stays on disk.
    report=json.loads(result)
    assert [x["slot_index"] for x in report["ineffective"]["evidence"]]==[0,1]
    report={r["sample_type"]:r for r in (json.loads(f.read_text()) for f in (runner.out/"feedback").glob("*.json"))}
    assert [x["candidate_id"] for x in report["ineffective"]["evidence"]]==["2","3"]
    assert [x["candidate_id"] for x in report["technical"]["evidence"]]==["4","5"]


def test_underfilled_single_parent_and_persisted_request_cap(tmp_path):
    runner=make_search(tmp_path/"search",1,FakeClient(),initial=1,initial_agents=1,generations=1,adaptive=False)
    runner.execute("ENGINEERING_TEST")
    receipt=read(runner.out/"generations/creative-01.json")
    assert (receipt["eligible_parent_count"],receipt["planned_evolution_slots"],receipt["realized_evolution_children"])==(1,6,1)
    assert receipt["fill_status"]=="UNDERFILLED" and receipt["crossover_intermediate_count"]==0
    ledger=Ledger(tmp_path/"billing.sqlite3",{"total":1000,"paper":1000})
    row,_,_=ledger.start("paper","one",0,1,validation_scope="experiment",attempt_limit=1)
    ledger.finish(row,"done",0,{"ok":True})
    again=Ledger(tmp_path/"billing.sqlite3",{"total":1000,"paper":1000})
    assert again.start("paper","one",0,1,validation_scope="experiment",attempt_limit=1)[0] is None
    with pytest.raises(Blocked,match="FORMAL_REQUEST_LIMIT"):
        again.start("paper","fresh",0,1,validation_scope="experiment",attempt_limit=1)


def test_data_and_provider_prefix(panel_inputs,tmp_path):
    bars, days = panel_inputs
    cutoff=days[70]
    before=prefix_identity(bars.loc[bars.date.le(cutoff)],days[:71],cutoff)
    require_prefix(bars,days,before)
    for column in ("close","member"):
        changed=bars.copy()
        changed.loc[0,column]=not changed.loc[0,column] if column=="member" else 999.
        with pytest.raises(Blocked,match="BLOCKED_DATA_IDENTITY"):
            require_prefix(changed,days,before)
    with pytest.raises(Blocked,match="BLOCKED_DATA_IDENTITY"):
        require_prefix(bars,days[1:],before)
    folder=tmp_path/"provider"
    for sub in ("calendars","instruments","features/a","features/index"):
        (folder/sub).mkdir(parents=True)
    day_file=folder/"calendars/day.txt"
    member_file=folder/"instruments/universe.txt"
    px_file=folder/"features/a/open.day.bin"
    benchmark_file=folder/"features/index/close.day.bin"
    day_file.write_text("2020-01-01\n2020-01-02\n")
    member_file.write_text("A 2020-01-01 2020-01-02\n")
    for feature,data in ((px_file,[0,10,11]),(benchmark_file,[0,999,1000])):
        np.asarray(data,dtype="<f4").tofile(feature)
    identity=provider_identity(folder,"universe","INDEX","2020-01-02")
    day_file.write_text("2020-01-01\n2020-01-02\n2020-01-03\n")
    member_file.write_text("A 2020-01-01 2020-01-03\n")
    np.asarray([0,10,11,12],dtype="<f4").tofile(px_file)
    assert identity==provider_identity(folder,"universe","INDEX","2020-01-02")
    np.asarray([0,999,1001],dtype="<f4").tofile(benchmark_file)
    assert identity!=provider_identity(folder,"universe","INDEX","2020-01-02")


def test_numeric_fitness_timing_and_account_metrics(panel_inputs):
    dates=pd.to_datetime(["2020-01-01"]*3+["2020-01-02"]*3)
    output=metrics(pd.DataFrame({"date": dates,"value":[1,2,3,1,2,3],"target":[1,2,3,3,2,1]}))
    assert output["ic"]==output["rank_ic"]==output["icir"]==0.
    assert output["valid_dates"]==2 and output["mi"] is None
    returns=pd.DataFrame({"return":[.03,-.01],"bench":[.01,-.02],"cost":[.001,.002]})
    actual=account_metrics(returns)
    net=np.array([.019,.008])
    assert actual["aer"]==pytest.approx(net.mean()*252)
    assert actual["ir"]==pytest.approx(net.mean()/net.std(ddof=1)*np.sqrt(252))
    bars,days=panel_inputs
    data=paper_panel(bars,days,10)
    first=data.labels.iloc[0]
    assert first.target==pytest.approx(21/11-1)
    assert first.matured_at==days[11]+pd.Timedelta(hours=9,minutes=30)
    assert data.known(days[0],days[0],asof=first.matured_at).empty


def test_export_isolated_current_and_historical_status(tmp_path):
    spec=spec_from_file_location("export_results",ROOT/"scripts/export_results.py")
    export=module_from_spec(spec)
    spec.loader.exec_module(export)
    (tmp_path/"docs").mkdir()
    (tmp_path/"docs/reproduction_matrix.csv").write_bytes((ROOT/"docs/reproduction_matrix.csv").read_bytes())
    (tmp_path/"results").mkdir()
    historical=tmp_path/"results/experiment_status.csv"
    historical.write_text("kind,experiment_id,table,status\ncomparator,T1-01,1,COMPLETE\n")
    old=historical.read_bytes()
    runs=tmp_path/".local/runs/deepseek_reproduction"
    write(runs/"new-matrix/identity.json",{"parent_run_id":"prior"})
    for exp in ("T1-01","T1-22"):
        write(runs/f"new-{exp}/matrix_status.json",{"status":"COMPLETE",
              "actual":{"classification":"PROJECT_EXTENSION","measured":{"ic":.1}}})
    export.export(tmp_path,tmp_path/"results",tmp_path/"report.md","new","prior")
    assert historical.read_bytes()==old
    statuses=read(tmp_path/"results/whole_paper_status.json")["profiles"]["deepseek_reproduction"]
    assert statuses["comparator"]["COMPLETE"]==statuses["main"]["COMPLETE"]==1
    assert "--run-id new --parent-run-id prior" in (tmp_path/"report.md").read_text()
    assert len(export.collect(tmp_path,"new","prior"))==138


@pytest.mark.parametrize(("child_count","feedback_status","expected"),[
    (0,"VERIFIED_MODEL_ANALYSIS","NO_QUALIFIED_CHILD"),
    (1,"FORMAT_FALLBACK","FEEDBACK_NOT_VERIFIED"),
    (1,"VERIFIED_MODEL_ANALYSIS",None),
])
def test_live_closure_requires_child_and_bound_feedback(tmp_path,monkeypatch,child_count,feedback_status,expected):
    from types import SimpleNamespace
    from coalpha import validation
    from coalpha.state import digest

    ledger=SimpleNamespace(uncertainty=lambda:{},scope_summary=lambda _:{"transport_attempts":7})
    client=SimpleNamespace(ledger=ledger,config=SimpleNamespace(model="fixture",endpoint="fixture",pricing=(1,0,2)))
    monkeypatch.setattr(validation,"settings",lambda *args,**kwargs:client)
    out=tmp_path/".local/runs/deepseek_reproduction/demo"
    write(out/"generations/creative-01.json",{"source_parents":["parent"],"realized_evolution_children":child_count})
    feedback=digest([["creative",1,"generation",1],"effective"])
    write(out/"feedback"/f"{feedback}.json",{"status":feedback_status})
    monkeypatch.setattr(validation,"search_paper",lambda *args,**kwargs:(["parent"],"COMPLETE"))
    def evaluate(*args,**kwargs):
        assert expected is None
        return {"measured":{},"score_sha256":"test-evidence"}
    monkeypatch.setattr(validation,"evaluate",evaluate)
    actual=validation.live_validate(tmp_path,"demo","CSI300",10)
    assert actual.get("blocker")==expected and actual["transport_attempts"]==7
    assert (actual["status"]=="MINIMAL_LIVE_VALIDATION_COMPLETE")== (expected is None)


def test_official_artifact_requires_pinned_source_and_mature_folds(panel_inputs,tmp_path):
    from coalpha.comparators import load_official_scores
    from coalpha.state import file_hash

    bars, days=panel_inputs
    panel=paper_panel(bars,days,10)
    provider=tmp_path/"qlib"
    for key in ("instruments","calendars","features/a","features/benchmark"):
        (provider/key).mkdir(parents=True)
    dates=[str(d.date()) for d in days]
    (provider/"calendars/day.txt").write_text("\n".join(dates)+"\n")
    (provider/"instruments/universe.txt").write_text(f"A {dates[0]} {dates[-1]}\n")
    for feature in ("a/open.day.bin","benchmark/close.day.bin"):
        np.asarray([0.]+[100.]*len(days),dtype="<f4").tofile(provider/"features"/feature)
    proof=provider_identity(provider,"universe","BENCHMARK",dates[-1])
    manifest={"bars_sha256":"frozen-dataset","provider_identity":proof,"provider":str(provider)}
    spec={"test":[dates[-5],dates[-1]],"universe":"universe","benchmark":"BENCHMARK"}
    pinned={"pinned_commit":"frozen-source","limitation":"fixture missing output"}
    out=tmp_path/".local/official-comparators/AlphaAgent/CSI300/10"
    with pytest.raises(Blocked,match="BLOCKED_EXTERNAL"):
        load_official_scores(tmp_path,pinned,"AlphaAgent","CSI300",10,manifest,spec,panel)
    out.mkdir(parents=True)
    preds=out/"predictions.parquet"
    pd.DataFrame({"date":[days[-3]],"instrument_id":["A"],"score":[.125]}).to_parquet(preds,index=False)
    valid={"upstream_commit":"frozen-source","dataset":"CSI300","horizon":10,"dataset_sha256":"frozen-dataset",
           "provider_identity":proof,"prediction_sha256":file_hash(preds),"profile":"OFFICIAL_METHOD_OUTPUT",
           "workflow":"controlled fixture","folds":[{"last_mature_label":dates[-6],"first_prediction":dates[-5]}]}
    header=out/"receipt.json"
    write(header,valid)
    scores,receipt=load_official_scores(tmp_path,pinned,"AlphaAgent","CSI300",10,manifest,spec,panel)
    assert scores.score.tolist()==[.125] and receipt==valid
    write(header,valid | {"upstream_commit":"wrong"})
    with pytest.raises(Blocked,match="BLOCKED_DATA_IDENTITY"):
        load_official_scores(tmp_path,pinned,"AlphaAgent","CSI300",10,manifest,spec,panel)
    write(header,valid | {"folds":[{"last_mature_label":dates[-4],"first_prediction":dates[-5]}]})
    with pytest.raises(Blocked,match="BLOCKED_DATA_IDENTITY"):
        load_official_scores(tmp_path,pinned,"AlphaAgent","CSI300",10,manifest,spec,panel)


def test_unlimited_live_separates_old_unknown_and_protects_same_key(tmp_path):
    path=tmp_path/"billing.sqlite3"
    limits={"paper":1,"total":1}
    ledger=Ledger(path,limits,unlimited=True)
    old,_,_=ledger.start("paper","old",0,1)
    ledger.finish(old,"unknown",None)
    assert ledger.blocking_requests("new")=={} and ledger.uncertainty()=={"unknown":1}
    with pytest.raises(Blocked):
        ledger.start("paper","old",0,1,validation_scope="new",require_reconciled=True)
    with pytest.raises(Blocked):
        ledger.start("paper","another",0,1,validation_scope="formal:paper:x",require_reconciled=True)
    assert Ledger(path,limits).blocking_requests("new")=={"unknown":1}
    first,_,_=ledger.start("paper","new",0,1,validation_scope="new",require_reconciled=True)
    ledger.finish(first,"unknown",None)
    assert ledger.blocking_requests("new")=={"unknown":1}
    with pytest.raises(Blocked):
        ledger.start("paper","later",0,1,validation_scope="new",require_reconciled=True)


def test_live_descendant_shares_attempt_limit(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from coalpha import validation
    ledger=SimpleNamespace(uncertainty=lambda:{},scope_summary=lambda name:{"scope":name,"transport_attempts":15})
    client=SimpleNamespace(ledger=ledger,config=SimpleNamespace(model="fixture",endpoint="fixture",pricing=(1,0,2)))
    monkeypatch.setattr(validation,"settings",lambda *args,**kwargs:client)
    write(tmp_path/".local/runs/deepseek_reproduction/previous/live_validation.json",
          {"classification":"MINIMAL_LIVE_VALIDATION","budget_scope":"first"})
    def stop(*args,**kwargs):
        assert args[5]["validation_budget_scope"]=="first"
        return [],"NO_QUALIFIED_PARENT"
    monkeypatch.setattr(validation,"search_paper",stop)
    assert validation.live_validate(tmp_path,"next","CSI300",1,"previous")["scope"]=="first"


def test_repair_prompt_has_no_generation_envelope():
    from coalpha.prompts import Prompts
    from coalpha.paper import OHLCV
    p=Prompts(Path(__file__).resolve().parents[1],OHLCV,10,"")
    for role in ("logic_improvement_agent","code_repair_agent"):
        prompt=p.quality(role,"def factor(df): return df['close']","bad mechanism")
        assert "one replacement object" in prompt and "two top-level JSON keys" not in prompt
