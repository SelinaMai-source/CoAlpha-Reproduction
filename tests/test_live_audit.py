import csv
import importlib.util
import json
from pathlib import Path

import pytest
from coalpha.state import Ledger, digest, write

spec = importlib.util.spec_from_file_location(
    "audit_live", Path(__file__).parents[1] / "scripts/audit_live.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_slot_versions_budget_and_first_attempts(tmp_path):
    run = "bounded"
    out = tmp_path / ".local/runs/gf_light" / run
    ledger = Ledger(tmp_path / ".local/billing.sqlite3", {"paper": 100, "total": 100})
    row, *_ = ledger.start("paper", "first", 1, 2, validation_scope=run)
    ledger.finish(row, "done", None, input_tokens=25, output_tokens=3)
    write(out / "run_manifest.json", {"minimal_live_validation": True})
    label = ["batch"]
    write(out / "batches/a.json", {"label": label, "requested_count": 3, "bound_count": 3})
    write(out / "protocol_errors/0.json", {"step": label})

    def item(trial, **kw):
        key = digest(trial)
        write(out / f"trials/{key}.json", dict(factor_id=key, trial=trial, candidate={}, **kw))

    item(
        label + [0],
        phase="local_validation",
        status="REPAIR_PARENT",
        reason="AssertionError: future",
    )
    item(label + [0, "repair", 1], status="EVALUATED", local_validation={"rows": 1})
    item(label + [1], status="CORR_DUPLICATE", local_validation={"rows": 1})
    data, reg = mod.audit(tmp_path, run)
    assert data["temporal_failures"] == 1 and data["slot_pass_rate"] == 1
    assert (
        data["requested_slots"] == 3
        and data["submitted_slots"] == 2
        and data["valid_versions"] == 2
    )
    assert len(reg) == 4 and reg[-1]["state"] == "INTERRUPTED"
    assert data["first_parse_rate"] == 0 and data["final_parse_rate"] == 1
    assert data["transports"] == 1 and data["input_tokens"] == 25 and data["ledger_cny"] is None


def test_empty_session_has_no_rate(tmp_path):
    out, _ = mod.classify(tmp_path)
    assert out["first_parse_rate"] is None and out["temporal_pass_rate"] is None


def test_archived_charges_and_partial_pool_are_not_new_factors(tmp_path):
    run = "case"
    db = tmp_path / ".local/billing.sqlite3"
    ledger = Ledger(db, {"paper": 100, "total": 100})
    row, *_ = ledger.start("paper", "private-key", 1, 2, validation_scope="formal:panel:" + run)
    ledger.finish(
        row, "unknown", None, transport_status="API_RECEIPT_INVALID", response_id="private-id"
    )
    with ledger.transaction() as conn:
        conn.execute("UPDATE requests SET metadata=json_set(metadata,'$.finished_at',0)")
    Ledger.reconcile_file(db, 30, mark="failed")
    write(
        tmp_path / ".local/panel_runs/case/status.json",
        {"status": "FORMAL_REQUEST_LIMIT", "candidates": 2},
    )
    transports = []
    data, _ = mod.audit(tmp_path, run, True, transport_log=transports)
    assert data["checkpoint_count"] == 2 and data["final_pool"] == 0
    assert len(transports) == 1 and transports[0]["archived_unknown"]
    assert transports[0]["issue"] == "API_RECEIPT_INVALID"
    assert "private-" not in str(transports)


def test_missing_batch_needs_a_declared_count_and_cannot_invent_candidates(tmp_path):
    label = ["initial", "stability"]
    write(tmp_path / "requests/guide.json", {"step": [*label, "rewrite", "alternate"]})
    data, rows = mod.classify(tmp_path)
    assert data["unmapped_rewrites"] == 1 and not data["registry_complete"] and not rows
    metadata = {"label": label, "requested_count": 3, "state": "NOT_RETURNED"}
    data, rows = mod.classify(tmp_path, unfinished_slots=[metadata])
    assert data["registry_complete"] and data["batch_count"] == 1 and not data["batch_receipts"]
    assert data["slot_delivery"] == {"NOT_RETURNED": 3}
    assert data["requested_slots"] == data["dsr_attempts"] == len(rows) == 3
    assert data["attempted_versions"] == data["submitted_slots"] == data["bound_slots"] == 0
    assert data["first_parse_rate"] == data["final_parse_rate"] == 0
    assert data["slot_pass_rate"] is None
    assert {r["attempt"] for r in rows} == {digest(label + [i]) for i in range(3)}
    assert all(r["source"] == "declared" and not r["definition"] for r in rows)
    for bad in [
        [metadata, metadata],
        [metadata | {"state": "BOUND"}],
        [metadata | {"bound_count": 1}],
        [metadata | {"requested_count": True}],
        [metadata | {"label": label + ["rewrite", "alternate"]}],
    ]:
        with pytest.raises(ValueError):
            mod.classify(tmp_path, unfinished_slots=bad)
    write(
        tmp_path / "batches/ok.json", {"label": label, "requested_count": 3, "bound_count": 3}
    )
    with pytest.raises(ValueError, match="already receipted"):
        mod.classify(tmp_path, unfinished_slots=[metadata])


def test_generation_failure_logs_do_not_create_extra_trials(tmp_path):
    for i, (status, n) in enumerate(
        [
            ("INVALID_RESPONSE", 2),
            ("INCOMPLETE_GENERATION", 3),
            ("INCOMPLETE_GENERATION", 1),
        ]
    ):
        label = ["initial", i]
        write(
            tmp_path / f"batches/{i}.json",
            {"label": label, "requested_count": n, "bound_count": 0},
        )
        write(tmp_path / f"trials/{i}.json", {"trial": label + ["parse"], "status": status})
    write(
        tmp_path / "trials/guide.json",
        {"trial": ["initial", 0, "rewrite", "alt"], "status": "REWRITE_FALLBACK"},
    )
    write(tmp_path / "unavailable/missing.json", {"step": ["initial", 1]})
    write(tmp_path / "protocol_errors/rejected.json", {"step": ["initial", 0]})
    write(
        tmp_path / "requests/truncated.json",
        {"step": ["initial", 2], "status": "EMPTY_OR_TRUNCATED"},
    )
    write(
        tmp_path / "requests/feedback.json", {"step": [["agent", 1], "feedback", "technical"]}
    )
    data, rows = mod.classify(tmp_path)
    assert data["slot_delivery"] == {"PARSE_ERROR": 2, "UNAVAILABLE": 3, "NOT_RETURNED": 1}
    assert data["protocol_errors"] == data["unavailable_requests"] == 1
    assert len(rows) == data["dsr_attempts"] == 6 and data["registry_complete"]
    assert not data["attempted_versions"] and not data["repair_attempts"]
    assert all(r["phase"] == "generation" and not r["local_pass"] for r in rows)


def test_repair_checkpoint_without_final_child_and_failed_second_repair(tmp_path):
    label = ["initial", "agent"]
    root = [*label, 0]
    child = [*root, "repair", 1]
    repair = [*root, "code_repair_agent"]
    write(tmp_path / "batches/a.json", {"label": label, "requested_count": 1, "bound_count": 1})
    write(tmp_path / "requests/repair.json", {"step": repair})
    write(tmp_path / "protocol_errors/repair.json", {"step": repair})
    write(tmp_path / "requests/correction.json", {"step": repair + ["format_correction", 1]})
    write(
        tmp_path / "trials/parent.json",
        {
            "trial": root,
            "factor_id": digest(root),
            "candidate": {},
            "status": "REPAIR_PARENT",
            "repair_candidate": {"code": "private-formula"},
            "phase": "local_validation",
        },
    )
    data, rows = mod.classify(tmp_path)
    assert data["dsr_attempts"] == data["attempted_versions"] == 2
    assert (
        data["journal_versions"] == data["format_corrections"] == data["repair_attempts"] == 1
    )
    assert rows[-1]["attempt"] == digest(child) and rows[-1]["state"] == "INTERRUPTED"
    assert rows[-1]["definition"] and "private-formula" not in str(rows)
    write(tmp_path / "requests/approval.json", {"step": [*child, "judge_agent"]})
    write(tmp_path / "unavailable/missing.json", {"step": [*child, "logic_improvement_agent"]})
    data, rows = mod.classify(tmp_path)
    assert data["attempted_versions"] == data["repair_attempts"] == 2
    assert data["dsr_attempts"] == len(rows) == 3
    assert data["repair_delivery"] == {"BOUND": 1, "UNAVAILABLE": 1}
    assert data["slot_pass_rate"] == 1 and not data["first_pass_slots"]
    assert {r["version"] for r in rows} == {0, 1, 2}
    assert {r["root_slot"] for r in rows} == {digest(root)}


def test_repair_parse_failure_and_missing_request_are_counted_once(tmp_path):
    label = ["initial", "agent"]
    write(tmp_path / "batches/a.json", {"label": label, "requested_count": 2, "bound_count": 2})
    trial = label + [0]
    write(
        tmp_path / "trials/failed.json",
        {
            "factor_id": digest(trial),
            "trial": trial,
            "status": "REPAIR_FAILED",
            "candidate": {},
        },
    )
    for i in range(2):
        step = [*trial, "code_repair_agent"] + (["format_correction", 1] if i else [])
        write(tmp_path / f"protocol_errors/{i}.json", {"step": step})
    missing = {
        "label": label + [1, "code_repair_agent"],
        "requested_count": 1,
        "state": "NOT_RETURNED",
    }
    data, rows = mod.classify(tmp_path, unfinished_slots=[missing])
    assert data["dsr_attempts"] == len(rows) == 4
    assert data["attempted_versions"] == 2 and data["journal_versions"] == 1
    assert data["repair_delivery"] == {"PARSE_ERROR": 1, "NOT_RETURNED": 1}
    assert not data["repair_versions"] and not data["valid_versions"]
    assert data["protocol_errors"] == 2 and data["registry_complete"]


def test_cli_totals_across_independent_runs_and_rejects_unmatched_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    ledger = Ledger(tmp_path / ".local/billing.sqlite3", {"paper": 100, "total": 100})
    row, *_ = ledger.start("paper", "missing", 1, 2, validation_scope="formal:gf_light:case")
    ledger.finish(row, "failed", None)
    paper = tmp_path / ".local/runs/gf_light/case"
    write(paper / "requests/rewrite.json", {"step": ["initial", "stability", "rewrite", "alt"]})
    write(paper / "status.json", {"status": "FORMAL_REQUEST_LIMIT", "candidates": 1})
    write(
        tmp_path / ".local/panel_runs/second/batches/a.json",
        {
            "label": ["initial", "agent"],
            "requested_count": 1,
            "bound_count": 1,
        },
    )
    write(
        tmp_path / ".local/panel_runs/second/unavailable/a.json",
        {
            "step": ["initial", "agent", 0, "code_repair_agent"],
        },
    )
    write(
        tmp_path / "declared.json",
        [
            {
                "run": "case",
                "label": ["initial", "stability"],
                "requested_count": 3,
                "state": "NOT_RETURNED",
            }
        ],
    )
    args = [
        "--paper",
        "case",
        "--panel",
        "second",
        "--output",
        "out",
        "--unfinished-slots",
        "declared.json",
    ]
    mod.main(args)
    summary = json.loads((tmp_path / "out/registry_summary.json").read_text())
    assert summary["registry_complete"] and summary["requested_slots"] == 4
    assert summary["dsr_attempts"] == 5 and summary["candidate_versions"] == 1
    with (tmp_path / "out/multiple_testing_registry.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and sum(r["delivery"] == "BOUND" for r in rows) == 1
    panel = json.loads((tmp_path / "out/live_metrics.json").read_text())
    assert panel[0]["final_pool"] == 0 and panel[0]["checkpoint_count"] == 1
    with pytest.raises(SystemExit):
        mod.main(args + ["--paper", "case"])
    with pytest.raises(SystemExit):
        mod.main(args[2:])


def test_pre_generation_rejection_requires_verified_initial_guide(tmp_path):
    d = tmp_path / ".local/runs/gf_light/rejected"
    ledger = Ledger(tmp_path / ".local/billing.sqlite3", {"paper": 100, "total": 100})
    row, *_ = ledger.start("paper", "first", 1, 2, validation_scope="formal:gf_light:rejected")
    ledger.finish(row, "failed", 0, http_status=404)
    write(d / "status.json", {"status": "BLOCKED_MODEL", "candidates": 0})
    assert not mod.audit(tmp_path, "rejected")[0]["registry_complete"]
    write(d / "identity.json", {"config": {"diversified": True}})
    audit, entries = mod.audit(tmp_path, "rejected")
    assert audit["registry_complete"] and audit["pre_generation_rejection"]
    assert not entries and audit["dsr_attempts"] == 0 and audit["transports"] == 1
