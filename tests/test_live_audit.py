import importlib.util
from pathlib import Path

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
