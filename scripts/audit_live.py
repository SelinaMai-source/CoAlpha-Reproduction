"""Reconstruct sanitized candidate and transport counts from local, immutable receipts."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

from coalpha.state import digest, read


def fraction(n, d):
    return n / d if d else None


def root_slot(label):
    while label[-2:] == ["repair", 1]:
        label = label[:-2]
    return digest(label)


def classify(directory):
    """Count generation before and after correction, then local tests per root slot and version."""
    journal = [read(p) for p in sorted((directory / "trials").glob("*.json"))]
    batches = [read(p) for p in sorted((directory / "batches").glob("*.json"))]
    receipts = [read(p) for p in (directory / "requests").glob("*.json")]
    errors = {
        digest(r["step"]) for r in map(read, (directory / "protocol_errors").glob("*.json"))
    }
    versioned = [
        r for r in journal if "candidate" in r and isinstance(r.get("candidate"), dict)
    ]
    evaluated = [r for r in versioned if r.get("status") == "EVALUATED"]
    wanted = {
        digest(batch["label"] + [i])
        for batch in batches
        for i in range(batch["requested_count"])
    }
    submitted = {root_slot(r["trial"]) for r in versioned}
    local = {root_slot(r["trial"]) for r in versioned if "local_validation" in r}
    # A hard cap during approval may leave a request, but no final trial record.
    for receipt in receipts:
        step = receipt["step"]
        if step[-2:] == ["format_correction", 1]:
            step = step[:-2]
        if step[-1] in ("code_quality_agent", "judge_agent"):
            submitted.add(root_slot(step[:-1]))
            local.add(root_slot(step[:-1]))
        if step[-1] in ("code_repair_agent", "logic_improvement_agent"):
            submitted.add(root_slot(step[:-1]))
    if not submitted.issubset(wanted):
        raise ValueError("Missing generation receipt for a submitted proposal")
    counts = Counter(r["status"] for r in journal)
    first = sum(
        1
        for b in batches
        if b["bound_count"] == b["requested_count"] and digest(b["label"]) not in errors
    )
    bound = sum(b["bound_count"] for b in batches)
    duplicates = sum(counts[k] for k in ("DUPLICATE", "CORR_DUPLICATE", "HISTORICAL_DUPLICATE"))
    tested = [
        r for r in versioned if "local_validation" in r or r.get("phase") == "local_validation"
    ]
    bad_time = [
        r
        for r in tested
        if r.get("phase") == "local_validation"
        and any(
            w in str(r.get("reason"))
            for w in ("AssertionError", "Earlier outputs", "perturbation", "truncation")
        )
    ]
    good = sum("local_validation" in r for r in tested)
    reg = [
        {
            "attempt": r["factor_id"],
            "root_slot": root_slot(r["trial"]),
            "state": r["status"],
            "phase": r.get("phase", ""),
            "operation": r.get("operation", ""),
            "local_pass": "local_validation" in r,
            "definition": r.get("definition_hash", ""),
        }
        for r in journal
    ]
    seen = {r["attempt"] for r in reg}
    for key in sorted(wanted - seen):
        reg.append(
            {
                "attempt": key,
                "root_slot": key,
                "state": "INTERRUPTED",
                "phase": "in_progress",
                "operation": "unresolved",
                "local_pass": key in local,
                "definition": "",
            }
        )
    return {
        "batch_count": len(batches),
        "parsed_first_try": first,
        "first_parse_rate": fraction(first, len(batches)),
        "requested_slots": len(wanted),
        "bound_slots": bound,
        "final_parse_rate": fraction(bound, len(wanted)),
        "submitted_slots": len(submitted),
        "local_pass_slots": len(local),
        "slot_pass_rate": fraction(len(local), len(submitted)),
        "first_pass_slots": sum(
            r["factor_id"] in wanted and "local_validation" in r for r in versioned
        ),
        "attempted_versions": len(versioned),
        "checked_versions": len(tested),
        "valid_versions": good,
        "temporal_failures": len(bad_time),
        "temporal_pass_rate": fraction(good, good + len(bad_time)),
        "duplicate_versions": duplicates,
        "duplicate_rate": fraction(duplicates, len(versioned)),
        "qualified_reviews": len(evaluated),
        "states": dict(counts),
        "manifest_receipts": len(receipts),
        "verified_receipts": sum(
            r.get("model_requested") == r.get("model") and bool(r.get("response_id"))
            for r in receipts
        ),
    }, reg


def audit(root, run, panel=False, *, transport_log=None):
    if not run or Path(run).name != run or ".." in run:
        raise ValueError("Expected a run name")
    scope = "formal:" + ("panel" if panel else "gf_light") + ":" + run
    directory = root / ".local" / ("panel_runs" if panel else "runs/gf_light") / run
    data, registry = classify(directory)
    manifest = (
        read(directory / "run_manifest.json")
        if (directory / "run_manifest.json").is_file()
        else {}
    )
    if manifest.get("minimal_live_validation"):
        scope = manifest.get("validation_budget_scope", run)
    with sqlite3.connect(
        (root / ".local/billing.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        db.execute("BEGIN")
        raw = db.execute(
            "SELECT state,metadata,cost FROM requests WHERE json_extract(metadata,'$.validation_scope')=? ORDER BY id",
            (scope,),
        ).fetchall()
        if transport_log is not None:
            # No gateway IDs, hashes of requests, endpoint, request text, or absolute timestamps.
            ids = db.execute(
                "SELECT id FROM requests WHERE json_extract(metadata,'$.validation_scope')=? ORDER BY id",
                (scope,),
            ).fetchall()
            reconciled = set()
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reconciliation_audit'"
            ).fetchone():
                reconciled = {
                    item[0]
                    for item in db.execute(
                        "SELECT request_id FROM reconciliation_audit WHERE previous_state='unknown' AND new_state='failed'"
                    )
                }
            for number, ((idx,), (state, info, _)) in enumerate(zip(ids, raw, strict=True), 1):
                m = json.loads(info)
                transport_log.append(
                    {
                        "run": run,
                        "sequence": number,
                        "state": state,
                        "archived_unknown": idx in reconciled,
                        "http_status": m.get("http_status", ""),
                        "issue": m.get("transport_status", m.get("gateway_class", "")),
                        "seconds": round(m["elapsed_seconds"], 3)
                        if "elapsed_seconds" in m
                        else "",
                        "input_tokens": m.get("input_tokens", ""),
                        "output_tokens": m.get("output_tokens", ""),
                        "cache_hit_tokens": m.get("cached_input_tokens", ""),
                        "verified_identifier": bool(m.get("response_id") and m.get("model")),
                    }
                )
    meta = [json.loads(m) for _, m, _ in raw]
    prices = [x[2] for x in raw]
    status = read(directory / "status.json") if (directory / "status.json").is_file() else {}
    data.update(
        run=run,
        transports=len(raw),
        transport_states=dict(Counter(x[0] for x in raw)),
        request_seconds=round(sum(m.get("elapsed_seconds", 0) for m in meta), 3),
        input_tokens=sum(m.get("input_tokens", 0) for m in meta),
        output_tokens=sum(m.get("output_tokens", 0) for m in meta),
        models=dict(Counter(m["model"] for m in meta if m.get("model"))),
        ledger_cny=sum(prices) / 1e6 if prices and None not in prices else None,
        status=status.get("status", "NO_TERMINAL_RECEIPT"),
        final_pool=status["candidates"] if status.get("status") == "COMPLETE" else 0,
        checkpoint_count=status.get("candidates"),
        coverage=read(directory / "coverage.json")
        if (directory / "coverage.json").is_file()
        else {},
    )
    return data, [dict(run=run, **r) for r in registry]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", action="append", default=[])
    parser.add_argument("--panel", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, reg, transports = [], [], []
    if any(
        args.output.resolve().is_relative_to(Path.cwd().resolve() / name)
        for name in ("docs", "results", ".local/runs", ".local/data", ".local/panel_runs")
    ):
        parser.error("Write the report separately from evidence directories")
    for panel, group in enumerate((args.paper, args.panel)):
        for name in group:
            data, trials = audit(Path.cwd(), name, panel, transport_log=transports)
            rows.append(data)
            reg.extend(trials)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "live_metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    with (args.output / "multiple_testing_registry.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=[
                "run",
                "attempt",
                "root_slot",
                "state",
                "phase",
                "operation",
                "local_pass",
                "definition",
            ],
        )
        writer.writeheader()
        writer.writerows(reg)
    if transports:
        with (args.output / "transport_log.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(transports[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(transports)


if __name__ == "__main__":
    main()
