"""Reconstruct sanitized candidate and transport counts from local, immutable receipts."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from coalpha.contracts import definition_hash
from coalpha.state import digest, read


def fraction(n, d):
    return n / d if d else None


def root_slot(label):
    while label[-2:] == ["repair", 1]:
        label = label[:-2]
    return digest(label)


REVIEW = {"code_quality_agent", "judge_agent"}
REPAIR = {"code_repair_agent", "logic_improvement_agent"}
UNFINISHED = {"UNAVAILABLE", "PARSE_ERROR", "NOT_RETURNED", "UNRESOLVED"}


def _labels(records):
    """One logical operation per step. A formatting retry is not another formula."""
    result = {}
    for record in records:
        step = record["step"]
        if step[-2:] == ["format_correction", 1]:
            step = step[:-2]
        result[digest(step)] = step
    return result


def _declared(items):
    """Explicitly documented attempts only, never a projection of the full schedule."""
    declarations = {}
    for item in items:
        if not isinstance(item, dict) or not item.keys() <= {
            "run",
            "panel",
            "label",
            "requested_count",
            "state",
        }:
            raise ValueError("Invalid unfinished slot declaration")
        label, n = item.get("label"), item.get("requested_count")
        if (
            not isinstance(label, list)
            or not label
            or not all(type(x) in (str, int) for x in label)
            or label[-1] in REVIEW
            or (len(label) > 1 and label[-2] in ("rewrite", "feedback", "format_correction"))
            or type(n) is not int
            or not 1 <= n <= 4096
            or (label[-1] in REPAIR and n != 1)
            or not isinstance(item.get("state"), str)
            or item["state"] not in UNFINISHED
            or digest(label) in declarations
        ):
            raise ValueError("Invalid or repeated unfinished slot declaration")
        declarations[digest(label)] = item
    return declarations


def classify(directory, *, unfinished_slots=()):
    """Separate evidenced candidates from the wider register of attempted slots."""

    def records(name):
        return [read(p) for p in sorted((directory / name).glob("*.json"))]

    journal, batches, receipts = records("trials"), records("batches"), records("requests")
    unavailable, errors = records("unavailable"), records("protocol_errors")
    declared = _declared(unfinished_slots)
    observed = _labels([*receipts, *errors, *unavailable])
    events = observed | {key: d["label"] for key, d in declared.items()}
    # Unavailable receipts are preserved even after the associated charge was reconciled.
    absent = _labels(unavailable)
    malformed = _labels(errors)
    truncated = _labels([r for r in receipts if r.get("status") == "EMPTY_OR_TRUNCATED"])
    corrected = _labels([r for r in receipts if r["step"][-2:] == ["format_correction", 1]])
    terminal_parse = {
        digest(r["trial"][:-1]): r["status"] for r in journal if r["trial"][-1] == "parse"
    }

    def unresolved(key):
        if key in absent:
            return "UNAVAILABLE"
        if key in truncated or terminal_parse.get(key) == "INCOMPLETE_GENERATION":
            return "NOT_RETURNED"
        if key in malformed or terminal_parse.get(key) == "INVALID_RESPONSE":
            return "PARSE_ERROR"
        return declared[key]["state"] if key in declared else "UNRESOLVED"

    rows = {}
    started = set()
    batch_keys = set()
    generated = set()

    def register(trial, delivery="UNRESOLVED", definition="", source="batch"):
        key = digest(trial)
        if key not in rows:
            rows[key] = {
                "attempt": key,
                "root_slot": root_slot(trial),
                "version": trial.count("repair"),
                "state": "INTERRUPTED",
                "delivery": delivery,
                "phase": "in_progress",
                "operation": "repair" if "repair" in trial else "unresolved",
                "local_pass": False,
                "definition": definition,
                "source": source,
            }
        row = rows[key]
        if delivery == "BOUND" or row["delivery"] == "UNRESOLVED":
            row["delivery"] = delivery
        if definition:
            row["definition"] = definition
        return row

    first = 0
    for batch in [*batches, *(d for d in declared.values() if d["label"][-1] not in REPAIR)]:
        label, n = batch["label"], batch["requested_count"]
        key = digest(label)
        if key in batch_keys:
            raise ValueError("Duplicate or already receipted generation batch")
        batch_keys.add(key)
        generated.add(digest(label[:-2] if label[-2:-1] == ["batch"] else label))
        bound = batch.get("bound_count", 0)
        if type(n) is not int or type(bound) is not int or not 0 <= bound <= n:
            raise ValueError("Invalid generation count")
        first += int(bound == n and key not in malformed and key not in corrected)
        members = {
            m["candidate_id"]: m.get("definition_hash", "") for m in batch.get("members", [])
        }
        if members and (
            len(members) != bound
            or not members.keys() <= {digest(label + [i]) for i in range(n)}
        ):
            raise ValueError("Generation members conflict with requested slots")
        for i in range(n):
            trial = [*label, i]
            slot = digest(trial)
            state = "BOUND" if bound == n or slot in members else unresolved(key)
            register(
                trial, state, members.get(slot, ""), "declared" if key in declared else "batch"
            )

    wanted = set(rows)
    versioned = [r for r in journal if isinstance(r.get("candidate"), dict)]
    evaluated = [r for r in versioned if r.get("status") == "EVALUATED"]
    # Parse errors and rewrites describe a single request. They do not add candidate slots.
    for r in journal:
        trial = r["trial"]
        if trial[-1] == "parse" or trial[-2:-1] == ["rewrite"]:
            continue
        if digest(trial) != r["factor_id"]:
            raise ValueError("Trial identity mismatch")
        received = isinstance(r.get("candidate"), dict)
        if received:
            started.add(root_slot(trial))
        row = register(
            trial,
            "BOUND" if received else "NOT_RETURNED",
            r.get("definition_hash", ""),
            "repair",
        )
        row.update(
            state=r["status"],
            phase=r.get("phase", ""),
            operation=r.get("operation", row["operation"]),
            local_pass="local_validation" in r,
        )
        if r["status"] in ("REPAIR_PARENT", "REPAIR_FAILED"):
            proposal = r.get("repair_candidate")
            if isinstance(proposal, dict):
                register(trial + ["repair", 1], "BOUND", definition_hash(proposal), "repair")
            else:
                register(trial + ["repair", 1], source="repair")

    # A child can reach local validation or repair without ever reaching record().
    # A repair request proves its parent existed, not that a replacement came back.
    missing_steps, missing_guides = set(terminal_parse) - batch_keys, set()
    for key, step in events.items():
        if step[-1] in REVIEW | REPAIR:
            trial = step[:-1]
            if key not in declared or key in observed:
                started.add(root_slot(trial))
                parent = register(trial, "BOUND", source="repair")
                if step[-1] in REVIEW:
                    parent["local_pass"] = True
            if step[-1] in REPAIR:
                child = register(
                    trial + ["repair", 1],
                    unresolved(key),
                    source="declared" if key in declared else "repair",
                )
                if key in declared and child["delivery"] == "BOUND":
                    raise ValueError("Declared repair already has a candidate")
        elif step[-2:-1] == ["rewrite"]:
            if digest(step[:-2]) not in generated:
                missing_guides.add(digest(step[:-2]))
        elif step[-2:-1] != ["feedback"] and key not in batch_keys:
            missing_steps.add(key)
    for gate in records("gates"):
        trial = gate["trial"]
        started.add(root_slot(trial))
        register(trial, "BOUND", gate.get("definition_hash", ""), "repair")["local_pass"] = True
    for evidence in records("reviews"):
        key = evidence.get("candidate_id")
        if key in rows:
            rows[key].update(delivery="BOUND", local_pass=True)
            started.add(rows[key]["root_slot"])
    if any(r["root_slot"] not in wanted for r in rows.values()):
        raise ValueError("Missing generation receipt for a submitted proposal")
    reg = list(rows.values())
    # Keep interrupted placeholders last, including children known by their parent only.
    reg.sort(key=lambda r: (r["state"] == "INTERRUPTED", r["attempt"]))
    for row in reg:
        if row["delivery"] != "BOUND" and row["state"] == "INTERRUPTED":
            row["state"] = row["delivery"]
            row["phase"] = "repair" if row["version"] else "generation"
    counts = Counter(r["status"] for r in journal)
    slot_delivery = Counter(r["delivery"] for r in reg if not r["version"])
    repair_delivery = Counter(r["delivery"] for r in reg if r["version"])
    bound = sum(b["bound_count"] for b in batches)
    if slot_delivery["BOUND"] > bound:
        raise ValueError("Bound count conflicts with observed candidates")
    local = {r["root_slot"] for r in reg if r["local_pass"]}
    good = sum(r["local_pass"] for r in reg)
    duplicates = sum(counts[k] for k in ("DUPLICATE", "CORR_DUPLICATE", "HISTORICAL_DUPLICATE"))
    failed = [
        r
        for r in versioned
        if r.get("phase") == "local_validation" and "local_validation" not in r
    ]
    temporal = sum(
        any(
            w in str(r.get("reason"))
            for w in ("AssertionError", "Earlier outputs", "perturbation", "truncation")
        )
        for r in failed
    )
    candidates = bound + repair_delivery["BOUND"]
    return {
        "batch_count": len(batch_keys),
        "batch_receipts": len(batches),
        "declared_unfinished_slots": sum(d["requested_count"] for d in declared.values()),
        "unmapped_generation_steps": len(missing_steps),
        "unmapped_rewrites": len(missing_guides),
        "unattributed_bound_slots": bound - slot_delivery["BOUND"],
        "registry_complete": not (
            missing_steps or missing_guides or bound != slot_delivery["BOUND"]
        ),
        "parsed_first_try": first,
        "first_parse_rate": fraction(first, len(batch_keys)),
        "requested_slots": len(wanted),
        "bound_slots": bound,
        "slot_delivery": dict(slot_delivery),
        "protocol_errors": len(errors),
        "unavailable_requests": len(unavailable),
        "format_corrections": len(corrected),
        "final_parse_rate": fraction(bound, len(wanted)),
        "submitted_slots": len(started),
        "local_pass_slots": len(local),
        "slot_pass_rate": fraction(len(local), len(started)),
        "first_pass_slots": sum(not r["version"] and r["local_pass"] for r in reg),
        "attempted_versions": candidates,
        "journal_versions": len(versioned),
        "repair_attempts": sum(repair_delivery.values()),
        "repair_versions": repair_delivery["BOUND"],
        "repair_delivery": dict(repair_delivery),
        "dsr_attempts": len(reg),
        "checked_versions": good + len(failed),
        "valid_versions": good,
        "temporal_failures": temporal,
        "temporal_pass_rate": fraction(good, good + temporal),
        "duplicate_versions": duplicates,
        "duplicate_rate": fraction(duplicates, candidates),
        "qualified_reviews": len(evaluated),
        "states": dict(counts),
        "manifest_receipts": len(receipts),
        "verified_receipts": sum(
            r.get("model_requested") == r.get("model") and bool(r.get("response_id"))
            for r in receipts
        ),
    }, reg


def audit(root, run, panel=False, *, transport_log=None, unfinished_slots=()):
    if not run or Path(run).name != run or ".." in run:
        raise ValueError("Expected a run name")
    scope = "formal:" + ("panel" if panel else "gf_light") + ":" + run
    directory = root / ".local" / ("panel_runs" if panel else "runs/gf_light") / run
    data, registry = classify(directory, unfinished_slots=unfinished_slots)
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
    if not registry and (raw or (status and status.get("status") != "NO_FINAL_ELITE")):
        # A verified rejection of the initial guide happens before any slot request.
        # Other transport-only stops cannot establish the number of requested slots.
        config = (
            read(directory / "identity.json")["config"]
            if (directory / "identity.json").is_file()
            else {}
        )
        guide_only = (
            status.get("status") == "BLOCKED_MODEL"
            and len(raw) == 1
            and raw[0][0] == "failed"
            and meta[0].get("http_status") == 404
            and config.get("diversified") is True
            and not panel
            and not data["manifest_receipts"]
        )
        data["pre_generation_rejection"] = guide_only
        data["registry_complete"] = guide_only
    return data, [dict(run=run, **r) for r in registry]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", action="append", default=[])
    parser.add_argument("--panel", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--unfinished-slots",
        type=Path,
        help=(
            'JSON array of explicit unfinished attempts, e.g. [{"run":"example","panel":false,'
            '"label":["initial","stability"],"requested_count":3,"state":"NOT_RETURNED"}]. '
            "Use a repair-agent step label for a single missing repair. No candidate is inferred."
        ),
    )
    args = parser.parse_args(argv)
    requested = [
        (bool(panel), name)
        for panel, group in enumerate((args.paper, args.panel))
        for name in group
    ]
    if len(set(requested)) != len(requested):
        parser.error("Repeated run would double-count attempts")
    declarations = defaultdict(list)
    if args.unfinished_slots:
        items = read(args.unfinished_slots)
        if not isinstance(items, list):
            parser.error("Expected a JSON array of unfinished attempts")
        for item in items:
            if (
                not isinstance(item, dict)
                or type(item.get("panel", False)) is not bool
                or not isinstance(item.get("run"), str)
                or (item.get("panel", False), item["run"]) not in requested
                or not item.keys() <= {"run", "panel", "label", "requested_count", "state"}
            ):
                parser.error(
                    "Every unfinished attempt must refer to one explicitly audited run"
                )
            declarations[(item.get("panel", False), item["run"])].append(item)
    rows, reg, transports = [], [], []
    if any(
        args.output.resolve().is_relative_to(Path.cwd().resolve() / name)
        for name in ("docs", "results", ".local/runs", ".local/data", ".local/panel_runs")
    ):
        parser.error("Write the report separately from evidence directories")
    for panel, name in requested:
        data, trials = audit(
            Path.cwd(),
            name,
            panel,
            transport_log=transports,
            unfinished_slots=declarations[(panel, name)],
        )
        rows.append(data)
        reg.extend(trials)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "live_metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    summary = {
        "rule": "One per requested generation slot plus one per logical repair attempt, including failures. Exclude formatting, rewrites, reviews and transport retries.",
        "registry_complete": all(r["registry_complete"] for r in rows),
        "dsr_attempts": len(reg),
        "requested_slots": sum(r["requested_slots"] for r in rows),
        "repair_attempts": sum(r["repair_attempts"] for r in rows),
        "candidate_versions": sum(r["attempted_versions"] for r in rows),
        "unfinished_metadata_digest": digest(items) if args.unfinished_slots else None,
    }
    (args.output / "registry_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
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
                "version",
                "delivery",
                "source",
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
