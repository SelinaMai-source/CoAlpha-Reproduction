"""Offline evidence checks, validation and three-column publication for this study."""

import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from coalpha.contracts import identity, source_hash
from coalpha.exchange import verify_saved
from coalpha.factor import Factor
from coalpha.fitness import daily_spearman
from coalpha.panel_mining import event_fitness
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import digest, file_hash, freeze, read
from studies.intraday_v2.evaluate import complete_slots
from studies.intraday_v2.mine import check_inputs
from .panel import FIELDS, KEYS, ROOT, WORK, require
from .__main__ import AGENTS, MODEL, PLAN, SCOPE, contract, engine, panel, task_for


def check_receipts():
    # Successful exchanges must point to the same provider response in a separate ledger.
    with sqlite3.connect(f"file:{WORK / 'billing.sqlite3'}?mode=ro", uri=True) as db:
        entries = db.execute("SELECT key,state,metadata,content FROM requests").fetchall()
    states = Counter()
    done = {}
    for key, state, meta, content in entries:
        info = json.loads(meta)
        require(info["validation_scope"] == SCOPE, "Unexpected accounting scope")
        states[state] += 1
        if state == "done":
            require(
                key not in done and info["model"] == MODEL and info["request_hash"] == key,
                "Provider receipt mismatch",
            )
            done[key] = (info["response_id"], source_hash(json.loads(content)["text"]))
    require(
        not (states["inflight"] or states["unknown"]) and len(entries) <= PLAN["attempts"],
        "Unresolved usage",
    )
    linked = set()
    for path in (WORK / "agents").glob("*/requests/*.json"):
        receipt = read(path)
        k = receipt["request_hash"]
        require(
            receipt["model"] == MODEL
            and k not in linked
            and done[k] == (receipt["response_id"], receipt["response_sha256"]),
            "Invalid request binding",
        )
        linked.add(k)
    require(linked == set(done) and linked, "Incomplete accounting")
    return dict(states)


def validate(path, row):
    trial = row["trial"]
    channel = trial[1]
    spec = Factor.from_dict(row, enforce_expected_sign=True)
    check_inputs(spec, units=FIELDS[channel])
    binding = identity(digest(trial), spec.code, task_for(channel), spec.registered())
    require(
        row["model"] == MODEL
        and all(row.get(k) == v for k, v in binding.items())
        and row["ast_hash"] == spec.ast_hash
        and row["review_status"] == "REVIEW_PASSED",
        "Unverified proposal",
    )
    for role in ("code_quality_agent", "judge_agent"):
        step = trial + [role]
        review = read(path.parents[1] / "reviews" / f"{digest(step)}.json")
        key = digest([trial[2], digest([contract(), trial[2]]), step])
        request = read(path.parents[1] / "requests" / f"{key}.json")
        require(
            review["verdict"] == "PASS"
            and review["semantics_match"]
            and all(review[k] == v for k, v in binding.items())
            and review["role"] == role
            and request["request_hash"] == review["request_hash"],
            "Unverified review",
        )
    return spec


def evaluate(panel, values, sign):
    """The declared orientation is never re-estimated from validation returns."""
    result = {"expected_sign": sign, "reason": "eligible"}
    for split in ["train", "validation"]:
        mask = panel.date.between(*PLAN[split]) & panel.tradable & panel.target.notna()
        coverage = float(values.loc[mask, "value"].notna().mean())
        try:
            stats = event_fitness(
                values.loc[mask],
                panel.loc[mask, KEYS + ["target"]],
                PLAN["top_k"],
                direction=sign,
                expected_sign=sign,
                enforce_expected_sign=True,
            )
        except ValueError as exc:
            if str(exc) != "No evaluable event dates":
                raise
            result["reason"] = "no_evaluable_dates_" + split
            break
        result[split] = stats | {"coverage": coverage}
        if stats.get("status"):
            result["reason"] = stats["status"] + "_" + split
            break
        if (
            coverage < PLAN["minimum_coverage"]
            or stats["day_coverage"] < PLAN["minimum_date_fraction"]
        ):
            result["reason"] = "sparse_" + split
            break
        if stats["score"]["rank_ic"] <= 0:
            result["reason"] = "direction_" + split
            break
        if (stats["score"]["head_pair_accuracy"] or 0) <= PLAN["head_floor"]:
            result["reason"] = "head_pairs_" + split
            break
    return result


def measure(path, row, panels):
    k = row["factor_id"]
    channel = row["trial"][1]
    spec = validate(path, row)
    data = panels[channel]
    frame = data[KEYS + list(FIELDS[channel])].assign(scope_member=True)
    sandbox = PanelSandbox(ROOT)
    output = sandbox.compute(spec, frame)
    require(output[KEYS].equals(data[KEYS]), "Key mismatch")
    train = data.date.le(PLAN["train"][1]) & data.tradable
    # Reproduce the pre-review results on an independent prefix of only eligible training rows.
    prefix = sandbox.compute(spec, frame.loc[train].reset_index(drop=True))
    pd.testing.assert_frame_equal(
        prefix, output.loc[train].reset_index(drop=True), check_exact=True
    )
    report = evaluate(data, output, spec.expected_sign)
    report.update(channel=channel, id=k, definition_hash=row["definition_hash"])
    exclusions = read(Path(__file__).with_name("evidence") / "semantic_exclusions.json")
    unit_flags = read(Path(__file__).with_name("evidence") / "unit_review.json")
    diagnostic = (exclusions | unit_flags).get(row["definition_hash"])
    report["statistical_result"] = report["reason"]
    if diagnostic:
        report["semantic_exclusion"] = diagnostic
        if report["reason"] == "eligible":
            report["reason"] = "manual_exclusion"
    freeze(WORK / "metrics" / (k + ".json"), report)
    print("Evaluated", k[:10], report["reason"], flush=True)
    return k, report, output.assign(value=output.value * spec.expected_sign)


def select(scored, eligible):
    viable = [item for item in scored if item[1]["reason"] == "eligible"]
    accepted = {}
    for k, report, values in sorted(
        viable, key=lambda item: (-item[1]["train"]["score"]["rank_ic"], item[0])
    ):
        vec = values.loc[eligible].set_index(KEYS).value
        corr = {
            ref: daily_spearman(vec, other, absolute=True)[0] for ref, other in accepted.items()
        }
        report["pool_correlations"] = corr
        if any(
            v is None or not np.isfinite(v) or v >= PLAN["max_pool_corr"] for v in corr.values()
        ):
            report["reason"] = "correlation"
        else:
            report["reason"] = "frozen"
            accepted[k] = vec
    return list(accepted)


def export(scored, pool, out):
    out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for k, report, values in scored:
        if k not in pool:
            continue
        require(report["reason"] == "frozen", "Unapproved export")
        name = digest([k, report["definition_hash"], report["expected_sign"]]) + ".parquet"
        path = out / name
        if not path.exists():
            values[KEYS + ["value"]].to_parquet(path, index=False)
        pd.testing.assert_frame_equal(
            pd.read_parquet(path), values[KEYS + ["value"]], check_exact=True
        )
        path.chmod(0o400)
        hashes[name] = file_hash(path)
    require(set(p.name for p in out.glob("*.parquet")) == set(hashes), "Unexpected export")
    freeze(out / "manifest.json", hashes)
    (out / "manifest.json").chmod(0o400)
    return hashes


def score():
    freeze(WORK / "protocol.json", contract())
    exclusions = read(Path(__file__).with_name("evidence") / "semantic_exclusions.json")
    freeze(WORK / "excluded_definitions.json", exclusions)
    unit_flags = read(Path(__file__).with_name("evidence") / "unit_review.json")
    freeze(WORK / "unit_review.json", unit_flags)
    states = check_receipts()
    for channel, agent in AGENTS:
        verify_saved(engine(channel, agent, None, panel(channel, training=True), None))
    paths = sorted((WORK / "agents").glob("*/trials/*.json"))
    for p in paths:
        if read(p)["trial"][-1] == "parse":
            require((p.parents[1] / "recovered.json").exists(), "Unresolved parse error")
    paths = [p for p in paths if read(p)["trial"][-1] != "parse"]
    rows = [read(p) for p in paths]
    registered = {"agents": AGENTS, "candidates_per_agent": PLAN["slots"]}
    total = complete_slots(paths, rows, plan=registered)
    panels = {k: panel(k, training=False) for k in FIELDS}
    cols = KEYS + ["tradable", "target", "matured_on"]
    pd.testing.assert_frame_equal(panels["A"][cols], panels["B"][cols], check_exact=True)
    checked = [(p, r) for p, r in zip(paths, rows, strict=True) if r["status"] == "EVALUATED"]
    with ThreadPoolExecutor(max_workers=4) as workers:
        scored = list(workers.map(lambda item: measure(*item, panels), checked))
    base = panels["A"]
    pool = select(scored, base.date.between(*PLAN["train"]) & base.tradable)
    record = {
        "protocol": digest(contract()),
        "model": MODEL,
        "slots": total,
        "accounting": states,
        "semantic_exclusions": exclusions | unit_flags,
        "records": dict(Counter(r["status"] for r in rows)),
        "selection_order": "training oriented RankIC descending, then identifier",
        "outcomes": [r for _, r, _ in scored],
        "selected": pool,
    }
    freeze(WORK / "frozen.json", record)
    hashes = export(scored, pool, WORK / "readonly")
    print("Slots", total, "Reviewed", len(checked), "Exported", len(hashes), flush=True)
