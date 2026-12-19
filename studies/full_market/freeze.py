"""Lock a signed library using development evidence only."""

import json
import sqlite3
from collections import Counter

import numpy as np
import pandas as pd
from coalpha.factor import Factor
from coalpha.fitness import expected_sign_status, select
from coalpha.state import digest, file_hash, freeze, read

from .correlation import matrix
from .mine import AGENTS, HERE, MODEL, PANEL, ROOT, SIGNED_HERE
from .mine import SIGNED_PLAN as PLAN
from .mine import SIGNED_SCOPE as SCOPE
from .mine import SIGNED_WORK as WORK
from .score import checked_trial

LAYERS = {name: level for level, name in AGENTS}
METRICS = ("ic", "rank_ic", "rank_icir")
OUT = HERE / "evidence"
SIGNED_OUT = SIGNED_HERE / "evidence"


def usage():
    with sqlite3.connect(
        (ROOT / ".local/billing.sqlite3").as_uri() + "?mode=ro", uri=True
    ) as db:
        items = db.execute(
            """SELECT state,cost,metadata FROM requests WHERE
          json_extract(metadata,'$.validation_scope')=? ORDER BY id""",
            (SCOPE,),
        ).fetchall()
    docs = [json.loads(m) for _, _, m in items]
    statuses = Counter(s for s, _, _ in items)
    if not items or statuses["inflight"] or len(items) > PLAN["max_transport_attempts"]:
        raise ValueError("The bounded batch has not closed")
    if any(
        (d.get("model") != MODEL or not d.get("response_id"))
        for (s, _, _), d in zip(items, docs)
        if s == "done"
    ):
        raise ValueError("Receipt identity mismatch")
    return {
        "model": MODEL,
        "attempts": len(items),
        "status": dict(statuses),
        "tokens": {
            k: sum(d.get(k, 0) for d in docs)
            for k in ("input_tokens", "cached_input_tokens", "output_tokens")
        },
        "amount_cny": None
        if any(c is None for _, c, _ in items)
        else sum(c for _, c, _ in items) / 1e6,
        "receipt_set_sha256": digest(docs),
    }


def screen(stats, *, enforce_expected_sign=False):
    train = stats["train"]["target_5"]
    valid = stats["validation"]["target_5"]
    if enforce_expected_sign or "expected_sign" in stats:
        declared = stats.get("expected_sign")
        issue = expected_sign_status(declared, train.get("rank_ic"))
        if issue:
            return issue
        if (
            type(stats.get("direction")) is not int
            or stats.get("direction") != declared
            or stats.get("sign_status") != "PASS"
        ):
            return "SIGN_UNVERIFIED"
    if any(
        (
            r["valid_dates"] < n
            or (r["coverage"] or 0) < PLAN["minimum_coverage"]
            or (r["value_coverage"] or 0) < PLAN["minimum_coverage"]
        )
        for r, n in zip([train, valid], PLAN["minimum_dates"])
    ):
        return "COVERAGE"
    if not all(train[x] is not None and np.isfinite(train[x]) for x in METRICS):
        return "UNDEFINED"
    if abs(train["rank_ic"]) < PLAN["minimum_abs_train_rank_ic"]:
        return "WEAK_TRAIN"
    if (
        not np.isfinite(valid["rank_ic"] or 0)
        or train["rank_ic"] * (valid["rank_ic"] or 0) <= 0
    ):
        return "SIGN"
    return "PASS"


def choose(ordered, corr):
    selected = []
    groups = {
        l: [r for r in ordered if r["layer"] == l] for l in dict.fromkeys(LAYERS.values())
    }
    why = {}
    while any(groups.values()) and len(selected) < PLAN["max_pool"]:
        for queue in groups.values():
            while queue and len(selected) < PLAN["max_pool"]:
                k = queue.pop(0)["factor_id"]
                overlaps = corr.loc[k, selected].astype(float).abs()
                if overlaps.isna().any() or (overlaps >= PLAN["max_pool_corr"]).any():
                    why[k] = "CORR_DUPLICATE_OR_UNMEASURED"
                    continue
                selected.append(k)
                why[k] = "FROZEN"
                break
    return selected, why


def main():
    if not (WORK / "search.closed").is_file():
        raise ValueError("Close generation first")
    spend = usage()
    if read(SIGNED_HERE / "protocol.json") != PLAN or read(WORK / "identity.json") != {
        "panel": file_hash(PANEL),
        "plan": digest(PLAN),
        "model": MODEL,
        "scope": SCOPE,
    }:
        raise ValueError("Protocol or input drift")
    SIGNED_OUT.mkdir(exist_ok=True)
    blind = read(SIGNED_HERE / "semantics.json")
    trials = {}
    stats = {}
    registry = []
    scored = []
    batches = [read(p) for p in sorted((WORK / "agents").glob("*/batches/*.json"))]
    attempted = {x["label"][1] for x in batches}
    if (
        len(batches) != len(AGENTS)
        or {tuple(x["label"][1:]) for x in batches} != set(AGENTS)
        or any(b["requested_count"] != PLAN["candidates_per_agent"] for b in batches)
    ):
        raise ValueError("Incomplete seven-level allocation")
    interrupted = {p.parent.name for p in (WORK / "agents").glob("*/interrupted.json")}
    if interrupted and not (WORK / "close_unverified").is_file():
        raise ValueError("Explicitly reject incomplete slots before proceeding")
    if attempted != set(LAYERS.values()):
        raise ValueError("Missing generation layers")
    for p in sorted((WORK / "agents").glob("*/trials/*.json")):
        row = read(p)
        key = row["factor_id"]
        agent = row["agent"]
        if key in trials:
            raise ValueError("Trial collision")
        trials[key] = row
        record = {
            "factor_id": key,
            "layer": LAYERS[agent],
            "agent": agent,
            "operation": row.get("operation"),
            "status": row["status"],
            "source_hash": row.get("source_hash"),
            "parents": ",".join(row.get("parents", [])),
        }
        registry.append(record)
        if not checked_trial(p):
            continue
        stat = read(WORK / "metrics" / p.name)
        if not (
            stat["factor_id"] == key
            and stat["source_hash"] == row["source_hash"]
            and stat["definition_hash"] == row["definition_hash"]
            and stat.get("expected_sign") == row.get("expected_sign")
            and type(stat.get("expected_sign")) is type(row.get("expected_sign"))
            and stat["sha256"] == file_hash(WORK / "raw" / (key + ".parquet"))
        ):
            raise ValueError("Development receipt mismatch")
        stats[key] = stat
        if (
            blind[key]["verdict"] not in {"PASS", "FLAG"}
            or not blind[key]["explanation_zh"].strip()
        ):
            raise ValueError("Missing independent mechanism review")
        record["semantics"] = blind[key]["verdict"]
        record.update(
            raw_train=stat["train"]["target_5"]["rank_ic"],
            raw_validation=stat["validation"]["target_5"]["rank_ic"],
            expected_sign=row.get("expected_sign"),
            gate=screen(stat, enforce_expected_sign=True),
        )
        if record["gate"] in {"SIGN_UNVERIFIED", "SIGN_CONTRADICTION"}:
            continue
        if record["semantics"] != "PASS":
            record["gate"] = "SEMANTIC_FLAG"
            continue
        if record["gate"] in {"COVERAGE", "UNDEFINED"}:
            continue
        score = {name: stat["direction"] * stat["train"]["target_5"][name] for name in METRICS}
        scored.append(
            {
                "factor_id": key,
                "layer": record["layer"],
                "ast_hash": row["ast_hash"],
                "score": score,
            }
        )
    # Do not silently lose proposals when a transport outage interrupts review.
    for b in batches:
        for i in range(b["requested_count"]):
            k = digest(b["label"] + [i])
            if k in trials:
                continue
            _, layer, agent = b["label"]
            if agent not in interrupted:
                raise ValueError("Unaccounted generation slot")
            ident = next((m for m in b["members"] if m["candidate_id"] == k), {})
            rejected = {
                "factor_id": k,
                "agent": agent,
                "layer": layer,
                "operation": "initial",
                "status": "INTERRUPTED_NOT_ADMITTED",
                "source_hash": ident.get("source_hash"),
            }
            registry.append(rejected)
            trials[k] = rejected
    if len(registry) != len({r["factor_id"] for r in registry}):
        raise ValueError("Duplicate trial")
    if set(blind) != set(stats):
        raise ValueError("Semantic review does not cover the evaluated set exactly")
    eligible, _, _, ranks = select(
        scored,
        [PLAN["min_percentile"]] * 2,
        [[-1.0, -1.0, -1e6]] * 2,
        capacity=len(scored),
        names=METRICS,
        selection_mode=PLAN["selection_mode"],
        use_mi=False,
    )
    valid = [
        r
        for r in eligible
        if screen(stats[r["factor_id"]], enforce_expected_sign=True) == "PASS"
    ]
    ids = [r["factor_id"] for r in valid]
    chosen, why = [], {}
    if ids:
        corr, days = matrix(PANEL, WORK / "raw", ids)
        chosen, why = choose(valid, corr)
    for r in registry:
        k = r["factor_id"]
        if k in stats:
            r["train_score"] = ranks.get("rank", {}).get(k)
            r["decision"] = why.get(
                k,
                "CAP"
                if k in ids
                else ("PERCENTILE_OR_AST" if r["gate"] == "PASS" else r["gate"]),
            )
    pd.DataFrame(registry).to_csv(SIGNED_OUT / "attempts.csv", index=False)
    # A batch with no survivors still needs a rejection registry, never a lock.
    if not ids:
        raise ValueError("No qualified factors")
    if not chosen:
        raise ValueError("No independent factors")
    factors = []
    for k in chosen:
        r = trials[k]
        reviews = [
            read(
                WORK
                / "agents"
                / r["agent"]
                / "reviews"
                / (digest(r["trial"] + [role]) + ".json")
            )
            for role in ("code_quality_agent", "judge_agent")
        ]
        factors.append(
            {
                "id": k,
                "layer": LAYERS[r["agent"]],
                "agent": r["agent"],
                "definition": Factor.from_dict(r).registered(),
                "lineage": {
                    v: r[v]
                    for v in (
                        "trial",
                        "parents",
                        "operation",
                        "source_hash",
                        "definition_hash",
                        "task_hash",
                        "prompt_request_hash",
                    )
                },
                "reviews": [
                    {
                        x: review[x]
                        for x in ("role", "verdict", "reason", "request_hash", "source_hash")
                    }
                    for review in reviews
                ],
                "independent_review": blind[k],
                "temporal_check": r["local_validation"],
                "metrics": stats[k],
                "train_score": ranks["rank"][k],
            }
        )
    signs = pd.Series({k: stats[k]["direction"] for k in chosen})
    pair = corr.loc[chosen, chosen].mul(signs, axis=0).mul(signs, axis=1)
    pair.to_csv(SIGNED_OUT / "correlations.csv")
    days.loc[chosen, chosen].to_csv(SIGNED_OUT / "common_days.csv")
    off = pair.to_numpy()[np.triu_indices(len(chosen), k=1)]
    if not np.isfinite(off).all() or (np.abs(off) >= PLAN["max_pool_corr"]).any():
        raise ValueError("Pairwise independence failed")
    initial = sum(b["requested_count"] for b in batches)
    repairs = sum(r.get("operation") == "repair" for r in trials.values())
    counts = {
        "initial_slots": initial,
        "repairs": repairs,
        "candidate_attempts": initial + repairs,
        "scored": len(stats),
        "screened": len(valid),
        "frozen": len(chosen),
        "attempted_layers": sorted(attempted),
        "semantics_rejected": sum(x["verdict"] == "FLAG" for x in blind.values()),
        "by_layer": dict(Counter(r["layer"] for r in factors)),
        "trial_states": dict(Counter(r["status"] for r in trials.values())),
    }
    report = {
        "frozen": True,
        "development_sha256": file_hash(PANEL),
        "protocol_hash": digest(PLAN),
        "usage": spend,
        "counts": counts,
        "mean_corr": float(off.mean()) if len(off) else None,
        "mean_abs_corr": float(abs(off).mean()) if len(off) else None,
        "max_abs_corr": float(abs(off).max()) if len(off) else None,
        "inputs": read(PANEL.with_name("development_audit.json")),
        "factors": factors,
    }
    freeze(SIGNED_OUT / "frozen.json", report)
    print(spend, counts, flush=True)


if __name__ == "__main__":
    main()
