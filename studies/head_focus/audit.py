"""Link generated definitions, original provider receipts and the two review records."""

import sqlite3
from collections import Counter

from coalpha.contracts import identity
from coalpha.factor import Factor
from coalpha.micro_panel import require
from coalpha.state import digest, read
from studies.intraday_v2.mine import check_inputs

from .mine import JOBS, PLAN, contract, restore, task_for
from .panel import FIELDS, WORK


def audit():
    totals = {}
    for model in JOBS:
        directory = WORK / model
        if not (directory / "billing.sqlite3").exists():
            continue
        with sqlite3.connect(f"file:{directory / 'billing.sqlite3'}?mode=ro", uri=True) as db:
            entries = db.execute("SELECT key,state FROM requests").fetchall()
        states = Counter(state for _, state in entries)
        require(not (states["inflight"] or states["unknown"]), "Unresolved accounting")
        linked = set()
        for path in directory.glob("agents/*/requests/*.json"):
            receipt = read(path)
            label = receipt["step"]
            agent = path.parents[1].name
            binding = [agent, digest([contract(), agent]), label]
            require(
                digest(binding) == path.stem
                and receipt["task_hash"] == task_for(label[1]).hash,
                "Mismatched receipt identity",
            )
            restore(model, receipt)
            key = receipt["request_hash"]
            require(key not in linked, "Receipt reuse")
            linked.add(key)
        require(
            linked == {key for key, state in entries if state == "done"},
            "Unlinked provider reply",
        )
        totals[model] = dict(states)
    require(
        0 < sum(sum(v.values()) for v in totals.values()) <= PLAN["attempts"],
        "Invalid call count",
    )
    return totals


def validate(path, row):
    trial = row["trial"]
    channel = trial[1]
    model = path.parents[3].name
    spec = Factor.from_dict(row, enforce_expected_sign=True)
    check_inputs(spec, units=FIELDS[channel])
    binding = identity(digest(trial), spec.code, task_for(channel), spec.registered())
    require(
        model in JOBS
        and row["model"] == model
        and all(row.get(k) == v for k, v in binding.items())
        and row["ast_hash"] == spec.ast_hash
        and row["factor_id"] == digest(trial) == path.stem
        and row["review_status"] == "REVIEW_PASSED"
        and row["local_validation"],
        "Unverified proposal",
    )
    check = read(WORK / "checks/checks" / (path.stem + ".json"))
    require(
        check["definition_hash"] == row["definition_hash"]
        and check["match"].get("mean_abs_spearman", 0) <= PLAN["pre_review_max_abs_spearman"],
        "Unverified monotonicity screen",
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


def reviewed(model):
    for path in sorted((WORK / model).glob("agents/*/trials/*.json")):
        row = read(path)
        if row["status"] == "EVALUATED":
            yield row, validate(path, row)
