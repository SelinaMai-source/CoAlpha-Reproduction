"""Training-only selection and sealed validation of independently reviewed definitions."""

from pathlib import Path

import pandas as pd
from coalpha.contracts import identity
from coalpha.factor import Factor
from coalpha.fitness import daily_spearman
from coalpha.micro_panel import require
from coalpha.panel_mining import event_fitness
from coalpha.state import digest, file_hash, freeze, read

from .mine import PLAN, contract, engine, historical, load, task
from .panel import FIELDS, KEYS, WORK
from .provider import MODELS, audit, used
from .rules import LocalGate, check_formula

EVIDENCE = Path(__file__).resolve().parent / "evidence"


def verified(model):
    for path in sorted((WORK / model / "agents").glob("*/trials/*.json")):
        row = read(path)
        if row["status"] != "EVALUATED":
            continue
        label = row["trial"]
        channel, agent = label[1:3]
        spec = Factor.from_dict(row, enforce_expected_sign=True)
        check_formula(spec, channel)
        key = digest(label)
        binding = identity(key, spec.code, task(channel), spec.registered())
        screen = read(WORK / "screen/checks" / (key + ".json"))
        require(
            key == row["factor_id"] == path.stem
            and model == row["model"]
            and row["ast_hash"] == spec.ast_hash
            and row["review_status"] == "REVIEW_PASSED"
            and row["local_validation"]
            and row["definition_hash"] == screen["definition_hash"]
            and screen["match"].get("mean_abs_spearman", 0)
            <= PLAN["pre_review_max_abs_spearman"]
            and all(row[k] == v for k, v in binding.items()),
            "Invalid reviewed proposal",
        )
        for role in ("code_quality_agent", "judge_agent"):
            step = label + [role]
            review = read(path.parents[1] / "reviews" / (digest(step) + ".json"))
            receipt_id = digest([agent, digest([contract(), agent]), step])
            receipt = read(path.parents[1] / "requests" / (receipt_id + ".json"))
            require(
                review["verdict"] == "PASS"
                and review["semantics_match"]
                and review["role"] == role
                and review["request_hash"] == receipt["request_hash"]
                and all(review[k] == v for k, v in binding.items()),
                "Unverified review",
            )
        yield row, spec


def metrics(base, values, sign, split):
    pd.testing.assert_frame_equal(values[KEYS], base[KEYS])
    mask = base.date.between(*PLAN[split]) & base.tradable & base.target.notna()
    data, labels = values.loc[mask], base.loc[mask, KEYS + ["target"]]
    out = {
        "dates": PLAN[split],
        "coverage": float(data.value.notna().mean()),
        "rows": len(labels),
    }
    try:
        result = event_fitness(
            data, labels, 2, direction=sign, expected_sign=sign, enforce_expected_sign=True
        )
    except ValueError as exc:
        if str(exc) != "No evaluable event dates":
            raise
        return out | {"status": "NO_DATES"}
    sign_status = result.get("status")
    if sign_status:
        # Report the rejected direction as stated. No reversal or re-entry is allowed.
        result = event_fitness(data, labels, 2, direction=sign)
    score = result["score"]
    status = "PASS"
    if sign_status or score["rank_ic"] <= 0:
        status = "DIRECTION"
    elif min(out["coverage"], result["day_coverage"]) < PLAN["minimum_coverage"]:
        status = "SPARSE"
    elif not (score["head_pair_accuracy"] or 0) > PLAN["head_floor_exclusive"]:
        status = "HEAD"
    return out | {
        "status": status,
        "day_coverage": result["day_coverage"],
        "rank_ic": score["rank_ic"],
        "head_pair_accuracy": score["head_pair_accuracy"],
        "head_pairs": result["head_pairs"],
        "head_days": result["head_days"],
        "ndcg_at_2": score["ndcg_at_k"],
        "top2_net_return": score["topk_net_return"],
    }


def order(records):
    usable = [r for r in records if r["train"].get("head_pair_accuracy") is not None]
    if not usable:
        return []
    weights = pd.Series(PLAN["weights"])
    matrix = pd.DataFrame.from_dict({r["id"]: r["train"] for r in usable}, orient="index")
    fitness = matrix[weights.index].rank(pct=True).dot(weights)
    for row in usable:
        row["fitness"] = float(fitness.at[row["id"]])
    return sorted(usable, key=lambda r: (-r["fitness"], r["id"]))


def parent_path(model):
    folder = WORK / model
    original = folder / "parents.json"
    if any(folder.glob("agents/*/recovered.json")):
        if original.exists():
            require(not read(original)["chosen"], "Cannot change selected parents")
        return folder / "parents_after_envelope_recovery.json"
    return original


def evolve(model, client, frames, cohort):
    audit()
    registered, source = {c: [] for c in FIELDS}, {}
    for row, spec in verified(model):
        if row["trial"][0] != "initial":
            continue
        channel = row["trial"][1]
        code = row["factor_id"]
        source[code] = row
        labels = load(channel, fields=False, labels=True)
        vector = cohort.values[code][1].rename("value").reset_index()
        train = metrics(labels, vector, spec.expected_sign, "train")
        registered[channel].append({"id": code, "train": train})
    parents = {}
    for channel, proposals in registered.items():
        ranked = order([r for r in proposals if r["train"]["status"] in ("PASS", "HEAD")])
        if ranked:
            parents[channel] = ranked[0]["id"]
    freeze(parent_path(model), {"training": registered, "chosen": parents})
    for c, key in parents.items():
        agent = "mutation_" + c + "_" + model.split("-")[-1]
        search = engine(model, c, agent, client, frames, cohort)
        search.evolve(
            ["offspring", c, agent],
            agent,
            source[key],
            source[key],
            "mutation",
            (
                "Change one input or arithmetic relationship to better differentiate the five leaders. Keep it simple.",
            ),
        )
        print("Mutation", c, used(), flush=True)


def legacy():
    meta, path = historical()
    labels = load("A", fields=False, labels=True, train=False)
    prior = pd.read_parquet(path)
    require(
        list(prior) == KEYS + ["value"] and len(prior) == meta["rows"], "Invalid prior schema"
    )
    v = labels[KEYS].merge(prior, on=KEYS, validate="one_to_one", how="left")
    # This file is already oriented. Recover the original raw series for the sign audit.
    raw = v.assign(value=v.value * meta["expected_sign"])
    review = {
        s: metrics(labels, raw, meta["expected_sign"], s) for s in ("train", "validation")
    }
    eligible = labels.date.between(*PLAN["train"]) & labels.tradable
    vec = v.loc[eligible].set_index(KEYS).value
    return meta | {
        "origin": "historical_reassessment",
        "new_universe": review,
        "new_universe_gate": all(m["status"] == "PASS" for m in review.values()),
    }, vec


def compare(vec, references):
    return {
        k: {"mean_abs": r, "days": n}
        for k, other in references.items()
        for r, n in [daily_spearman(vec, other, absolute=True)]
    }


def independent(correlations):
    return bool(correlations) and all(
        r["mean_abs"] is not None and r["mean_abs"] < PLAN["pool_correlation_strict"]
        for r in correlations.values()
    )


def replay(row, spec):
    channel = row["trial"][1]
    frame = load(channel, train=False)
    labels = load(channel, fields=False, labels=True, train=False)
    worker = LocalGate(channel)
    values, validation = worker.validate_values(spec, frame)
    train = labels.date.between(*PLAN["train"]) & labels.tradable
    prefix = worker.compute(spec, frame.loc[train].reset_index(drop=True))
    pd.testing.assert_frame_equal(
        prefix, values.loc[train].reset_index(drop=True), check_exact=True
    )
    stats = {s: metrics(labels, values, spec.expected_sign, s) for s in ("train", "validation")}
    code = row["factor_id"]
    info = {
        "id": code,
        "short_id": code[:8],
        "origin": "simple_head",
        "channel": channel,
        "source_hash": row["source_hash"],
        "definition_hash": row["definition_hash"],
        "model": row["model"],
        "expected_sign": spec.expected_sign,
        "oriented": True,
        "orientation": "expected_sign_applied_once",
        "rows": len(values),
        "prefix_rows": len(prefix),
        "local_validation": validation,
        "fields": list(spec.fields),
        "parents": row["parents"],
        "formula_checks": check_formula(spec, channel),
        **stats,
    }
    return info, values.assign(value=values.value * spec.expected_sign)


def freeze_results():
    if (WORK / "frozen.json").exists():
        return read(WORK / "frozen.json")
    require(
        digest(contract()) == digest(read(WORK / "search_protocol.json")), "Protocol changed"
    )
    receipts = audit()
    proposals = [item for m in MODELS for item in verified(m)]
    exclusions = read(EVIDENCE / "exclusions.json")
    defs = [row["definition_hash"] for row, _ in proposals]
    require(set(exclusions) <= set(defs), "Unregistered semantic exclusion")
    seal = {
        "protocol": digest(contract()),
        "definitions": defs,
        "accounting": receipts,
        "semantic_exclusions": exclusions,
    }
    freeze(WORK / "validation_seal.json", seal)
    prior, vec = legacy()
    selected = [prior]
    refs = {prior["id"]: vec}
    reports, outputs = [], {}
    for row, spec in proposals:
        result, values = replay(row, spec)
        reports.append(result)
        outputs[result["id"]] = values
        result["decision"] = "NO_DATES"
        print(
            result["short_id"],
            result["train"]["status"],
            result["validation"]["status"],
            flush=True,
        )
    for r in order(reports):
        data = outputs[r["id"]]
        vector = data.set_index(KEYS).value.reindex(vec.index)
        r["correlations"] = compare(vector, refs)
        if r["definition_hash"] in exclusions:
            r["decision"] = "SEMANTIC_EXCLUSION"
        elif r["train"]["status"] != "PASS":
            r["decision"] = "TRAIN_" + r["train"]["status"]
        elif r["validation"]["status"] != "PASS":
            r["decision"] = "VALIDATION_" + r["validation"]["status"]
        elif not independent(r["correlations"]):
            r["decision"] = "CORRELATION"
        else:
            r["decision"] = "ADMITTED"
            path = WORK / "values" / (r["short_id"] + ".parquet")
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                data.to_parquet(path, index=False)
            pd.testing.assert_frame_equal(pd.read_parquet(path), data, check_exact=True)
            path.chmod(0o400)
            refs[r["id"]] = vector
            selected.append(r | {"file": path.name, "sha256": file_hash(path)})
    saved = {
        "seal": seal,
        "factors": selected,
        "records": reports,
        "parents": {m: read(parent_path(m)) for m in MODELS if (parent_path(m)).exists()},
    }
    freeze(WORK / "frozen.json", saved)
    return saved
