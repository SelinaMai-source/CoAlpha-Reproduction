"""Seat-independent metrics and a single validation seal for the registered batch."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
from coalpha.contracts import identity
from coalpha.fitness import daily_spearman
from coalpha.micro_panel import require
from coalpha.panel_mining import event_fitness
from coalpha.state import digest, file_hash, freeze, read

from .language import bind, decode, task
from .mine import (
    EVIDENCE,
    KEYS,
    POLICY,
    TRAIN,
    VALIDATION,
    WORK,
    check_reviews,
    contract,
    jobs,
    panel,
    run_sandbox,
)
from .provider import MODELS, audit, scope, verify


def verified_batches():
    """Rebind every reviewed expression and both decisions to the exact paid responses."""
    for model in MODELS:
        for actor, channels, _ in jobs(model):
            folder = WORK / model / "agents" / actor
            done = folder / "complete.json"
            if not done.exists():
                require(not folder.exists(), "Interrupted batch. Resume before validation")
                continue
            batch = read(done)
            require(batch["model"] == model and batch["actor"] == actor, "Unbound agent")
            if batch["status"] == "INVALID_BATCH":
                yield batch
                continue
            spec = task(channels)

            def receipt(role, model=model, actor=actor):
                path = (
                    WORK / model / "requests" / (digest([scope(model), actor, role]) + ".json")
                )
                payload = verify(model, path)
                return payload["text"], read(path)["response_sha256"]

            raw, generation_sha = receipt("generate")
            proposals = decode(raw)
            rows = read(folder / "pre_review.json")
            for index, (row, item) in enumerate(zip(rows, proposals, strict=True)):
                key = digest([actor, index])
                require(
                    row["candidate_id"] == key and row["generation_sha256"] == generation_sha,
                    "Wrong candidate",
                )
                if row["status"] == "LOCAL_REJECT":
                    continue
                proposal, _ = bind(item, spec.fields)
                metadata = identity(key, proposal.code, spec, proposal.registered())
                require(
                    digest(proposal.registered()) == digest(row["definition"])
                    and row["expression"] == item["expression"]
                    and all(row[k] == v for k, v in metadata.items()),
                    "Mutated proposal",
                )
                require(
                    file_hash(folder / (key + ".parquet")) == batch["vectors"][key],
                    "Changed scores",
                )

            def cached(_client, _actor, role, _spec, _prompt, receipt=receipt):
                return receipt(role)

            check_reviews(None, actor, spec, rows, request=cached)
            require(digest(rows) == digest(batch["rows"]), "Reviewer mismatch")
            yield batch


def metrics(frame, values, sign, dates):
    pd.testing.assert_frame_equal(frame[KEYS], values[KEYS])
    usable = frame.date.between(*dates) & frame.tradable & frame.target.notna()
    present = usable & np.isfinite(values.value)
    valid = present & (
        present.groupby(frame.date).transform("sum") >= POLICY["min_daily_names"]
    )
    out = {
        "dates": dates,
        "rows": int(usable.sum()),
        "observed": int(present.sum()),
        "coverage": float(present.sum() / usable.sum()) if usable.any() else 0.0,
    }
    data = values.loc[valid]
    labels = frame.loc[valid, KEYS + ["target"]]
    try:
        raw = event_fitness(
            data,
            labels,
            2,
            direction=sign,
            expected_sign=sign,
            enforce_expected_sign=POLICY["enforce_expected_sign"],
        )
    except ValueError as exc:
        if str(exc) != "No evaluable event dates":
            raise
        return out | {"status": "NO_DATES"}
    status = raw.get("status")
    if status:
        # Diagnostics keep the original sign even when predictions are contrary to the hypothesis.
        if raw["original"].get("rank_ic") is None:
            return out | {"status": status}
        raw = event_fitness(data, labels, 2, direction=sign)
    score = raw["score"]
    measures = {
        "rank_ic": score["rank_ic"],
        "head_pair_accuracy": score["head_pair_accuracy"],
        "ndcg_at_2": score["ndcg_at_k"],
    }
    if not all(v is not None and np.isfinite(v) for v in measures.values()):
        return out | {"status": "NO_METRICS"}
    if not status and not measures["head_pair_accuracy"] > POLICY["head_floor_exclusive"]:
        status = "HEAD"
    return (
        out
        | measures
        | {
            "raw_rank_ic": raw["original"]["rank_ic"],
            "head_pairs": raw["head_pairs"],
            "head_days": raw["head_days"],
            "status": status or "PASS",
        }
    )


def replay(item, frame):
    from coalpha.factor import Factor

    spec = Factor.from_dict(item["definition"], enforce_expected_sign=True)
    values, _ = run_sandbox(spec, frame, validate=False)
    directory = WORK / item["model"] / "agents" / item["actor"]
    key = item["candidate_id"]
    mask = frame.date.between(*TRAIN) & frame.tradable
    observed = values.loc[mask].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        observed, pd.read_parquet(directory / (key + ".parquet")), check_exact=True
    )
    require(not np.isinf(values.value).any(), "Unbounded development score")
    freeze(WORK / "definitions" / (key + ".json"), item["definition"])
    path = WORK / "development" / (key + ".parquet")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        values.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(values, pd.read_parquet(path), check_exact=True)
    summary = {
        "id": key,
        "short_id": key[:8],
        "actor": item["actor"],
        "model": item["model"],
        "fields": list(spec.fields),
        "expected_sign": spec.expected_sign,
        "expression": item["expression"],
        "mechanism": spec.mechanism,
        "definition_hash": item["definition_hash"],
        "development_sha256": file_hash(path),
        "train": metrics(frame, values, spec.expected_sign, TRAIN),
        "validation": metrics(frame, values, spec.expected_sign, VALIDATION),
    }
    return summary, observed.set_index(KEYS).value


def choose(rows, vectors):
    weights = pd.Series(POLICY["weights"])
    candidates = [r for r in rows if set(weights.index) <= set(r["train"])]
    if candidates:
        df = pd.DataFrame.from_dict({r["id"]: r["train"] for r in candidates}, orient="index")
        score = df[weights.index].rank(pct=True).dot(weights)
        for row in candidates:
            row["training_score"] = float(score.at[row["id"]])
    pairs = {}
    for a, b in combinations(sorted(vectors), 2):
        value, n = daily_spearman(vectors[a], vectors[b], absolute=True)
        pairs[a[:8] + "/" + b[:8]] = {"rho": value, "days": n}
    chosen = []
    for row in sorted(rows, key=lambda r: (-r.get("training_score", 0), r["id"])):
        results = [row[k]["status"] for k in ("train", "validation")]
        if "SIGN_CONTRADICTION" in results:
            row["status"] = "SIGN_CONTRADICTION"
        elif results != ["PASS", "PASS"]:
            row["status"] = next(v for v in results if v != "PASS")
        else:
            comparisons = [
                pairs["/".join(sorted([row["short_id"], prior["short_id"]]))]["rho"]
                for prior in chosen
            ]
            if any(v is None or v >= POLICY["max_pool_corr"] for v in comparisons):
                row["status"] = "CORR_DUPLICATE"
            else:
                row["status"] = "SELECTED"
                chosen.append(row)
    return chosen, pairs


def freeze_results():
    registered = contract()
    require(digest(registered) == digest(read(EVIDENCE / "protocol.json")), "Changed protocol")
    receipts = audit()
    batches = list(verified_batches())
    require(len(batches) > 0, "No paid proposals")
    seal = freeze(
        WORK / "validation_seal.json",
        {"protocol_hash": digest(registered), "batches": digest(batches), "receipts": receipts},
    )
    frame = panel(training=False)
    approved = [r for b in batches for r in b["rows"] if r["status"] == "REVIEWED"]
    rows = []
    vectors = {}
    with ThreadPoolExecutor(3) as workers:
        for row, vec in workers.map(lambda item: replay(item, frame), approved):
            rows.append(row)
            vectors[row["id"]] = vec
    require(len({r["short_id"] for r in rows}) == len(rows), "Short ID collision")
    selected, pairs = choose(rows, vectors)
    result = {
        "seal": seal,
        "selected": selected,
        "evaluated": rows,
        "pairwise": pairs,
        "receipts": receipts,
        "batches": batches,
    }
    freeze(WORK / "frozen.json", result)
    freeze(EVIDENCE / "frozen.json", result)
    print("Evaluated", len(rows), "Selected", [(r["short_id"], r["fields"]) for r in selected])
