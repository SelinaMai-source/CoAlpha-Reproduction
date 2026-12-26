"""A fixed search with physical development boundaries and independent batch reviews."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from coalpha.contracts import bind_batch_reviews, identity
from coalpha.fitness import daily_spearman
from coalpha.micro_panel import require
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import Blocked, digest, file_hash, freeze, read

from .language import (
    GRAMMAR,
    ROLES,
    SLOTS,
    bind,
    decode,
    generation_prompt,
    review_prompt,
    task,
)
from .panel import FIELDS, KEYS, LABELS, ROOT, WORK
from .provider import LIMIT, MODELS, PRO, ask, audit, connect, totals

EVIDENCE = Path(__file__).resolve().parent / "evidence"
TRAIN = ["2018-01-02", "2021-12-31"]
VALIDATION = ["2022-01-01", "2023-12-29"]
START, END = TRAIN[0], VALIDATION[1]
POLICY = {
    "train": TRAIN,
    "validation": VALIDATION,
    "transport_ceiling": LIMIT,
    "slots_per_agent": SLOTS,
    "enforce_expected_sign": True,
    "pre_review_max_abs_spearman": 0.85,
    "max_pool_corr": 0.60,
    "head_floor_exclusive": 0.505,
    "weights": {"head_pair_accuracy": 0.45, "ndcg_at_2": 0.45, "rank_ic": 0.10},
    "min_daily_names": 5,
}
GROUPS = [
    (
        "margin_demand",
        "C",
        "Use prior observable financing buys, repayment and balances. Separate financed demand from deleveraging. Distinguish cash amounts and shares.",
    ),
    (
        "valuation_supply",
        "AV",
        "Include a valuation or capitalization measure per formula. Compare scarcity of supply and capacity for absorption.",
    ),
    (
        "sector_confirmation",
        "B",
        "Include an industry field in every expression. Relate same-industry breadth and turnover to the intensity of rising or falling minutes.",
    ),
    (
        "balance_sheet",
        "V",
        "Contrast relative valuation, free float and turnover. Distinguish expensive crowding and sustained demand.",
    ),
    (
        "sector_debt",
        "BC",
        "Use a financing flow and an industry field. Compare credit participation and sector demand.",
    ),
    (
        "float_debt",
        "CV",
        "Use margin participation and a valuation or capitalization input. Compare debt with available float.",
    ),
    (
        "turnover_depth",
        "BV",
        "Use sector or valuation information and directional participation. Explain absorption versus demand exhaustion.",
    ),
]


def jobs(model):
    declared = GROUPS if model == PRO else GROUPS[4:]
    return [
        (model.split("-")[-1] + "_" + agent, channels, focus)
        for agent, channels, focus in declared
        if set(channels) <= set(FIELDS)
    ]


def contract():
    config = read(WORK / "inputs.json")
    require(config["units"] == FIELDS, "Field metadata changed")
    registered = {}
    for model in MODELS:
        for name, channels, focus in jobs(model):
            spec = task(channels)
            registered[name] = {
                "model": model,
                "channels": channels,
                "focus": focus,
                "task_hash": spec.hash,
                "prompt_hash": digest(generation_prompt(spec, focus)),
            }
    return {
        "policy": POLICY,
        "groups": registered,
        "grammar": GRAMMAR,
        "input_hashes": config["panels"],
        "language_sha256": file_hash(Path(__file__).with_name("language.py")),
    }


def panel(training=True):
    hashes = read(WORK / "inputs.json")["panels"]
    result = None
    for channel, fields in FIELDS.items():
        path = WORK / (channel + ".parquet")
        pf = pq.ParquetFile(path)
        columns = KEYS + LABELS + list(fields)
        require(set(pf.schema.names) == set(columns), "Panel outside the declared vocabulary")
        j = pf.schema.names.index("date")
        for i in range(pf.num_row_groups):
            stat = pf.metadata.row_group(i).column(j).statistics
            require(
                stat
                and stat.has_min_max
                and not stat.null_count
                and pd.Timestamp(START)
                <= pd.Timestamp(stat.min)
                <= pd.Timestamp(stat.max)
                <= pd.Timestamp(END),
                "Physical development cutoff violated",
            )
        require(file_hash(path) == hashes[channel], "Panel hash mismatch")
        if training:
            part = pd.read_parquet(
                path,
                columns=KEYS + list(fields),
                filters=[("date", "<=", pd.Timestamp(TRAIN[1])), ("tradable", "==", True)],
            )
        else:
            part = pd.read_parquet(path, columns=columns)
        part = part.sort_values(KEYS, ignore_index=True)
        require(
            len(part) and not part.duplicated(KEYS).any() and not part[KEYS].isna().any().any(),
            "Invalid event keys",
        )
        if result is None:
            result = part
        else:
            common = KEYS if training else KEYS + LABELS
            pd.testing.assert_frame_equal(part[common], result[common], check_exact=True)
            require(not set(fields) & set(result), "Ambiguous input column")
            result = pd.concat([result, part[list(fields)]], axis=1)
    require(result is not None, "Missing market inputs")
    if not training:
        invalid = (
            ~result.tradable | result.matured_on.isna() | result.matured_on.le(result.date)
        )
        invalid |= result.matured_on.gt(END) | (
            result.date.le(TRAIN[1]) & result.matured_on.gt(TRAIN[1])
        )
        require(not (invalid & result.target.notna()).any(), "Immature label")
    return result


def run_sandbox(spec, frame, *, validate):
    """Evaluate only on stock-events with all operands observable. Preserve missing keys."""
    cols = list(spec.fields)
    data = (
        frame[KEYS + cols].dropna(subset=cols).reset_index(drop=True).assign(scope_member=True)
    )
    worker = PanelSandbox(ROOT, workers=3)
    if validate:
        output, checks = worker.validate_values(spec, data, enforce_window=True)
    else:
        output = worker.compute(spec, data)
        checks = {}
    pd.testing.assert_frame_equal(output[KEYS], data[KEYS])
    values = frame[KEYS].merge(output, on=KEYS, how="left", validate="one_to_one")
    return values, checks | {"universe": len(frame), "observed": len(data)}


def local(actor, slot, item, channels, source, frame):
    key = digest([actor, slot])
    row = {"candidate_id": key, "slot": slot, "actor": actor, "generation_sha256": source}
    try:
        t = task(channels)
        spec, steps = bind(item, t.fields)
        # Every expression must address a newly introduced observable, even in combined panels.
        fresh = set().union(*(set(FIELDS[k]) for k in channels if k not in "AB"))
        fresh.update(k for k in t.fields if k.startswith("industry_"))
        require(bool(set(spec.fields) & fresh), "No new data source in formula")
        definition = spec.registered()
        row.update(
            identity(key, spec.code, t, definition),
            expression=item["expression"],
            definition=definition,
            operations=steps,
        )
        values, checks = run_sandbox(spec, frame, validate=True)
        row["sandbox"] = checks
        return row, values.set_index(KEYS).value
    except (TypeError, ValueError, SyntaxError, AssertionError) as exc:
        row.update(
            status="LOCAL_REJECT",
            error=type(exc).__name__,
            reason=str(exc).splitlines()[0][:200],
        )
        return row, None


def screen(row, vec, prior):
    if vec is None:
        return
    correlations = {}
    for key, other in prior.items():
        rho, days = daily_spearman(vec, other, absolute=True)
        if rho is not None:
            correlations[key] = {"rho": rho, "days": days}
    prior[row["candidate_id"]] = vec
    best = max(correlations, key=lambda k: correlations[k]["rho"], default=None)
    if best:
        row["nearest"] = {"id": best, **correlations[best]}
    if best and correlations[best]["rho"] > POLICY["pre_review_max_abs_spearman"]:
        row["status"] = "MONOTONIC_DUPLICATE"
    else:
        row["status"] = "LOCAL_PASS"


def check_reviews(client, actor, spec, rows, *, request=ask):
    for role, before, after in zip(
        ROLES, ("LOCAL_PASS", "CODE_PASS"), ("CODE_PASS", "REVIEWED"), strict=True
    ):
        pending = [r for r in rows if r["status"] == before]
        if not pending:
            break
        prompt = review_prompt(spec, role, pending)
        raw, sha = request(client, actor, role, spec, prompt)
        bindings = [
            {k: r[k] for k in ("candidate_id", "source_hash", "task_hash", "definition_hash")}
            for r in pending
        ]
        try:
            verdicts = bind_batch_reviews(raw, spec, bindings, complete=True)
        except (TypeError, ValueError, KeyError):
            for r in pending:
                r["status"] = "INVALID_REVIEW"
            break
        for r in pending:
            result = verdicts[r["candidate_id"]]
            require(all(result[k] == r[k] for k in bindings[0]), "Review binding mismatch")
            r[role] = {k: result[k] for k in ("reason", "verdict", "semantics_match")} | {
                "response_sha256": sha
            }
            r["status"] = (
                after
                if result["semantics_match"] and result["verdict"] == "PASS"
                else "REVIEW_FLAG"
            )


def restore(model, prior):
    for actor, _, _ in jobs(model):
        directory = WORK / model / "agents" / actor
        if (directory / "complete.json").exists():
            saved = read(directory / "complete.json")
            for key, sha in saved["vectors"].items():
                path = directory / (key + ".parquet")
                require(file_hash(path) == sha, "Cached sandbox vector changed")
                prior[key] = pd.read_parquet(path).set_index(KEYS).value


def batch(client, job, frame, prior):
    actor, channels, focus = job
    model = client.config.model
    directory = WORK / model / "agents" / actor
    done = directory / "complete.json"
    spec = task(channels)
    raw, source = ask(client, actor, "generate", spec, generation_prompt(spec, focus))
    try:
        proposals = decode(raw)
    except (ValueError, TypeError, KeyError):
        freeze(
            done,
            {
                "model": model,
                "actor": actor,
                "rows": [],
                "vectors": {},
                "status": "INVALID_BATCH",
                "response_sha256": source,
            },
        )
        return
    freeze(directory / "raw.json", proposals)
    with ThreadPoolExecutor(3) as workers:
        tested = list(
            workers.map(
                lambda pair: local(actor, *pair, channels, source, frame), enumerate(proposals)
            )
        )
    rows = []
    vectors = {}
    for row, vec in tested:
        screen(row, vec, prior)
        if vec is not None:
            path = directory / (row["candidate_id"] + ".parquet")
            if not path.exists():
                vec.reset_index().to_parquet(path, index=False)
            pd.testing.assert_series_equal(
                vec, pd.read_parquet(path).set_index(KEYS).value, check_exact=True
            )
            vectors[row["candidate_id"]] = file_hash(path)
        row["model"] = model
        rows.append(row)
    freeze(directory / "pre_review.json", rows)
    check_reviews(client, actor, spec, rows)
    freeze(
        done,
        {
            "model": model,
            "actor": actor,
            "rows": rows,
            "vectors": vectors,
            "status": "COMPLETE",
        },
    )
    print(actor, [r["status"] for r in rows], totals(), flush=True)


def run(offline):
    require(not (WORK / "validation_seal.json").exists(), "Already sealed")
    frame = panel()
    require(PanelSandbox(ROOT).probe() == "VERIFIED", "Sandbox unavailable")
    protocol = contract()
    freeze(WORK / "protocol.json", protocol)
    print("Training observations", len(frame), flush=True)
    if offline:
        return
    require(
        digest(protocol) == digest(read(EVIDENCE / "protocol.json")), "Registration mismatch"
    )
    audit()
    prior = {}
    for model in MODELS:
        restore(model, prior)
        try:
            client = connect(model)
            for job in jobs(model):
                if (WORK / model / "agents" / job[0] / "complete.json").exists():
                    continue
                # Keep room for both independent reviews, even if all proposals pass.
                if client.chat.remaining < 3:
                    client.chat.check()
                    if client.chat.remaining < 3:
                        print("Insufficient room for a complete batch", flush=True)
                        return
                batch(client, job, frame, prior)
            break
        except Blocked as exc:
            print(model, exc.status, flush=True)
            if exc.status == "ATTEMPT_LIMIT":
                break
            if exc.status != "API_RATE_LIMITED":
                raise
    print(audit(), flush=True)
