"""Two disjoint vocabularies, one training-only monotonicity gate and isolated ledgers."""

import argparse
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from math import ceil

import pandas as pd
from coalpha import llm
from coalpha.contracts import TaskSpec, definition_hash, source_hash
from coalpha.exchange import verify_saved
from coalpha.factor import Factor
from coalpha.micro_panel import require
from coalpha.panel_mining import PanelPrompts
from coalpha.parallel_checks import PanelSandbox
from coalpha.search import Search
from coalpha.state import Blocked, Ledger, digest, file_hash, freeze, lock, read
from studies.intraday_pro.dedup import MonotonicGate
from studies.intraday_pro.pace import Admission, capacity
from studies.intraday_v2.mine import check_boundary, check_inputs

from .panel import FIELDS, KEYS, LABELS, ROOT, WORK

PRO = "deepseek-v4-pro"
FLASH = "deepseek-v4.1-flash"
JOBS = {
    PRO: [
        ("A", "premium_memory_supply", 1),
        ("B", "directional_turnover", 2),
        ("A", "compression_breakout", 2),
        ("B", "tail_flow", 2),
    ],
    FLASH: [
        ("B", "absorption_and_decay", 2),
        ("A", "overhead_compression", 1),
        ("B", "lagged_flow_divergence", 1),
        ("A", "conditional_premium", 1),
    ],
}
PLAN = {
    "train": ["2018-01-01", "2021-12-31"],
    "validation": ["2022-01-01", "2023-12-31"],
    "attempts": 40,
    "jobs": JOBS,
    "enforce_expected_sign": True,
    "pre_review_max_abs_spearman": 0.90,
    "head_floor": 0.505,
    "max_pool_corr": 0.60,
    "min_coverage": 0.70,
    "top_k": 2,
    "training_weights": {"head_pair_accuracy": 0.45, "ndcg_at_2": 0.45, "rank_ic": 0.10},
    "limit": 4,
}
FACTS = {
    "A": "Only prior exchange sessions T-60 through T-1. Compare premium memory (both prior upper-limit close and following open strictly inside that history), overhead supply, volatility compression and past limit frequency. Suffixes give window sizes. prev means T-1.",
    "B": "Completed current session only except prev_main_flow and prev_retail_flow which are prior-session fractions, neutral zero when unpublished. Never rely on these sparse lagged fields alone. am and pm denote morning and afternoon. Up/down minutes compare with previous close, first with session open. Use directional asymmetry or diminishing turnover within the final 30 minutes at the price limit.",
}


def task_for(channel):
    return TaskSpec(
        "method_reproduction",
        {
            k: {
                "meaning": k.replace("_", " "),
                "unit": u,
                "history": 1,
                "role": "STOCK_INPUT",
                "visible_at": "previous close"
                if channel == "A" or k.startswith("prev_")
                else "session close",
            }
            for k, u in FIELDS[channel].items()
        },
        {
            "meaning": "Among equities closing at the daily upper limit for the first time after a non-limit session, predict net return from next open to following close. Distinguish sustained demand among the same-day top five high-attention events. Prioritize top-five pair accuracy and NDCG@2.",
            "costs": "5 bp each side",
            "normalization": "daily ranks",
            "horizon": 2,
            "maturity": "second subsequent close",
            "role": "STOCK_FORWARD_RETURN",
        },
        [FACTS[channel]],
        ["Demand persistence may distinguish otherwise similar leaders."],
    )


class HeadPrompts(PanelPrompts):
    def __init__(self, channel):
        task = task_for(channel)
        super().__init__(task)
        self.system += " " + task.objective["meaning"]
        self.extra += (
            " "
            + FACTS[channel]
            + " Avoid generic reversal for laggards. Explain differentiation and liquidity absorption "
            "within Top1-Top5, with a falsifiable mechanism and expected_sign 1 or -1 on the raw score. "
            "Only one same-row event at a time. Use df['literal'] Series arithmetic, .abs() or .clip(). "
            "No shifts, rolling, aggregates, imports, ranks, indexing, other functions or future inputs. "
            "Use window=1, dependency finite, instrument scope. Guard denominators. Omit fields. "
            "Include an exact one-line formula docstring agreeing with code, signs and units. "
            "Use unique ideas per slot. Allowed columns and units " + str(FIELDS[channel])
        )

    def quality(self, *args, **kwargs):
        return super().quality(*args, **kwargs) + (
            " Reject inconsistent units, docstrings or direction, and explanations limited to weak laggards."
        )


def contract():
    return {
        "plan": PLAN,
        "panels": read(WORK / "inputs.json")["panels"],
        "tasks": {k: task_for(k).as_dict() for k in FIELDS},
        "prompts": {k: digest(HeadPrompts(k).extra) for k in FIELDS},
    }


def panel(channel, *, training):
    path = WORK / f"{channel}.parquet"
    check_boundary(path)
    require(file_hash(path) == read(WORK / "inputs.json")["panels"][channel], "Panel changed")
    columns = KEYS + list(FIELDS[channel])
    if training:
        data = pd.read_parquet(
            path,
            columns=columns,
            filters=[("date", "<=", pd.Timestamp(PLAN["train"][1])), ("tradable", "==", True)],
        ).assign(scope_member=True)
    else:
        data = pd.read_parquet(path, columns=columns + LABELS)
        invalid = (
            ~data.tradable
            | data.matured_on.isna()
            | data.matured_on.le(data.date)
            | data.matured_on.gt(PLAN["validation"][1])
            | (data.date.le(PLAN["train"][1]) & data.matured_on.gt(PLAN["train"][1]))
        )
        require(not (invalid & data.target.notna()).any(), "Immature outcome")
    require(
        len(data)
        and not data.duplicated(KEYS).any()
        and not data[KEYS].isna().any().any()
        and data.date.ge(PLAN["train"][0]).all(),
        "Invalid event keys",
    )
    return data.sort_values(KEYS, ignore_index=True)


class Preflight(PanelSandbox):
    def __init__(self, channel):
        super().__init__(ROOT, workers=3)
        self.channel = channel

    def validate_values(self, spec, frame, **kwargs):
        check_inputs(spec, units=FIELDS[self.channel])
        return super().validate_values(spec, frame, **kwargs)


class Cohort(MonotonicGate):
    def __init__(self, frames):
        super().__init__(
            None,
            PanelSandbox(ROOT),
            PLAN["pre_review_max_abs_spearman"],
            directory=WORK / "checks",
        )
        self.frames = frames
        for p in sorted((self.directory / "checks").glob("*.json")):
            row = read(p)
            spec = Factor.from_dict(row["definition"], enforce_expected_sign=True)
            trial = row["trial"]
            require(
                digest(trial) == p.stem
                and row["definition_hash"] == definition_hash(spec.registered()),
                "Invalid pre-review checkpoint",
            )
            check_inputs(spec, units=FIELDS[trial[1]])
            self.values[p.stem] = (trial[:4], self._vector(spec))
            self.decisions[p.stem] = row

    def _vector(self, spec):
        (channel,) = [k for k, u in FIELDS.items() if set(spec.fields) <= set(u)]
        frame = self.frames[channel]
        out = self.sandbox.compute(spec, frame)
        require(out[KEYS].equals(frame[KEYS]), "Rank keys changed")
        return out.set_index(KEYS).value


def scope(model):
    return "formal:panel:head-focus-01-" + model


def attempts(model):
    path = WORK / model / "billing.sqlite3"
    if not path.exists():
        return 0
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        return db.execute("SELECT count(*) FROM requests").fetchone()[0]


def unit_price(report, model):
    # Round historical mean unit prices up to the next half unit.
    row = next((r for r in report["model_stats"] if r["model"] == model), None)
    if not row or not row["requests"] or row["actual_cost"] <= 0:
        raise Blocked("BLOCKED_API", "No model-specific usage history")
    return ceil(2 * row["actual_cost"] / row["requests"]) / 2


def allowed(report, model):
    remaining = capacity(report, model)
    price = unit_price(report, model)
    counters = report["subscription"]
    for key in ("daily", "weekly", "monthly"):
        gap = counters[key + "_limit_usd"] - counters[key + "_usage_usd"]
        remaining = min(remaining, int(gap // price))
    return remaining


def conservative(report, today, count, directory):
    """Charge the larger of meter usage and the receipt-based lower bound to each window."""
    counters = report["subscription"].copy()
    last = max((item["date"] for item in report.get("daily_usage", [])), default=None)
    if last != today and counters["daily_usage_usd"] > 0:
        raise Blocked("STALE_METER", "Daily meter has not rolled over")
    path = directory / (today + ".json")
    prices = {m: unit_price(report, m) for m in JOBS}
    if not path.exists():
        freeze(path, {"counters": counters, "count": count, "prices": prices})
    anchor = read(path)
    if any(count[m] < anchor["count"][m] for m in JOBS):
        raise Blocked("CHECKPOINT_INTEGRITY", "Transport counter decreased")
    consumed = sum(
        (count[m] - anchor["count"][m]) * max(prices[m], anchor["prices"][m]) for m in JOBS
    )
    for span in ("daily", "weekly", "monthly"):
        name = span + "_usage_usd"
        counters[name] = max(counters[name], anchor["counters"][name] + consumed)
    return report | {"subscription": counters}


class Metered(Admission):
    def check(self):
        cfg = self.client.config
        if not cfg.endpoint.startswith("https://") or cfg.model not in JOBS:
            raise Blocked("BLOCKED_MODEL", "Unexpected gateway or model")
        usage = self.usage(cfg.endpoint, cfg.key, 75, "/usage")
        capacity(usage, cfg.model)
        today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
        usage = conservative(usage, today, {m: attempts(m) for m in JOBS}, WORK / "meter")
        if cfg.model == FLASH and allowed(usage, PRO) > 0:
            raise Blocked("PRO_AVAILABLE", "Fallback requires insufficient Pro room")
        self.remaining = allowed(usage, cfg.model)
        print(
            cfg.model,
            "meter",
            usage["subscription"]["daily_usage_usd"],
            "additional calls before recheck",
            self.remaining,
            flush=True,
        )
        if self.remaining < 1:
            raise Blocked("API_RATE_LIMITED", "No room for model")


def live(model):
    env, _ = llm._env(ROOT / ".env.local")
    url = env["DEEPSEEK_BASE_URL"].rstrip("/")
    llm.validate_endpoint(url)
    require(
        url.startswith("https://") and env.get("COALPHA_UNLIMITED_API_BUDGET") == "1",
        "Authorized metered HTTPS subscription required",
    )
    ledger = Ledger(WORK / model / "billing.sqlite3", {"total": 0, "paper": 0}, unlimited=True)
    require(not ledger.blocking_requests(), "Reconciliation required")
    cfg = llm.APIConfig(
        url,
        model,
        env["DEEPSEEK_API_KEY"],
        timeout=180,
        concurrency=1,
        pricing=None,
        reasoning_effort="none",
        stream=True,
    )
    client = llm.Client(cfg, ledger, "paper")
    client.validation_scope = scope(model)
    client.attempt_limit = PLAN["attempts"] - sum(attempts(m) for m in JOBS if m != model)
    client.require_reconciled = True
    client.chat = Metered(client, llm.call_http)
    client.chat.check()
    return client


def restore(model, receipt):
    """An existing step is replayed only from a verified payload from its own ledger."""
    key = receipt["request_hash"]
    with sqlite3.connect(f"file:{WORK / model / 'billing.sqlite3'}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT metadata,content FROM requests WHERE key=? AND state='done'", (key,)
        ).fetchall()
    require(len(rows) == 1, "Missing or ambiguous receipt")
    meta, payload = map(json.loads, rows[0])
    require(
        receipt["model"] == receipt["model_requested"] == meta["model"] == model
        and receipt["response_id"] == meta["response_id"]
        and meta["request_hash"] == key
        and receipt["response_sha256"] == source_hash(payload["text"])
        and meta["validation_scope"] == scope(model),
        "Corrupt receipt",
    )
    return payload, meta


class ResumableSearch(Search):
    def ask(self, label, prompt, **kwargs):
        identity = [self.out.name, self.config["run_identity"], label]
        path = self.request_dir / (digest(identity) + ".json")
        if path.exists():
            receipt = read(path)
            require(
                receipt["step"] == label
                and receipt["prompt_sha256"] == digest(prompt)
                and receipt["task_hash"] == self.task_spec.hash,
                "Prompt changed on resume",
            )
            payload, meta = restore(self.config["model"], receipt)
            require(payload["complete"], "Incomplete saved reply")
            return payload["text"], meta
        if self.client is None:
            raise Blocked("OFFLINE", "Saved payloads only")
        return super().ask(label, prompt, **kwargs)


def engine(model, channel, agent, client, frame, gate):
    keep = frame.groupby("instrument_id").size()
    ids = sorted(keep.index[keep >= 10], key=digest)[:96]
    require(len(ids) == 96, "Insufficient stocks for temporal validation")
    sample = frame[frame.instrument_id.isin(ids)].reset_index(drop=True)
    return ResumableSearch(
        WORK / model / "agents" / agent,
        client,
        HeadPrompts(channel),
        Preflight(channel),
        {"stock": sample},
        lambda *_: {"stage": "preflight_only"},
        {
            "model": model,
            "run_identity": digest([contract(), agent]),
            "seed": 625,
            "enable_llm_review": True,
            "enforce_expected_sign": True,
            "deferred_fitness": True,
            "diversified": False,
            "preset": "masked",
            "fitness_mode": "topk_event",
            "max_pool_corr": 0.60,
            "use_mi": False,
            "json_mode": True,
            "generation_batch_size": 2,
            "format_corrections": 0,
        },
        task_spec=task_for(channel),
        pre_review=gate,
    )


def generate(offline):
    require(
        not (WORK / "frozen.json").exists() and not (WORK / "validation_seal.json").exists(),
        "Study is frozen",
    )
    frames = {k: panel(k, training=True) for k in FIELDS}
    pd.testing.assert_frame_equal(frames["A"][KEYS], frames["B"][KEYS])
    require(Preflight("A").probe() == "VERIFIED", "Sandbox unavailable")
    freeze(WORK / "protocol.json", contract())
    gate = Cohort(frames)
    print("Training events", len(frames["A"]), flush=True)
    for model, jobs in JOBS.items():
        try:
            client = None if offline else live(model)
            for channel, agent, count in jobs:
                search = engine(model, channel, agent, client, frames[channel], gate)
                verify_saved(search)
                label = ["initial", channel, agent]
                if offline:
                    # Reproduce and validate the saved generation without new review calls.
                    if (search.out / "batches" / (digest(label) + ".json")).exists():
                        search.check = lambda *_: {"status": "OFFLINE"}
                        search.generate(label, agent, count)
                    continue
                if all(
                    (search.trials / f"{digest(label + [slot])}.json").exists()
                    for slot in range(count)
                ) and not any(x["status"] == "REPAIR_PARENT" for x in search.all_trials()):
                    continue
                search.generate(["initial", channel, agent], agent, count)
                print(
                    model, channel, agent, client.ledger.scope_summary(scope(model)), flush=True
                )
            if not offline:
                from .evolve import evolve

                evolve(model, frames, gate, client)
                break
        except Blocked as exc:
            print(model, exc.status, attempts(model), flush=True)
            if exc.status != "API_RATE_LIMITED":
                raise
            if sum(attempts(m) for m in JOBS) >= PLAN["attempts"]:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "generate"))
    with lock(WORK / "run.lock"):
        generate(parser.parse_args().mode == "check")
