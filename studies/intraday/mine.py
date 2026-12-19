"""A bounded, seven-level panel search with independent generation and scoring."""

import argparse
import ast
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from coalpha import llm
from coalpha.contracts import TaskSpec
from coalpha.panel_mining import PanelPrompts, _require_local_history
from coalpha.parallel_checks import PanelSandbox
from coalpha.prompts import AGENTS as ALL_AGENTS
from coalpha.search import Search
from coalpha.state import Blocked, digest, file_hash, freeze, read, write

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local/intraday"
HERE = Path(__file__).resolve().parent
PANEL = WORK / "development.parquet"
MODEL = "deepseek-v4.1-flash"
SCOPE = "formal:panel:intraday-01"

AGENTS = tuple(
    pair
    for pair in ALL_AGENTS
    if pair[1]
    in {
        "market_cycle",
        "volatility_regime",
        "crash_predictor",
        "tail_risk",
        "order_imbalance",
        "volume_structure",
        "reversal",
        "vol_asymmetry",
        "drawdown",
        "fractal",
        "regime_gating",
        "stability",
        "bar_shape",
        "herding",
    }
)
BASE = ["open", "high", "low", "close", "volume", "amount", "turnover"]
UNITS = {k: "CNY/share" for k in ["open", "high", "low", "close", "intraday_vwap"]}
UNITS.update(
    {
        k: "CNY"
        for k in ["amount", "first30m_amount", "am_amount", "pm_amount", "last30m_amount"]
    }
)
UNITS.update(
    {
        k: "fraction"
        for k in [
            "turnover",
            "am_ret",
            "pm_ret",
            "intraday_min_ret_std",
            "high_min_frac",
            "low_min_frac",
            "first_touch_limit_frac",
        ]
    }
)
UNITS.update(volume="shares", touch_limit_mins="minutes", close_at_limit_flag="binary")
TASK = TaskSpec(
    "method_reproduction",
    {
        k: {
            "meaning": k.replace("_", " "),
            "unit": v,
            "visible_at": "session close",
            "role": "STOCK_INPUT",
            "history": 1,
        }
        for k, v in UNITS.items()
    },
    {
        "meaning": "Rank the next open-to-open return of A-share stocks closing at the upper price limit. Emphasize the top five names.",
        "costs": "gross research labels",
        "normalization": "daily ranks",
        "maturity": "open t+2 over open t+1",
        "horizon": 1,
        "role": "STOCK_FORWARD_RETURN",
    },
    ["Sparse exchange events. Only same-day within-row information is allowed."],
    [
        "Intraday timing and activity may differentiate continuation from temporary price pressure."
    ],
)
PLAN = {
    "model": MODEL,
    "agents": [list(x) for x in AGENTS],
    "candidates_per_agent": 2,
    "max_transport_attempts": 400,
    "seed": 619,
    "enable_llm_review": True,
    "max_pool_corr": 0.60,
    "train": ["2018-01-01", "2021-12-31"],
    "validation": ["2022-01-01", "2023-12-31"],
    "minimum_coverage": 0.70,
    "minimum_date_fraction": 0.70,
    "direction": "Orient on training RankIC only. Require strictly positive oriented RankIC in each split.",
    "priority": "Descending training mean percentile of NDCG@2, daily top-five pair accuracy, RankIC and annual positive RankIC rate, then ID.",
    "correlation": "Greedy absolute mean daily common-pair Spearman on eligible 2018-23 dates, strictly below limit.",
    "task": TASK.as_dict(),
}


# The published plan and its task hash are the immutable legacy protocol.
# Only the independently scoped signed protocol can create new proposals.
SIGNED_WORK = WORK / "signed-v1"
SIGNED_HERE = HERE / "signed-v1"
SIGNED_SCOPE = SCOPE.removesuffix("-01") + "-02"
SIGNED_PLAN = PLAN | {
    "enforce_expected_sign": True,
    "deferred_fitness": True,
    "direction": "Declare expected_sign before scoring. Reject missing, zero, nonfinite or contradictory primary training RankIC. Use that declaration unchanged in validation.",
}


class MarketPrompts(PanelPrompts):
    def __init__(self):
        super().__init__(TASK)
        self.system += " " + TASK.objective["meaning"]
        self.extra += (
            " Include expected_sign as integer 1 or -1 for the raw factor's correlation"
            " with future returns. The economic mechanism must justify that direction."
            " All records are stocks closing at their daily upper limit, including repeated events. "
            "One stock per call, sparse dates. Use strictly ONE same-day row per calculation. "
            "No shifts, lookbacks, rolling, indexing positions, aggregations or future operations. "
            "window=1. Omit fields, they are inferred. At least one minute aggregate is mandatory. "
            "Use only df['column'] Series arithmetic, abs, clip, and .rename('factor'). Guard denominators. "
            "Include a concise formula docstring inside the function. Provide a testable economic mechanism "
            "with the correct expected sign. Avoid complex formulas and arbitrary constants. "
            "am_ret is morning close over open minus one, pm_ret close over morning close minus one. "
            "Minute fractions are first times as a fraction of 240. touch_limit_mins counts highs at the limit. "
            "close_at_limit_flag is constant. Inputs and units: " + str(UNITS)
        )

    def quality(self, role, *args, **kw):
        message = super().quality(role, *args, **kw)
        return (
            message
            + " Reject any mismatch between actual computation, comments, units and economic interpretation. Reject a missing economic mechanism."
        )


def check_inputs(spec):
    _require_local_history(spec)
    tree, _ = spec.validate(set(UNITS))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    if (
        not ast.get_docstring(fn)
        or spec.window != 1
        or spec.dependency != "finite"
        or spec.stock_scope != "instrument"
    ):
        raise ValueError(
            "Use a formula docstring, instrument scope, dependency finite, window 1."
        )
    fields = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript):
            if not (
                isinstance(node.value, ast.Name)
                and node.value.id == fn.args.args[0].arg
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                raise ValueError("Use only literal input columns")
            fields.add(node.slice.value)
        if isinstance(node, ast.Attribute) and node.attr not in {"abs", "clip", "rename"}:
            raise ValueError("Only same-row arithmetic, abs, clip and rename are allowed.")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id != "abs"
        ):
            raise ValueError("No reductions or indirect calls")
    if (
        fields != set(spec.fields)
        or fields - set(UNITS)
        or not (fields - set(BASE) - {"close_at_limit_flag"})
    ):
        raise ValueError(
            "Use at least one minute aggregate and only declared fields. Omit fields from JSON."
        )


class Preflight(PanelSandbox):
    def validate_values(self, spec, frame, **opts):
        check_inputs(spec)
        return super().validate_values(spec, frame, **opts)


def train_probe():
    df = pq.read_table(
        PANEL,
        columns=["date", "instrument_id", *UNITS, "tradable"],
        filters=[("date", "<=", pd.Timestamp("2021-12-31"))],
    ).to_pandas()
    names = df.loc[df.tradable].groupby("instrument_id").size()
    keep = sorted(names[names >= 20].index, key=lambda k: digest([PLAN["seed"], k]))[:64]
    if len(keep) != 64 or df.date.max() > pd.Timestamp("2021-12-31"):
        raise ValueError("Training sample invalid")
    return (
        df[df.instrument_id.isin(keep)]
        .rename(columns={"tradable": "scope_member"})
        .reset_index(drop=True)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-attempts", type=int, required=True)
    if parser.parse_args().max_attempts != SIGNED_PLAN["max_transport_attempts"]:
        parser.error("Use the registered request limit.")
    os.umask(0o077)
    SIGNED_WORK.mkdir(parents=True, exist_ok=True)
    freeze(SIGNED_HERE / "protocol.json", SIGNED_PLAN)
    os.environ.update(
        DEEPSEEK_MODEL=MODEL,
        DEEPSEEK_CONCURRENCY="4",
        DEEPSEEK_REASONING_EFFORT="none",
        DEEPSEEK_STREAM="1",
        DEEPSEEK_TIMEOUT="180",
        DEEPSEEK_GENERATION_MAX_TOKENS="4096",
        DEEPSEEK_GENERATION_BATCH_SIZE="2",
    )
    client = llm.settings(ROOT, "paper", discover=False)
    client.require_reconciled = True
    client.validation_scope = SIGNED_SCOPE
    client.attempt_limit = SIGNED_PLAN["max_transport_attempts"]
    if client.ledger.blocking_requests() or client.config.model != MODEL:
        raise RuntimeError("Check billing receipts and requested model")
    if client.ledger.unlimited:
        os.environ["COALPHA_DEFER_RECEIPTS"] = "1"
        llm.receipt_policy(client)
    if Preflight(ROOT).probe() != "VERIFIED":
        raise RuntimeError("Sandbox unavailable")
    print(
        "Preflight passed", len(AGENTS), client.ledger.scope_summary(SIGNED_SCOPE), flush=True
    )
    while not PANEL.exists():
        time.sleep(3)
    probe = train_probe()
    source = file_hash(PANEL)
    freeze(
        SIGNED_WORK / "identity.json",
        {"panel": source, "plan": digest(SIGNED_PLAN), "model": MODEL, "scope": SIGNED_SCOPE},
    )

    def job(pair):
        layer, agent = pair
        folder = SIGNED_WORK / "agents" / agent

        def terminal_slots():
            count = 0
            for path in (folder / "trials").glob("*.json"):
                row = read(path)
                if (
                    row["status"] != "REPAIR_PARENT"
                    and len(row["trial"]) > 3
                    and type(row["trial"][3]) is int
                ):
                    count += 1
            return count

        if terminal_slots() == SIGNED_PLAN["candidates_per_agent"]:
            return
        opts = {
            "seed": SIGNED_PLAN["seed"],
            "generation_max_tokens": 4096,
            "generation_batch_size": 2,
            "run_identity": digest([SIGNED_PLAN, source, agent]),
            "model": MODEL,
            "diversified": False,
            "json_mode": True,
            "preset": "intraday",
            "fitness_mode": "topk_event",
            "use_mi": False,
            "max_pool_corr": 0.60,
            "enable_llm_review": True,
            "enforce_expected_sign": True,
            "deferred_fitness": True,
            "selection_mode": "composite_percentile",
            "format_corrections": 1,
        }
        engine = Search(
            SIGNED_WORK / "agents" / agent,
            client,
            MarketPrompts(),
            Preflight(ROOT, workers=4),
            {"stock": probe},
            lambda spec, values: {"stage": "preflight_only"},
            opts,
            task_spec=TASK,
        )
        try:
            result = engine.generate(
                ["initial", layer, agent], agent, SIGNED_PLAN["candidates_per_agent"]
            )
            interrupted = folder / "interrupted.json"
            if (
                interrupted.is_file()
                and terminal_slots() == SIGNED_PLAN["candidates_per_agent"]
            ):
                interrupted.rename(folder / "resumed.json")
            print(
                layer,
                agent,
                "cleared",
                len(result),
                client.ledger.scope_summary(SIGNED_SCOPE),
                flush=True,
            )
        except Blocked as exc:
            print(layer, agent, exc.status, flush=True)
            write(SIGNED_WORK / "agents" / agent / "interrupted.json", {"status": exc.status})
            if exc.status not in {
                "BLOCKED_API",
                "API_RATE_LIMITED",
                "API_REQUEST_FAILED",
                "FORMAL_REQUEST_LIMIT",
            }:
                raise

    by_round = []
    for i in range(7):
        for layer in dict.fromkeys(a for a, _ in AGENTS):
            members = [p for p in AGENTS if p[0] == layer]
            if i < len(members):
                by_round.append(members[i])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(job, by_round))
    print("Finished", client.ledger.scope_summary(SIGNED_SCOPE), flush=True)


if __name__ == "__main__":
    main()
