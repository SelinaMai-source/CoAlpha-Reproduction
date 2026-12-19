"""A bounded, seven-level panel search with independent generation and scoring."""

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
from coalpha.prompts import AGENTS
from coalpha.search import Search
from coalpha.state import Blocked, digest, file_hash, freeze, read, write

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local/full_market"
HERE = Path(__file__).resolve().parent
PANEL = WORK / "development.parquet"
MODEL = "deepseek-v4.1-flash"
SCOPE = "formal:panel:full-market-01"
UNITS = {
    "open": "CNY/share",
    "high": "CNY/share",
    "low": "CNY/share",
    "close": "CNY/share",
    "volume": "shares",
    "amount": "CNY",
    "turnover": "fraction",
    "float_cap": "CNY",
}
TASK = TaskSpec(
    "method_reproduction",
    {
        k: {
            "meaning": {
                "turnover": "daily share turnover",
                "float_cap": "float market capitalization",
            }.get(k, k),
            "unit": v,
            "visible_at": "session close",
            "role": "STOCK_INPUT",
            "history": 120,
        }
        for k, v in UNITS.items()
    },
    {
        "meaning": "Explain and predict the cross-sectional rank of five-session A-share returns.",
        "costs": "gross research labels",
        "normalization": "daily ranks",
        "maturity": "open t+6 over open t+1",
        "horizon": 5,
        "role": "STOCK_FORWARD_RETURN",
    },
    ["Unadjusted daily OHLC, shares, CNY and turnover fraction."],
    ["Activity and price pressure can persist or unwind over a trading week."],
)
PLAN = {
    "model": MODEL,
    "agents": [list(x) for x in AGENTS],
    "candidates_per_agent": 3,
    "max_transport_attempts": 300,
    "seed": 724,
    "enable_llm_review": True,
    "selection_mode": "composite_percentile",
    "use_mi": False,
    "max_pool_corr": 0.60,
    "primary": 5,
    "secondary": 10,
    "train": ["2016-01-01", "2021-12-31"],
    "validation": ["2022-01-01", "2023-12-31"],
    "minimum_coverage": 0.7,
    "minimum_dates": [1100, 350],
    "minimum_abs_train_rank_ic": 0.005,
    "sign": "same nonzero primary RankIC",
    "priority": "train percentile mean of oriented IC, RankIC and RankICIR. Round robin by layer, descending score per layer.",
    "min_percentile": 0.25,
    "max_pool": 30,
    "correlation": "absolute mean daily common-pair Spearman on eligible development rows, strictly below limit",
    "direction": "train five-session RankIC sign. Multiply raw score before export.",
    "local_checks": "64 deterministic training instruments. Two independent prefix and perturbation cuts before review. Full population scoring after review.",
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
            " One stock is passed at a time. Use literal df['name'] reads only. Omit fields, they are inferred."
            " Use a single simple economic channel per factor. Include a short precise formula docstring and a"
            " specific falsifiable mechanism with expected direction. Reject disagreements between comments,"
            " formula, dimensions and mechanism. Avoid arbitrary formula stacking. Use vectorized pandas Series,"
            " plain arithmetic and fixed rolling mean, sum, std, min, max, shift or diff only. No full-sample"
            " reductions or branches, no loops, no slicing, rolling.apply, groupby, imports, arrays or callbacks."
            " Use small guards for denominators. Define window as TOTAL bars needed, counting lag and nested windows,"
            " at most 120. Return a Series named factor via .rename('factor')."
        )

    def generate(self, name, count, **kw):
        return super().generate(name, count, **kw) + (
            " Explore three different mechanisms in your assigned specialty, with different primary inputs."
            " Propose an instrument-level observable proxy when the direct input is absent. No mere parameter variants."
        )

    def quality(self, role, *args, **kw):
        message = super().quality(role, *args, **kw)
        if role == "judge_agent":
            message += " Reject a mechanism with no economic rationale, spurious complexity or any mismatch with the actual sign or calculation."
        return message


class Preflight(PanelSandbox):
    def validate_values(self, spec, frame, **opts):
        _require_local_history(spec)
        tree, _ = spec.validate(set(UNITS))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        if not ast.get_docstring(fn) or not 1 <= spec.window <= 120:
            raise ValueError("Include a precise formula docstring and a 1..120 day window")
        arg = fn.args.args[0].arg
        fields = set()
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == arg
            ):
                if not isinstance(node.slice, ast.Constant) or not isinstance(
                    node.slice.value, str
                ):
                    raise ValueError("Use only literal column reads")
                fields.add(node.slice.value)
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == arg
            ):
                raise ValueError("Use only literal column reads")
        if fields != set(spec.fields) or fields - set(UNITS):
            raise ValueError(
                "Read only declared fields by literal indexing. Omit fields from the JSON."
            )
        return super().validate_values(spec, frame, **opts)


def train_probe():
    df = pq.read_table(
        PANEL,
        columns=["date", "instrument_id", *UNITS, "tradable"],
        filters=[("date", "<=", pd.Timestamp("2021-12-31"))],
    ).to_pandas()
    names = df.loc[df.tradable].groupby("instrument_id").size()
    keep = sorted(names[names >= 1000].index, key=lambda k: digest([PLAN["seed"], k]))[:64]
    if len(keep) != 64 or df.date.max() > pd.Timestamp("2021-12-31"):
        raise ValueError("Training sample invalid")
    return (
        df[df.instrument_id.isin(keep)]
        .rename(columns={"tradable": "scope_member"})
        .reset_index(drop=True)
    )


def main():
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
        DEEPSEEK_GENERATION_BATCH_SIZE="3",
    )
    client = llm.settings(ROOT, "paper", discover=False)
    client.require_reconciled = True
    client.validation_scope = SIGNED_SCOPE
    client.attempt_limit = SIGNED_PLAN["max_transport_attempts"]
    if client.ledger.blocking_requests() or client.config.model != MODEL:
        raise RuntimeError("Check billing receipts and requested model")
    client.defer_receipts = client.ledger.unlimited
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
            "generation_batch_size": 3,
            "run_identity": digest([SIGNED_PLAN, source, agent]),
            "model": MODEL,
            "diversified": False,
            "json_mode": True,
            "preset": "full_market",
            "fitness_mode": "cross_sectional",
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
            result = engine.generate(["initial", layer, agent], agent, 3)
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
