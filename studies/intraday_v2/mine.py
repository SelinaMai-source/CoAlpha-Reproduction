"""A bounded, seven-level panel search with independent generation and scoring."""

import argparse
import ast
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from coalpha import llm
from coalpha.contracts import TaskSpec
from coalpha.exchange import verify_saved
from coalpha.panel_mining import PanelPrompts, _require_local_history
from coalpha.parallel_checks import PanelSandbox
from studies.intraday.mine import AGENTS, BASE
from coalpha.search import Search
from coalpha.state import Blocked, digest, file_hash, freeze, read, write

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local/micro_v2"
HERE = Path(__file__).resolve().parent
PANEL = WORK / "dev.parquet"
MODEL = "deepseek-v4.1-flash"
SCOPE = "formal:panel:micro-v2"

UNITS = {k: "CNY/share" for k in ("open", "high", "low", "close", "intraday_vwap", "min_after_first_limit_low")}
UNITS.update({k: "CNY" for k in (
    "amount", "first30m_amount", "last30m_amount", "after_first_limit_amount",
    "pre_limit_10m_amount", "up_min_amount", "down_min_amount")})
UNITS.update({k: "minutes" for k in ("touch_limit_mins", "non_limit_mins_after_first", "mins_3pct_to_limit")})
UNITS.update(volume="shares", seal_first30m_vol="shares", seal_last30m_vol="shares",
             turnover="fraction", first_touch_limit_frac="fraction")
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
        "meaning": "Rank the net return from next open to the following close of A-share stocks closing at the upper price limit. Emphasize the top five names.",
        "costs": "5 bp per side on entry and exit",
        "normalization": "daily ranks",
        "maturity": "close t+2 over open t+1",
        "horizon": 2,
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
    "candidates_per_agent": 4,
    "max_transport_attempts": 300,
    "seed": 620,
    "enable_llm_review": True,
    "max_pool_corr": 0.60,
    "train": ["2018-01-01", "2021-12-31"],
    "validation": ["2022-01-01", "2023-12-31"],
    "minimum_coverage": 0.70,
    "minimum_date_fraction": 0.70,
    "enforce_expected_sign": True,
    "deferred_fitness": True,
    "head_pair_floor_exclusive": 0.50,
    "pool_cap": 10,
    "direction": "Declared before scoring. Positive signed RankIC and top-five pair accuracy above 0.5 in both splits.",
    "priority": "Descending training mean percentile of NDCG@2, daily top-five pair accuracy, RankIC and annual positive RankIC rate, then ID.",
    "correlation": "Greedy absolute mean daily common-pair Spearman on eligible 2018-23 dates, strictly below limit.",
    "task": TASK.as_dict(),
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
            "Diversify among post-touch absorption, price recovery, time to ignition, late leakage and flow asymmetry. "
            "Use the new activity or timing fields rather than general daily returns. "
            "A touch means a minute high at the daily limit. First touch fraction uses 240 trading minutes. "
            "All events close at the limit. The 3 percent timing field measures trading minutes. "
            "Inputs and units: " + str(UNITS)
        )

    def quality(self, role, *args, **kw):
        message = super().quality(role, *args, **kw)
        return (
            message
            + " Reject any mismatch between actual computation, comments, units and economic interpretation. Reject a missing economic mechanism."
        )


def check_inputs(spec, *, units=None):
    units = UNITS if units is None else units
    _require_local_history(spec)
    tree, _ = spec.validate(set(units))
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
    # Permit the unary pointwise transform only, never its out/where variants.
    unary_log = {
        call.func for call in ast.walk(fn)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr == "log1p" and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "np" and len(call.args) == 1 and not call.keywords
    }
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
            if node not in unary_log:
                raise ValueError("Only same-row arithmetic, np.log1p, abs, clip and rename are allowed.")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id != "abs"
        ):
            raise ValueError("No reductions or indirect calls")
    if (
        fields != set(spec.fields)
        or fields - set(units)
        or not (fields - set(BASE))
    ):
        raise ValueError(
            "Use at least one minute aggregate and only declared fields. Omit fields from JSON."
        )


class Preflight(PanelSandbox):
    def validate_values(self, spec, frame, **opts):
        check_inputs(spec)
        return super().validate_values(spec, frame, **opts)


def check_boundary(path):
    # Refuse mixed-period sources before reading observations or hashing the file.
    pf = pq.ParquetFile(path)
    col = pf.schema.names.index("date")
    for n in range(pf.num_row_groups):
        stats = pf.metadata.row_group(n).column(col).statistics
        if not stats or not stats.has_min_max or stats.null_count or not (
            pd.Timestamp("2018-01-01") <= pd.Timestamp(stats.min)
            <= pd.Timestamp(stats.max) <= pd.Timestamp("2023-12-31")
        ):
            raise ValueError("Physical panel cutoff violated")


def train_probe():
    check_boundary(PANEL)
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


def _finished(folder, pair, count):
    """Also close an interruption between the last trial write and marker rename."""
    slots = set()
    for path in (folder / "trials").glob("*.json"):
        row = read(path)
        trial = row["trial"]
        if (row["status"] != "REPAIR_PARENT" and len(trial) >= 4
                and trial[:3] == ["initial", *pair] and type(trial[3]) is int):
            slots.add(trial[3])
    if slots != set(range(count)):
        return False
    interrupted = folder / "interrupted.json"
    if interrupted.is_file():
        interrupted.rename(folder / "resumed.json")
    return True


def _pending_review(folder):
    """Resume a paid partial review before new workers can claim the same ranks."""
    return any(
        not (folder / "trials" / f"{read(path)['candidate_id']}.json").is_file()
        for path in (folder / "reviews").glob("*.json")
    )


def main(*, pre_review_factory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-attempts", type=int, required=True)
    if parser.parse_args().max_attempts != PLAN["max_transport_attempts"]:
        parser.error("Use the registered request limit.")
    os.umask(0o077)
    WORK.mkdir(parents=True, exist_ok=True)
    freeze(HERE / "protocol.json", PLAN)
    os.environ.update(
        DEEPSEEK_MODEL=MODEL,
        DEEPSEEK_CONCURRENCY="4",
        DEEPSEEK_REASONING_EFFORT="none",
        DEEPSEEK_STREAM="1",
        DEEPSEEK_TIMEOUT="180",
        DEEPSEEK_GENERATION_MAX_TOKENS="4096",
        DEEPSEEK_GENERATION_BATCH_SIZE="4",
    )
    client = llm.settings(ROOT, "paper", discover=False)
    client.require_reconciled = True
    client.validation_scope = SCOPE
    client.attempt_limit = PLAN["max_transport_attempts"]
    if client.ledger.blocking_requests() or client.config.model != MODEL:
        raise RuntimeError("Check billing receipts and requested model")
    if client.ledger.unlimited:
        os.environ["COALPHA_DEFER_RECEIPTS"] = "1"
        llm.receipt_policy(client)
    if Preflight(ROOT).probe() != "VERIFIED":
        raise RuntimeError("Sandbox unavailable")
    print(
        "Preflight passed", len(AGENTS), client.ledger.scope_summary(SCOPE), flush=True
    )
    if not PANEL.is_file():
        raise FileNotFoundError(PANEL)
    probe = train_probe()
    source = file_hash(PANEL)
    freeze(
        WORK / "identity.json",
        {"panel": source, "plan": digest(PLAN), "model": MODEL, "scope": SCOPE},
    )

    # One cohort across all workers, restored before even the first batch resumes.
    pre_review = pre_review_factory() if pre_review_factory is not None else None

    def job(pair):
        layer, agent = pair
        folder = WORK / "agents" / agent

        opts = {
            "seed": PLAN["seed"],
            "generation_max_tokens": 4096,
            "generation_batch_size": 4,
            "run_identity": digest([PLAN, source, agent]),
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
            WORK / "agents" / agent,
            client,
            MarketPrompts(),
            Preflight(ROOT, workers=4),
            {"stock": probe},
            lambda spec, values: {"stage": "preflight_only"},
            opts,
            task_spec=TASK,
            pre_review=pre_review,
        )
        if pre_review is not None:
            verify_saved(engine)
        if _finished(folder, pair, PLAN["candidates_per_agent"]):
            return
        try:
            result = engine.generate(
                ["initial", layer, agent], agent, PLAN["candidates_per_agent"]
            )
            _finished(folder, pair, PLAN["candidates_per_agent"])
            print(
                layer,
                agent,
                "cleared",
                len(result),
                client.ledger.scope_summary(SCOPE),
                flush=True,
            )
        except Blocked as exc:
            print(layer, agent, exc.status, flush=True)
            write(WORK / "agents" / agent / "interrupted.json", {"status": exc.status})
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
    if pre_review is not None:
        # A partial review can predate the shared pre-review cache.
        for pair in by_round.copy():
            if _pending_review(WORK / "agents" / pair[1]):
                job(pair)
                by_round.remove(pair)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(job, by_round))
    print("Finished", client.ledger.scope_summary(SCOPE), flush=True)


if __name__ == "__main__":
    main()
