"""A small signed study. Only 'generate' contacts the configured HTTPS gateway."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from coalpha import llm
from coalpha.contracts import TaskSpec, definition_hash
from coalpha.exchange import verify_saved
from coalpha.factor import Factor
from coalpha.panel_mining import PanelPrompts
from coalpha.parallel_checks import PanelSandbox
from coalpha.search import Search
from coalpha.state import Blocked, Ledger, digest, file_hash, freeze, lock, read
from studies.intraday_pro.dedup import MonotonicGate
from studies.intraday_pro.pace import Admission
from studies.intraday_v2.mine import check_boundary, check_inputs
from .recover import pending
from .panel import FIELDS, KEYS, LABELS, ROOT, WORK

MODEL = "deepseek-v4-pro"
SCOPE = "formal:panel:masked-pro-01"
AGENTS = [
    ("A", "overhead_supply"),
    ("B", "directional_volume"),
    ("A", "volatility_and_turnover"),
    ("B", "session_distribution"),
]
PLAN = dict(
    model=MODEL,
    scope=SCOPE,
    train=["2018-01-01", "2021-12-31"],
    validation=["2022-01-01", "2023-12-31"],
    attempts=40,
    agents=AGENTS,
    slots=2,
    pre_review_max_abs_spearman=0.90,
    minimum_coverage=0.70,
    minimum_date_fraction=0.70,
    head_floor=0.50,
    max_pool_corr=0.60,
    enforce_expected_sign=True,
    top_k=2,
)
FACTS = {
    "A": "Each row uses only the 60 exchange sessions up to and including the previous session. Numeric suffixes are trailing window sizes. prev means the last previous day. High and low are extremes. Close, volume, turnover and amount with a suffix are means.",
    "B": "Each row contains only completed same-day flows. am and pm are entire morning and afternoon. first30m and last30m are their respective opening and closing half hours. Up/down minutes compare with prior minute close, first with session open. Flat minutes belong to neither class.",
}


def task_for(channel):
    return TaskSpec(
        "method_reproduction",
        {
            k: dict(
                meaning=k.replace("_", " "),
                unit=u,
                visible_at="previous close" if channel == "A" else "session close",
                history=1,
                role="STOCK_INPUT",
            )
            for k, u in FIELDS[channel].items()
        },
        dict(
            meaning="Rank net returns from next open to the following close for stocks closing at their upper limit. Emphasize ordering within the top five.",
            costs="5 bp each side",
            normalization="daily ranks",
            horizon=2,
            maturity="second subsequent close",
            role="STOCK_FORWARD_RETURN",
        ),
        [FACTS[channel]],
        ["Trading activity may distinguish durable demand from short-lived pressure."],
    )


class MaskedPrompts(PanelPrompts):
    def __init__(self, channel):
        task = task_for(channel)
        super().__init__(task)
        self.system += " " + task.objective["meaning"]
        self.extra += (
            " "
            + FACTS[channel]
            + (
                " One sparse event per row. Use only same-row arithmetic and Series .abs() or .clip(). "
                "No shifts, rolling, ranks, aggregations, np.where, other functions or positional indexing. "
                "window=1. No imports. Omit fields arrays. Read only df['literal_field'] columns. "
                "Guard denominators. Put the exact formula in the function docstring. Specify a testable "
                "mechanism and describe why larger raw scores predict a higher (+1) or lower (-1) return. "
                "Avoid monotonic transformations of the same input. Reject inconsistent signs or units, "
                "or disagreement between computation and economic interpretation. "
                "Allowed columns and units " + str(FIELDS[channel])
            )
        )


def panel(channel, *, training):
    p = WORK / f"{channel}.parquet"
    check_boundary(p)
    if file_hash(p) != read(WORK / "inputs.json")["panels"][channel]:
        raise ValueError("Panel changed")
    cols = KEYS + list(FIELDS[channel])
    if training:
        frame = pd.read_parquet(
            p,
            columns=cols,
            filters=[("date", "<=", pd.Timestamp(PLAN["train"][1])), ("tradable", "==", True)],
        ).assign(scope_member=True)
    else:
        frame = pd.read_parquet(p, columns=cols + LABELS)
        target = frame.target.notna()
        if (
            target
            & (
                ~frame.tradable
                | frame.matured_on.isna()
                | frame.matured_on.le(frame.date)
                | frame.matured_on.gt(PLAN["validation"][1])
                | (frame.date.le(PLAN["train"][1]) & frame.matured_on.gt(PLAN["train"][1]))
            )
        ).any():
            raise ValueError("Immature label")
    if frame.empty or frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError("Invalid development keys")
    return frame.sort_values(KEYS, ignore_index=True)


class Preflight(PanelSandbox):
    def __init__(self, channel):
        super().__init__(ROOT, workers=3)
        self.channel = channel

    def validate_values(self, spec, frame, **kwargs):
        check_inputs(spec, units=FIELDS[self.channel])
        return super().validate_values(spec, frame, **kwargs)


class Cohort(MonotonicGate):
    """All agents share ranks. Every individual worker gets only its own channel."""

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
            if digest(trial) != p.stem or row["definition_hash"] != definition_hash(
                spec.registered()
            ):
                raise Blocked("CHECKPOINT_INTEGRITY", "Invalid pre-review checkpoint")
            check_inputs(spec, units=FIELDS[trial[1]])
            self.values[p.stem] = (trial[:4], self._vector(spec))
            self.decisions[p.stem] = row

    def _vector(self, spec):
        (channel,) = [k for k, u in FIELDS.items() if set(spec.fields) <= set(u)]
        frame = self.frames[channel]
        out = self.sandbox.compute(spec, frame)
        if not out[KEYS].equals(frame[KEYS]):
            raise ValueError("Rank keys differ")
        return out.set_index(KEYS).value


def live():
    env, _ = llm._env(ROOT / ".env.local")
    url = env["DEEPSEEK_BASE_URL"].rstrip("/")
    llm.validate_endpoint(url)
    if not url.startswith("https://") or env.get("COALPHA_UNLIMITED_API_BUDGET") != "1":
        raise Blocked("BLOCKED_API", "Require authorized metered HTTPS subscription")
    ledger = Ledger(WORK / "billing.sqlite3", dict(total=0, paper=0), unlimited=True)
    if ledger.blocking_requests():
        raise Blocked("API_RECONCILIATION_REQUIRED", "Unresolved masked study request")
    cfg = llm.APIConfig(
        url,
        MODEL,
        env["DEEPSEEK_API_KEY"],
        timeout=180,
        concurrency=1,
        pricing=None,
        reasoning_effort="none",
        stream=True,
    )
    client = llm.Client(cfg, ledger, "paper")
    client.validation_scope = SCOPE
    client.attempt_limit = PLAN["attempts"]
    client.require_reconciled = True

    # The gateway's read-only usage endpoint occasionally takes over 15 s.
    def meter(endpoint, key, timeout, route):
        return llm.call_http(endpoint, key, max(timeout, 60), route)

    admission = Admission(client, meter)
    admission.check()
    client.chat = admission
    return client


def contract():
    return dict(
        plan=PLAN,
        panels=read(WORK / "inputs.json")["panels"],
        tasks={k: task_for(k).as_dict() for k in FIELDS},
        prompts={k: digest(MaskedPrompts(k).extra) for k in FIELDS},
    )


def engine(channel, agent, client, frame, gate):
    keep = frame.groupby("instrument_id").size()
    ids = sorted(keep.index[keep >= 20], key=digest)[:64]
    if len(ids) != 64:
        raise ValueError("Insufficient stocks for temporal validation")
    sample = frame[frame.instrument_id.isin(ids)].reset_index(drop=True)
    return Search(
        WORK / "agents" / agent,
        client,
        MaskedPrompts(channel),
        Preflight(channel),
        {"stock": sample},
        lambda *_: {"stage": "preflight_only"},
        dict(
            model=MODEL,
            run_identity=digest([contract(), agent]),
            seed=625,
            enable_llm_review=True,
            enforce_expected_sign=True,
            deferred_fitness=True,
            diversified=False,
            preset="masked",
            fitness_mode="topk_event",
            max_pool_corr=0.60,
            use_mi=False,
            json_mode=True,
            generation_batch_size=2,
            format_corrections=0,
        ),
        task_spec=task_for(channel),
        pre_review=gate,
    )


def generate(*, offline=False):
    if (WORK / "frozen.json").exists():
        raise RuntimeError("Already frozen")
    frames = {c: panel(c, training=True) for c in FIELDS}
    pd.testing.assert_frame_equal(frames["A"][KEYS], frames["B"][KEYS])
    if Preflight("A").probe() != "VERIFIED":
        raise RuntimeError("Sandbox unavailable")
    freeze(WORK / "protocol.json", contract())
    gate = Cohort(frames)
    client = None if offline else live()
    jobs = []
    for channel, agent in AGENTS:
        search = engine(channel, agent, client, frames[channel], gate)
        verify_saved(search)
        if (
            all(
                (search.trials / f"{digest(['initial', channel, agent, i])}.json").exists()
                for i in range(PLAN["slots"])
            )
            and len(
                [
                    row
                    for row in search.all_trials()
                    if row["status"] != "REPAIR_PARENT" and type(row["trial"][3]) is int
                ]
            )
            == PLAN["slots"]
        ):
            continue
        jobs.append((channel, agent, search))
    if offline:
        print("Masked preflight passed", len(jobs), len(frames["A"]), flush=True)
        return

    def job(params):
        channel, agent, search = params
        label = ["initial", channel, agent]
        if pending(search, label, PLAN["slots"]):
            return
        results = search.generate(label, agent, PLAN["slots"])
        pending(search, label, PLAN["slots"])
        print(channel, agent, len(results), client.ledger.scope_summary(SCOPE), flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(job, jobs))
    print("Generation complete", client.ledger.scope_summary(SCOPE), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "generate", "score"])
    mode = p.parse_args().mode
    with lock(WORK / "run.lock"):
        if mode == "score":
            from .score import score

            score()
        else:
            generate(offline=mode == "check")
