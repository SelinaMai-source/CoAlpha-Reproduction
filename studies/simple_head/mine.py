"""Independent short-form search. The check command never constructs a live client."""

import pandas as pd
import pyarrow.parquet as pq
from coalpha.contracts import TaskSpec, definition_hash
from coalpha.factor import Factor
from coalpha.micro_panel import require
from coalpha.panel_mining import PanelPrompts
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import Blocked, digest, file_hash, freeze, read
from studies.intraday_pro.dedup import MonotonicGate

from .envelope import recover
from .panel import END, FIELDS, KEYS, LABELS, ROOT, START, VISIBLE, WORK
from .provider import FLASH, LIMIT, MODELS, PRO, ReplaySearch, audit, live, used
from .rules import ALLOWED, RULE, LocalGate, check_formula

JOBS = {
    PRO: [
        ("A", "response_memory"),
        ("B", "directional_participation"),
        ("A", "historical_trading_range"),
        ("B", "directional_cost"),
    ],
    FLASH: [("A", "fallback_memory"), ("B", "fallback_asymmetry")],
}
PLAN = {
    "jobs": JOBS,
    "slots_per_agent": 2,
    "maximum_calls": LIMIT,
    "train": [START, "2021-12-31"],
    "validation": ["2022-01-01", END],
    "enforce_expected_sign": True,
    "pre_review_max_abs_spearman": 0.85,
    "pool_correlation_strict": 0.60,
    "minimum_coverage": 0.70,
    "head_floor_exclusive": 0.505,
    "weights": {"head_pair_accuracy": 0.45, "ndcg_at_2": 0.45, "rank_ic": 0.10},
    "one_training_mutation_per_channel": True,
    "exports": "all passing mutually distinct signals plus the historical reassessment",
    "historical_comparator": "6dada59b",
}
NOTES = {
    "A": "Only historical observations through T-1. Each 60 or 120 session memory requires both the limit close and its following opening to be strictly inside the window. Prior premium is a fractional return, zero if absent.",
    "B": "Only shares and CNY traded during upward and downward minutes in the just completed session. Flat minutes are absent. For a balance ratio use a sum of corresponding nonnegative inputs. Both may be zero on a flat session. Never divide by an unguarded single directional bucket.",
}


def task(channel):
    return TaskSpec(
        "method_reproduction",
        {
            k: {
                "meaning": k.replace("_", " "),
                "unit": u,
                "visible_at": VISIBLE[channel][k],
                "history": 1,
                "role": "STOCK_INPUT",
            }
            for k, u in FIELDS[channel].items()
        },
        {
            "meaning": "Distinguish durable demand among the most watched top five stocks on a day of first upper-limit closes following normal unpaused non-limit sessions. Rank returns from next open to the following close. Prioritize Top-5 pair accuracy and NDCG@2.",
            "costs": "5 bp each side",
            "normalization": "daily ranks",
            "horizon": 2,
            "maturity": "second subsequent close",
            "role": "STOCK_FORWARD_RETURN",
        },
        [NOTES[channel]],
        ["Leaders may differ in historical resilience or intraday participation."],
    )


class Prompts(PanelPrompts):
    def __init__(self, channel):
        spec = task(channel)
        super().__init__(spec)
        self.system += " " + spec.objective["meaning"]
        self.extra += (
            " "
            + NOTES[channel]
            + " "
            + RULE
            + " Avoid generic laggard reversal. Give different mechanisms for separating Top1–Top5 leaders. "
            "One same-row calculation only. Window 1, finite dependency, instrument scope, close clock. "
            "Omit fields. Explain the score direction and units in the mechanism. "
            "Reject a mismatch between the formula, rationale, code and declared sign. Allowed fields "
            + str(FIELDS[channel])
        )


def checked_path(channel):
    path = WORK / (channel + ".parquet")
    manifest = read(WORK / "inputs.json")
    require(
        manifest["units"][channel] == FIELDS[channel]
        and set(FIELDS[channel]) == ALLOWED[channel],
        "Unexpected vocabulary",
    )
    pf = pq.ParquetFile(path)
    require(
        set(pf.schema.names) == set(KEYS + LABELS + list(FIELDS[channel])),
        "Unexpected physical columns",
    )
    i = pf.schema.names.index("date")
    for j in range(pf.num_row_groups):
        bounds = pf.metadata.row_group(j).column(i).statistics
        require(
            bounds
            and bounds.has_min_max
            and not bounds.null_count
            and pd.Timestamp(START)
            <= pd.Timestamp(bounds.min)
            <= pd.Timestamp(bounds.max)
            <= pd.Timestamp(END),
            "Physical time boundary",
        )
    require(file_hash(path) == manifest["panels"][channel], "Panel hash mismatch")
    return path


def load(channel, *, fields=True, labels=False, train=True):
    path = checked_path(channel)
    columns = KEYS + (list(FIELDS[channel]) if fields else []) + (LABELS if labels else [])
    constraints = [("date", "<=", pd.Timestamp(PLAN["train"][1])), ("tradable", "==", True)]
    data = pd.read_parquet(path, columns=columns, filters=constraints if train else None)
    require(
        len(data) and not data.duplicated(KEYS).any() and not data[KEYS].isna().any().any(),
        "Invalid event identity",
    )
    if labels:
        valid = data.target.notna()
        invalid = ~data.tradable | data.matured_on.isna() | data.matured_on.le(data.date)
        invalid |= data.matured_on.gt(END) | (
            data.date.le(PLAN["train"][1]) & data.matured_on.gt(PLAN["train"][1])
        )
        require(not (valid & invalid).any(), "Immature outcome")
    if fields and not labels:
        data["scope_member"] = True
    return data.sort_values(KEYS, ignore_index=True)


def historical():
    folder = ROOT / ".local/review_6d"
    row = read(folder / "manifest.json")
    require(
        row == read(ROOT / "studies/review_6d/evidence.json")
        and row["short_id"] == PLAN["historical_comparator"]
        and row["file"] == "6dada59b.parquet"
        and row["oriented"]
        and row["expected_sign"] == -1,
        "Unverified historical comparator",
    )
    path = folder / row["file"]
    require(file_hash(path) == row["sha256"], "Historical values changed")
    return row, path


def contract():
    return {
        "plan": PLAN,
        "panels": read(WORK / "inputs.json")["panels"],
        "tasks": {c: task(c).as_dict() for c in FIELDS},
        "prompts": {c: digest(Prompts(c).extra) for c in FIELDS},
        "historical_sha256": historical()[0]["sha256"],
        "rules": file_hash(ROOT / "studies/simple_head/rules.py"),
    }


class Cohort(MonotonicGate):
    def __init__(self, frames):
        super().__init__(
            None,
            PanelSandbox(ROOT),
            PLAN["pre_review_max_abs_spearman"],
            directory=WORK / "screen",
        )
        self.frames = frames
        prior, path = historical()
        vec = (
            pd.read_parquet(
                path,
                columns=KEYS + ["value"],
                filters=[("date", "<=", pd.Timestamp(PLAN["train"][1]))],
            )
            .set_index(KEYS)
            .value
        )
        self.values[prior["id"]] = (
            ["historical"],
            vec.reindex(frames["A"].set_index(KEYS).index),
        )
        for path in sorted((self.directory / "checks").glob("*.json")):
            row = read(path)
            trial = row["trial"]
            spec = Factor.from_dict(row["definition"], enforce_expected_sign=True)
            check_formula(spec, trial[1])
            require(
                path.stem == digest(trial)
                and definition_hash(spec.registered()) == row["definition_hash"],
                "Changed monotonicity checkpoint",
            )
            self.values[path.stem] = (trial[:4], self._vector(spec))
            self.decisions[path.stem] = row

    def _vector(self, spec):
        (channel,) = [c for c, v in ALLOWED.items() if set(spec.fields) <= v]
        frame = self.frames[channel]
        out = self.sandbox.compute(spec, frame)
        require(out[KEYS].equals(frame[KEYS]), "Misaligned training vector")
        return out.set_index(KEYS).value


def engine(model, channel, agent, client, frames, cohort):
    data = frames[channel]
    counts = data.groupby("instrument_id").size()
    names = sorted(counts.index[counts >= 10], key=digest)[:96]
    require(len(names) == 96, "Insufficient stocks for causal preflight")
    probe = data[data.instrument_id.isin(names)].reset_index(drop=True)
    return ReplaySearch(
        WORK / model / "agents" / agent,
        client,
        Prompts(channel),
        LocalGate(channel),
        {"stock": probe},
        lambda *_: {"stage": "preflight_only"},
        {
            "model": model,
            "run_identity": digest([contract(), agent]),
            "seed": 627,
            "enable_llm_review": True,
            "enforce_expected_sign": True,
            "deferred_fitness": True,
            "diversified": False,
            "preset": "simple_head",
            "fitness_mode": "topk_event",
            "max_pool_corr": None,
            "use_mi": False,
            "json_mode": True,
            "generation_batch_size": 2,
            "format_corrections": 0,
        },
        task_spec=task(channel),
        pre_review=cohort,
    )


def generate(offline=False):
    require(not (WORK / "validation_seal.json").exists(), "Validation already started")
    frames = {c: load(c) for c in FIELDS}
    pd.testing.assert_frame_equal(frames["A"][KEYS], frames["B"][KEYS])
    require(PanelSandbox(ROOT).probe() == "VERIFIED", "Sandbox unavailable")
    protocol = contract()
    freeze(WORK / "search_protocol.json", protocol)
    if not offline:
        registered = read(ROOT / "studies/simple_head/evidence/protocol.json")
        require(digest(registered) == digest(protocol), "Public registration changed")
    audit()
    cohort = Cohort(frames)
    print("Eligible training events", len(frames["A"]), flush=True)
    for model in MODELS:
        try:
            client = None if offline else live(model)
            for channel, agent in JOBS[model]:
                search = engine(model, channel, agent, client, frames, cohort)
                label = ["initial", channel, agent]
                if offline:
                    continue
                slots = PLAN["slots_per_agent"]
                unfinished = not all(
                    (search.trials / (digest(label + [i]) + ".json")).exists()
                    for i in range(slots)
                ) or any(r["status"] == "REPAIR_PARENT" for r in search.all_trials())
                if unfinished and not recover(search, label, slots):
                    search.generate(label, agent, slots)
                print(channel, agent, used(), flush=True)
            if not offline:
                from .score import evolve

                evolve(model, client, frames, cohort)
                break
        except Blocked as exc:
            print(model, exc.status, used(), flush=True)
            if exc.status == "ATTEMPT_LIMIT" or sum(used().values()) >= LIMIT:
                break
            if exc.status != "API_RATE_LIMITED":
                raise
