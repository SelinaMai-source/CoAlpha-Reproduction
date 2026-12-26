"""Training-only parent selection, at most one mutation per channel and model."""

from pathlib import Path

import pandas as pd
from coalpha.micro_panel import require
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import digest, file_hash, freeze, read

from .audit import audit, reviewed
from .metrics import split_stats, training_order
from .mine import JOBS, PLAN, engine
from .panel import FIELDS, KEYS, LABELS, ROOT, WORK


def registration():
    folder = Path(__file__).resolve().parent
    record = read(folder / "evidence/registration.json")
    require(
        file_hash(folder / "PROTOCOL.md") == record["protocol_sha256"]
        and digest(read(WORK / "protocol.json")) == record["initial_protocol"],
        "Registration changed",
    )
    freeze(WORK / "registration.json", record)


def choose(records):
    viable = [
        row
        for row in records
        if row["train"]["sign_gate"] == "PASS"
        and row["train"]["rank_ic"] > 0
        and row["train"]["head_pair_accuracy"] is not None
        and min(row["train"]["coverage"], row["train"]["day_coverage"]) >= PLAN["min_coverage"]
    ]
    return training_order(viable)[0]["id"] if viable else None


def train_labels(channel, frame):
    upper = pd.Timestamp(PLAN["train"][1])
    outcomes = pd.read_parquet(
        WORK / f"{channel}.parquet",
        columns=KEYS + LABELS,
        filters=[("date", "<=", upper), ("tradable", "==", True)],
    )
    outcomes = outcomes.sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(frame[KEYS], outcomes[KEYS])
    valid = outcomes.target.notna()
    require(
        (outcomes.loc[valid, "matured_on"] <= upper).all()
        and (outcomes.loc[valid, "matured_on"] > outcomes.loc[valid, "date"]).all(),
        "Immature training returns",
    )
    return outcomes


def evolve(model, frames, gate, client):
    registration()
    audit()
    for channel, agent, count in JOBS[model]:
        folder = WORK / model / "agents" / agent / "trials"
        label = ["initial", channel, agent]
        if not all((folder / (digest(label + [i]) + ".json")).exists() for i in range(count)):
            return
    outcomes = {c: train_labels(c, f) for c, f in frames.items()}
    sandbox = PanelSandbox(ROOT)
    pool = {c: [] for c in FIELDS}
    source = {}
    for row, spec in reviewed(model):
        if row["trial"][0] != "initial":
            continue
        channel = row["trial"][1]
        key = row["factor_id"]
        output = sandbox.compute(spec, frames[channel])
        stats = split_stats(outcomes[channel], output, spec.expected_sign, splits=("train",))
        pool[channel].append({"id": key, "train": stats["train"]})
        source[key] = row
    selected = {c: choose(pool[c]) for c in FIELDS}
    freeze(WORK / model / "parents.json", {"pool": pool, "selected": selected})
    for channel, key in selected.items():
        if key is None:
            continue
        agent = "head_mutation_" + channel + "_" + model.split("-")[-1]
        search = engine(model, channel, agent, client, frames[channel], gate)
        label = ["offspring", channel, agent]
        search.evolve(
            label,
            agent,
            source[key],
            source[key],
            "mutation",
            (
                (
                    "Preserve the economic channel. Improve top-five differentiation and NDCG@2 "
                    "with one simple non-monotonic modification and coherent units."
                ),
            ),
        )
