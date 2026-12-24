"""Pro-only novelty on complete, tradable training cross-sections, before paid review."""

from threading import Lock

import pandas as pd

from coalpha.contracts import definition_hash, identity
from coalpha.data import KEYS
from coalpha.factor import Factor
from coalpha.fitness import daily_spearman
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import Blocked, digest, freeze, read
from studies.intraday_v2 import mine


def training_frame(panel):
    """Project only features. The small sandbox probe is not a correlation sample."""
    mine.check_boundary(panel)
    lo, hi = map(pd.Timestamp, mine.PLAN["train"])
    data = pd.read_parquet(
        panel,
        columns=KEYS + list(mine.UNITS),
        filters=[("date", ">=", lo), ("date", "<=", hi), ("tradable", "==", True)],
    )
    if data.empty or not data.date.between(lo, hi).all() or data.duplicated(KEYS).any():
        raise ValueError("Invalid training keys")
    return data.sort_values(KEYS, ignore_index=True).assign(scope_member=True)


class MonotonicGate:
    def __init__(self, frame, sandbox, pre_review_max_abs_spearman=0.90, *, directory=None):
        limit = pre_review_max_abs_spearman
        if type(limit) not in (float, int) or not 0 <= limit <= 1:
            raise ValueError("Invalid pre_review_max_abs_spearman")
        self.threshold = float(limit)
        self.frame = frame
        self.sandbox = sandbox
        self.directory = directory
        self.lock = Lock()
        self.values = {}
        self.decisions = {}

    def _vector(self, spec):
        output = self.sandbox.compute(spec, self.frame)
        if (
            not output[KEYS]
            .reset_index(drop=True)
            .equals(self.frame[KEYS].reset_index(drop=True))
        ):
            raise ValueError("Pre-review keys changed")
        return output.set_index(KEYS).value

    def check(self, trial, spec):
        key = digest(trial)
        signature = definition_hash(spec.registered())
        # Execute outside the lock. Comparing and reserving must be atomic across agents.
        vector = self._vector(spec)
        with self.lock:
            if key in self.decisions:
                prior = self.decisions[key]
                if signature != prior["definition_hash"]:
                    raise Blocked("CHECKPOINT_INTEGRITY", "Changed pre-review definition")
                return prior["match"]
            best = {}
            for ref, (slot, other) in self.values.items():
                # A repair may keep its own parent's ranking while fixing its explanation.
                if slot == trial[:4]:
                    continue
                rho, days = daily_spearman(vector, other, absolute=True)
                if rho is not None and (not best or rho > best["mean_abs_spearman"]):
                    best = dict(
                        reference=ref,
                        mean_abs_spearman=rho,
                        common_dates=days,
                        threshold=self.threshold,
                    )
            decision = dict(trial=trial, definition_hash=signature, match=best)
            if self.directory is not None:
                # Persist before the first review so an interrupted worker keeps its place.
                freeze(
                    self.directory / "checks" / f"{key}.json",
                    decision | {"definition": spec.registered()},
                )
            self.decisions[key] = decision
            self.values[key] = (trial[:4], vector)
            return best

    def restore(self, path, row, *, pending=False):
        trial = row["trial"]
        key = digest(trial)
        spec = Factor.from_dict(
            row["definition"] if pending else row, enforce_expected_sign=True
        )
        mine.check_inputs(spec)
        binding = identity(key, spec.code, mine.TASK, spec.registered())
        if (
            key != path.stem
            or row["definition_hash"] != binding["definition_hash"]
            or not pending
            and (
                row["model"] != mine.MODEL
                or row["agent"] != trial[2]
                or path.parents[1].name != trial[2]
                or row["factor_id"] != key
                or any(row.get(k) != v for k, v in binding.items())
            )
        ):
            raise Blocked("CHECKPOINT_INTEGRITY", "Mismatched pre-review reference")
        if pending:
            self.decisions[key] = row
        self.values[key] = (trial[:4], self._vector(spec))


def restore_gate(pre_review_max_abs_spearman=0.90):
    """Warm up before scheduling any worker, including agents with all slots complete."""
    directory = mine.WORK / "pre_review"
    gate = MonotonicGate(
        training_frame(mine.PANEL),
        PanelSandbox(mine.ROOT),
        pre_review_max_abs_spearman,
        directory=directory,
    )
    # The historical generation contract and exchange keys must stay byte-identical.
    freeze(
        directory / "policy.json",
        {
            "identity": read(mine.WORK / "identity.json"),
            "pre_review_max_abs_spearman": gate.threshold,
            "metric": "mean_daily_absolute_spearman",
            "train": mine.PLAN["train"],
            "tradable_only": True,
            "min_common": 3,
        },
    )
    for path in sorted((mine.WORK / "agents").glob("*/trials/*.json")):
        row = read(path)
        if "local_validation" in row:
            gate.restore(path, row)
    for path in sorted((directory / "checks").glob("*.json")):
        if path.stem not in gate.values:
            gate.restore(path, read(path), pending=True)
    return gate
