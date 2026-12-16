"""Verify the published diagnostic bundle without credentials or market data."""

from collections import Counter
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/diagnostics"


def load(path):
    return json.loads(path.read_text())


def verify():
    receipt = load(OUT / "release.json")
    for name, fingerprint in receipt["evidence"].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f"Evidence differs: {name}")
    with (ROOT / "docs/reproduction_matrix.csv").open() as f:
        planned = list(csv.DictReader(f))
    with (OUT / "reference.csv").open() as f:
        observed = list(csv.DictReader(f))
    if (
        len(planned) != 69
        or len(observed) != len(planned)
        or {x["experiment_id"] for x in planned} != {x["experiment_id"] for x in observed}
        or Counter(r["first_blocker"] for r in observed) != receipt["reference_status"]
    ):
        raise ValueError("Reference registry mismatch")
    parent = load(ROOT / "results/v3/parent.json")
    trace = load(OUT / "fixed_direction.json")
    if not isclose(
        trace["development"]["rank_ic"], parent["directed"]["rank_ic"], abs_tol=1e-12
    ):
        raise ValueError("Development score mismatch")
    for name in ("LightGBM", "Ridge"):
        current = load(OUT / f"{name}.json")
        if not (
            current["partial"]
            and current["pool_size"] == 1
            and current["account_sha256"]
            and current["dataset_sha256"] == trace["dataset_sha256"]
            and current["parent_trial"] == parent["factor_id"] == trace["parent_trial"]
            and current["measured"]["valid_dates"] == trace["test"]["valid_dates"]
        ):
            raise ValueError("Diagnostic identity mismatch")
    old = parent["initial_parent_diagnostic"]
    if old["score_sha256"] != current["score_sha256"] or not isclose(
        old["measured"]["aer"], current["measured"]["aer"], abs_tol=1e-12
    ):
        raise ValueError("Ridge replay mismatch")
    print("Verified stored evidence, 69 reference statuses and two partial diagnostics.")


if __name__ == "__main__":
    verify()
