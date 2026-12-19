"""Evaluate verified trial receipts. Never send observations or diagnostics to a model."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

from coalpha.contracts import definition_hash
from coalpha.factor import Factor
from coalpha.state import digest, file_hash, freeze, read

from .evaluate import run
from .mine import MODEL, PANEL, SIGNED_PLAN, SIGNED_SCOPE, TASK
from .mine import SIGNED_WORK as WORK


def checked_trial(path):
    row = read(path)
    if row["status"] != "EVALUATED":
        return None
    if row["model"] != MODEL or row["task_hash"] != TASK.hash:
        raise ValueError("Trial identity mismatch")
    # Recompute the binding even when reusing cached study metrics.
    if row["definition_hash"] != definition_hash(Factor.from_dict(row).registered()):
        raise ValueError("Reviewed definition changed")
    for role in ("code_quality_agent", "judge_agent"):
        review = read(path.parents[1] / "reviews" / (digest(row["trial"] + [role]) + ".json"))
        if not (
            review["role"] == role
            and review["verdict"] == "PASS"
            and review["semantics_match"]
            and all(
                review[k] == row[k]
                for k in ("source_hash", "definition_hash", "candidate_id", "task_hash")
            )
        ):
            raise ValueError("Review mismatch")
    return row


def measure(path):
    row = checked_trial(path)
    if not row:
        return
    dest = WORK / "metrics" / path.name
    if dest.exists():
        return
    report = run(PANEL, row, WORK / "raw", enforce_expected_sign=True)
    report["source_hash"] = row["source_hash"]
    freeze(dest, report)
    print(row["agent"], row["factor_id"][:10], report["sign_status"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if read(WORK / "identity.json") != {
        "panel": file_hash(PANEL),
        "plan": digest(SIGNED_PLAN),
        "model": MODEL,
        "scope": SIGNED_SCOPE,
    }:
        raise ValueError("Panel or signed protocol drift")
    active = {}
    done = set()
    with ThreadPoolExecutor(6) as pool:
        while True:
            finished = not args.follow or (WORK / "search.closed").exists()
            for path in sorted((WORK / "agents").glob("*/trials/*.json")):
                if path in done or path in active:
                    continue
                active[path] = pool.submit(measure, path)
            for path, job in list(active.items()):
                if job.done() or finished:
                    job.result()
                    done.add(path)
                    del active[path]
            if finished:
                break
            time.sleep(3)


if __name__ == "__main__":
    main()
