"""Score immutable receipts, freeze the library, then replay on unlabelled input."""

import argparse
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from coalpha import llm
from coalpha.contracts import definition_hash, source_hash
from coalpha.data import KEYS
from coalpha.factor import Factor
from coalpha.fitness import daily_spearman, expected_sign_status
from coalpha.panel_mining import event_fitness
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import digest, file_hash, freeze, read, write

from .mine import (
    HERE,
    MODEL,
    PANEL,
    PLAN,
    ROOT,
    SCOPE,
    check_boundary,
    TASK,
    UNITS,
    WORK,
    check_inputs,
)

EVIDENCE = HERE / "evidence"
PLAN_SPLITS = ("train", "validation")
METRICS = ["ndcg_at_k", "head_pair_accuracy", "rank_ic", "annual_rank_sign_rate"]


TERMINAL = frozenset(
    {
        "EVALUATED",
        "MISSING_PROPOSAL",
        "DUPLICATE",
        "CORR_DUPLICATE",
        "MONOTONIC_DUPLICATE",
        "HISTORICAL_DUPLICATE",
        "LOGIC_UNVERIFIED",
        "REJECTED",
        "REPAIR_FAILED",
        "FITNESS_FAILED",
        "TRIAL_LIMIT",
        "SIGN_CONTRADICTION",
        "SIGN_UNVERIFIED",
    }
)


def complete_slots(paths, rows, *, plan=None):
    """Require the registered integer slots, each with one contiguous repair chain."""
    plan = PLAN if plan is None else plan
    expected = {
        ("initial", layer, agent, i)
        for layer, agent in plan["agents"]
        for i in range(plan["candidates_per_agent"])
    }
    chains = {key: {} for key in expected}
    for path, row in zip(paths, rows, strict=True):
        trial = row["trial"]
        if (
            not isinstance(trial, list)
            or len(trial) not in (4, 6, 8)
            or not all(isinstance(t, str) for t in trial[:3])
            or type(trial[3]) is not int
            or tuple(trial[:4]) not in expected
            or trial[4:] != ["repair", 1] * ((len(trial) - 4) // 2)
            or any(type(t) is not int for t in trial[5::2])
            or path.parents[1].name != trial[2]
            or row.get("agent") != trial[2]
            or row.get("factor_id") != digest(trial)
            or path.stem != digest(trial)
        ):
            raise ValueError("Unexpected agent slot or repair identifier")
        chain = chains[tuple(trial[:4])]
        depth = (len(trial) - 4) // 2
        if depth in chain:
            raise ValueError("Duplicate agent slot")
        chain[depth] = row
    for chain in chains.values():
        if not chain or set(chain) != set(range(len(chain))):
            raise ValueError("Resume unfinished agent slots")
        for depth, row in chain.items():
            if depth and chain[depth - 1]["factor_id"] not in row.get("parents", []):
                raise ValueError("Missing repair parent")
            if depth == len(chain) - 1:
                if row["status"] not in TERMINAL:
                    raise ValueError("Resume unfinished agent slots")
            elif row["status"] != "REPAIR_PARENT":
                raise ValueError("Multiple terminal rows in an agent slot")
    return len(expected)


def check_identity(identity):
    check_boundary(PANEL)
    if identity != {
        "panel": file_hash(PANEL),
        "plan": digest(PLAN),
        "model": MODEL,
        "scope": SCOPE,
    } or digest(read(HERE / "protocol.json")) != digest(PLAN):
        raise ValueError("Development panel or registered design changed")


def panel_audit(path, frame):
    return {
        "sha256": file_hash(path), "rows": len(frame),
        "first": str(frame.date.min().date()), "last": str(frame.date.max().date()),
        "fields": list(UNITS),
        "tradable": int(frame.tradable.sum()) if "tradable" in frame else None,
        "per_year": {str(k): int(v) for k,v in frame.groupby(frame.date.dt.year).size().items()},
    }


def verify(row):
    spec = Factor.from_dict(row, enforce_expected_sign=True)
    check_inputs(spec)
    if not (
        row["model"] == MODEL
        and row["task_hash"] == TASK.hash
        and row["source_hash"] == source_hash(spec.code)
        and row["definition_hash"] == definition_hash(spec.registered())
        and row["ast_hash"] == spec.ast_hash
        and row["review_status"] == "REVIEW_PASSED"
        and row["status"] == "EVALUATED"
        and digest(row["trial"]) == row["candidate_id"] == row["factor_id"]
    ):
        raise ValueError("Receipt or formula mismatch")
    return spec


def read_reviewed(path):
    row = read(path)
    verify(row)
    for role in ["code_quality_agent", "judge_agent"]:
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
            raise ValueError("Missing or mismatched review")
    return row


def inputs(path, *, development):
    if development:
        check_boundary(path)
    df = pd.read_parquet(path)
    expected = {*KEYS, *UNITS}
    if development:
        expected.update(["tradable", "target", "matured_on"])
        has = df.target.notna()
        cut = df.date.le("2021-12-31")
        if (has & (~df.tradable | df.matured_on.isna() | df.matured_on.le(df.date)
                   | df.matured_on.gt("2023-12-31")
                   | (cut & df.matured_on.gt("2021-12-31")))).any():
            raise ValueError("Immature target or invalid eligibility")
    if set(df) != expected or df.duplicated(KEYS).any() or df[KEYS].isna().any().any():
        raise ValueError("Invalid input schema or keys")
    if (
        df.empty
        or df.date.min() < pd.Timestamp("2018-01-01")
        or df.date.max() > pd.Timestamp("2023-12-31" if development else "2026-07-24")
    ):
        raise ValueError("Wrong date boundary")
    return df.sort_values(KEYS, ignore_index=True)


def calculate(row, df):
    frame = df[KEYS + list(UNITS)].assign(scope_member=True)
    return PanelSandbox(ROOT).compute(verify(row), frame)


def verify_time(row, panel, raw):
    """Replay all training events in isolation, then disturb only later observations."""
    mask = panel.date.le(PLAN["train"][1])
    frame = panel[KEYS + list(UNITS)].copy()
    altered = frame.copy()
    for k in UNITS:
        altered[k] = altered[k].astype(float)
        altered.loc[~mask, k] = 1.31 * altered.loc[~mask, k] + 1
    pd.testing.assert_frame_equal(calculate(row, frame[mask]), raw[mask], check_exact=True)
    pd.testing.assert_frame_equal(calculate(row, altered)[mask], raw[mask], check_exact=True)


def pair_gate(stats):
    value = stats["score"]["head_pair_accuracy"]
    return value is not None and np.isfinite(value) and value > PLAN["head_pair_floor_exclusive"]


def sign_gate(report):
    """Audit the raw training RankIC, independent of any oriented score."""
    declared = report.get("expected_sign")
    train = report.get("train", {})
    issue = expected_sign_status(declared, train.get("original", {}).get("rank_ic"))
    if issue:
        return issue
    if type(train.get("direction")) is not int or train.get("direction") != declared:
        return "SIGN_UNVERIFIED"
    return None


def measure(row, panel, *, enforce_expected_sign=True):
    strict = enforce_expected_sign or "expected_sign" in row
    declared = row.get("expected_sign")
    key = row["factor_id"]
    output = WORK / "metrics" / (key + ".json")
    raw = WORK / "raw" / (key + ".parquet")
    if output.exists():
        existing = read(output)
        if (
            existing["id"] != key
            or existing["definition_hash"] != row["definition_hash"]
            or existing["raw_hash"] != file_hash(raw)
            or existing["panel"] != file_hash(PANEL)
            or (
                strict
                and (
                    "expected_sign" not in existing
                    or type(existing["expected_sign"]) is not type(declared)
                    or existing["expected_sign"] != declared
                    or (existing["reason"] == "eligible" and sign_gate(existing) is not None)
                )
            )
        ):
            raise ValueError("Cached receipt changed")
        return existing
    result = calculate(row, panel)
    raw.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(raw, index=False)
    report = {
        "id": key,
        "definition_hash": row["definition_hash"],
        "panel": file_hash(PANEL),
        "raw_hash": file_hash(raw),
        "reason": "eligible",
    }
    if strict:
        report["expected_sign"] = declared
    for split in ["train", "validation"]:
        if strict and (type(declared) is not int or declared not in (-1, 1)):
            report["reason"] = "SIGN_UNVERIFIED"
            break
        mask = panel.date.between(*PLAN[split]) & panel.tradable & panel.target.notna()
        coverage = float(result.loc[mask, "value"].notna().mean())
        if (not strict or split == "validation") and coverage < PLAN["minimum_coverage"]:
            report["reason"] = "sparse"
            break
        try:
            stats = event_fitness(
                result.loc[mask],
                panel.loc[mask, KEYS + ["target"]],
                2,
                direction=report["train"]["direction"] if split == "validation" else None,
                expected_sign=declared,
                enforce_expected_sign=strict and split == "train",
            )
        except ValueError as err:
            if str(err) != "No evaluable event dates":
                raise
            report["reason"] = (
                "SIGN_UNVERIFIED" if strict and split == "train" else "no_evaluable_dates"
            )
            break
        report[split] = stats | {"coverage": coverage}
        if strict and split == "train":
            issue = sign_gate(report)
            if issue:
                report["reason"] = issue
                report["train"]["direction"] = None
                break
            if coverage < PLAN["minimum_coverage"]:
                report["reason"] = "sparse"
                break
        if stats["day_coverage"] < PLAN["minimum_date_fraction"] or not stats["head_days"]:
            report["reason"] = "sparse_dates"
        elif stats["score"]["rank_ic"] <= 0 and report["reason"] == "eligible":
            report["reason"] = "direction"
        elif not pair_gate(stats) and report["reason"] == "eligible":
            report["reason"] = "head_pairs_" + split
    freeze(output, report)
    print("scored", key[:10], report["reason"], flush=True)
    return report


def choose(reports, eligible):
    for report in reports:
        if report["reason"] == "eligible" and (
            PLAN.get("enforce_expected_sign") or "expected_sign" in report
        ):
            report["reason"] = sign_gate(report) or "eligible"
    metrics = {r["id"]: r["train"]["score"] for r in reports if r["reason"] == "eligible"}
    if not metrics:
        return []
    priority = (
        pd.DataFrame.from_dict(metrics, orient="index")[METRICS].rank(pct=True).mean(axis=1)
    )
    index = {r["id"]: r for r in reports}
    pool = {}
    for key in sorted(priority.index, key=lambda k: (-priority[k], k)):
        r = index[key]
        if len(pool) >= PLAN["pool_cap"]:
            r["reason"] = "capacity"
            continue
        r["priority"] = float(priority[key])
        values = (
            pd.read_parquet(WORK / "raw" / (key + ".parquet"))
            .set_index(KEYS)
            .value.reindex(eligible)
        )
        corr = {k: daily_spearman(values, v)[0] for k, v in pool.items()}
        r["pool_correlations"] = corr
        if any(v is None or not np.isfinite(v) or abs(v) >= PLAN["max_pool_corr"] for v in corr.values()):
            r["reason"] = "correlation"
        else:
            r["reason"] = "frozen"
            pool[key] = values
    return list(pool)


def accounting():
    os.environ["DEEPSEEK_MODEL"] = MODEL
    ledger = llm.settings(ROOT, "paper", discover=False).ledger
    with ledger.transaction() as db:
        rows = [
            (state, json.loads(meta))
            for state, meta in db.execute(
                "SELECT state, metadata FROM requests WHERE json_extract(metadata,'$.validation_scope')=? ORDER BY id",
                (SCOPE,),
            )
        ]
    if len(rows) > PLAN["max_transport_attempts"]:
        raise ValueError("Transport budget exceeded")
    if any(s == "inflight" or (s == "done" and m.get("model") != MODEL) for s, m in rows):
        raise ValueError("Incomplete run or wrong model")
    return ledger.scope_summary(SCOPE) | {
        "states": dict(Counter(s for s, _ in rows)),
        **{
            key: sum(m.get(key, 0) for _, m in rows)
            for key in ["input_tokens", "cached_input_tokens", "output_tokens"]
        },
    }


def score(preview):
    ident = read(WORK / "identity.json")
    check_identity(ident)
    panel = inputs(PANEL, development=True)
    paths = sorted((WORK / "agents").glob("*/trials/*.json"))
    rows = [read(p) for p in paths]
    if not preview:
        if any((WORK / "agents").glob("*/interrupted.json")):
            raise ValueError("Resume unfinished agent slots")
        slots = complete_slots(paths, rows)
    checked = [
        read_reviewed(p) for p, r in zip(paths, rows, strict=True) if r["status"] == "EVALUATED"
    ]
    with ThreadPoolExecutor(7) as pool:
        results = list(
            pool.map(
                lambda r: measure(
                    r, panel, enforce_expected_sign=PLAN.get("enforce_expected_sign", False)
                ),
                checked,
            )
        )
    if preview:
        return
    costs = accounting()
    development = panel_audit(PANEL, panel)
    selected = choose(
        results,
        pd.MultiIndex.from_frame(panel.loc[panel.tradable & panel.target.notna(), KEYS]),
    )
    freeze(EVIDENCE / "development.json", development)
    by_id = {r["factor_id"]: r for r in checked}
    metrics = {m["id"]: m for m in results}
    definitions = []
    for k in selected:
        row = by_id[k]
        included = {
            f: row[f]
            for f in (
                "agent",
                "model",
                "trial",
                "code",
                "mechanism",
                "fields",
                "clock",
                "stock_scope",
                "dependency",
                "kind",
                "window",
                "source_hash",
                "definition_hash",
                "ast_hash",
                "task_hash",
                "candidate_id",
                "factor_id",
                "status",
                "review_status",
                "local_validation",
            )
        }
        if "expected_sign" in row:
            included["expected_sign"] = row["expected_sign"]
        verify(included)
        definitions.append(included | {"direction": metrics[k]["train"]["direction"]})
    freeze(EVIDENCE / "scores.json", results)
    freeze(EVIDENCE / "library.json", definitions)
    freeze(
        EVIDENCE / "lock.json",
        {
            "identity": ident,
            "development": digest(development),
            "slots": slots,
            "trials": len(rows),
            "statuses": dict(Counter(x["status"] for x in rows)),
            "usage": costs,
            "selected": selected,
            "definitions": digest(definitions),
            "scores": digest(results),
        },
    )
    print("frozen", len(selected), costs, flush=True)


def frozen_library():
    """Check the decisions against their training receipts before opening replay data."""
    lock = read(EVIDENCE / "lock.json")
    definitions = read(EVIDENCE / "library.json")
    reports = read(EVIDENCE / "scores.json")
    check_identity(lock["identity"])
    scores = {r["id"]: r for r in reports}
    if (
        digest(definitions) != lock["definitions"]
        or digest(reports) != lock["scores"]
        or len(scores) != len(reports)
        or len(lock["selected"]) != len(set(lock["selected"]))
        or [r["factor_id"] for r in definitions] != lock["selected"]
        or {k for k, r in scores.items() if r["reason"] == "frozen"} != set(lock["selected"])
    ):
        raise ValueError("Broken freeze")
    for row in definitions:
        verify(row)
        report = scores[row["factor_id"]]
        direction = row["direction"]
        if (PLAN.get("enforce_expected_sign") or "expected_sign" in row) and (
            sign_gate(report)
            or row.get("expected_sign") != report.get("expected_sign")
            or row.get("expected_sign") != direction
        ):
            raise ValueError("Broken expected sign")
        if (
            type(direction) is not int
            or direction not in (-1, 1)
            or not all(pair_gate(report[x]) and report[x]["score"]["rank_ic"] > 0 for x in PLAN_SPLITS)
            or direction != report["train"]["direction"]
            or direction != report["validation"]["direction"]
            or row["definition_hash"] != report["definition_hash"]
            or report["panel"] != lock["identity"]["panel"]
        ):
            raise ValueError("Frozen direction or definition disagrees with the score")
    return lock, definitions, scores


def recorded_prefix(row, score, dev):
    path = WORK / "raw" / (row["factor_id"] + ".parquet")
    if file_hash(path) != score["raw_hash"]:
        raise ValueError("Frozen raw observations changed")
    values = pd.read_parquet(path)
    if len(values) != len(dev) or not values[KEYS].equals(dev[KEYS]):
        raise ValueError("Incomplete raw development prefix")
    return values


def export(destination, *, replay=None):
    lock, definitions, scores = frozen_library()
    dev = inputs(PANEL, development=True)
    if (
        digest(panel_audit(PANEL, dev)) != lock["development"]
        or digest(read(EVIDENCE / "development.json")) != lock["development"]
    ):
        raise ValueError("Development audit changed")
    if replay is None:
        path = PANEL
        frame = dev[KEYS + list(UNITS)]
        archive = panel_audit(path, dev)
    else:
        path = replay
        frame = inputs(path, development=False)
        archive = panel_audit(path, frame)
        pd.testing.assert_frame_equal(
            frame.loc[frame.date.lt("2024-01-01")], dev[frame.columns], check_exact=True
        )
        if frame.date.max() != pd.Timestamp("2026-07-24"):
            raise ValueError("Incomplete replay")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Refuse to replace existing read-only export")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        # Stage as a sibling. Moving a sealed directory between parents
        # requires permission to rewrite its parent entry on Linux.
        folder = Path(temp)

        def one(row):
            recorded = recorded_prefix(row, scores[row["factor_id"]], dev)
            verify_time(row, dev, recorded)
            values = calculate(row, frame)
            if not values[KEYS].equals(frame[KEYS]):
                raise ValueError("Replay keys changed")
            pd.testing.assert_frame_equal(values.iloc[: len(dev)], recorded, check_exact=True)
            key = digest([lock["identity"], row["definition_hash"], row["direction"]])[:16]
            values["value"] *= row["direction"]
            if not np.isfinite(values.value.dropna()).all():
                raise ValueError("Infinite observation")
            path = folder / (key + ".parquet")
            values.to_parquet(path, index=False)
            path.chmod(0o444)
            return {
                "id": key,
                "file": path.name,
                "rows": len(values),
                "valid": int(values.value.notna().sum()),
                "sha256": file_hash(path),
            }

        with ThreadPoolExecutor(3) as pool:
            files = list(pool.map(one, definitions))
        manifest = {
            "files": files,
            "first": str(frame.date.min().date()),
            "last": str(frame.date.max().date()),
            "train_end": "2021-12-31",
            "validation_end": "2023-12-31",
            "slots": lock["slots"],
            "candidate_attempts": lock["trials"],
            "transport_attempts": lock["usage"]["transport_attempts"],
            "frozen_digest": digest(lock),
        }
        write(folder / "manifest.json", manifest)
        (folder / "manifest.json").chmod(0o444)
        freeze(
            EVIDENCE / ("replay.json" if replay else "development_export.json"),
            {
                "manifest": manifest,
                "archive": archive,
                "exact_prefix": True,
                "training_prefix_and_validation_perturbation": True,
                "mapping": {
                    f["id"]: r["factor_id"] for f, r in zip(files, definitions, strict=True)
                },
            },
        )
        folder.chmod(0o500)
        folder.rename(destination)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--export", type=Path)
    parser.add_argument("--replay", type=Path, help="Optional frozen, label-free extension for a separate authorized validation.")
    args = parser.parse_args()
    if args.replay is not None and not args.export:
        parser.error("Replay is restricted to export of frozen definitions")
    if args.export:
        export(args.export, replay=args.replay)
    else:
        score(args.preview)
