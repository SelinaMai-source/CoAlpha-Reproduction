"""Verify frozen panel values and summarize development correlations without reselection."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from coalpha.contracts import TaskSpec, identity
from coalpha.data import KEYS
from coalpha.factor import Factor
from coalpha.fitness import sign_audit
from coalpha.panel_mining import (
    _export_id,
    destination,
    event_fitness,
    load_panel,
    tail_fitness,
)
from coalpha.state import digest, file_hash, freeze, read

STRUCTURE = "chip_structure_ohlcv"
RISK = "left_tail_risk"
YEARS = range(2018, 2024)
START, END = "2018-01-01", "2023-12-31"
PAIR_LIMIT = 0.70


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _correlations(left, right):
    """Compute ranks separately on each date's common, non-missing instruments."""
    x = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="inner").dropna()
    by_day = x.groupby(level="date")
    ranks = by_day.rank(method="average")
    centered = ranks - ranks.groupby(level="date").transform("mean")
    energy = centered.pow(2).groupby(level="date").sum()
    numerator = (centered.a * centered.b).groupby(level="date").sum()
    rho = numerator / np.sqrt(energy.a * energy.b).replace(0, np.nan)
    sizes = by_day.size()
    valid = rho.where(sizes >= 3).dropna()

    def describe(series):
        mean = float(series.mean()) if len(series) else None
        return {
            "common_days": len(series),
            "common_rows": int(sizes.reindex(series.index).sum()),
            "mean_spearman": mean,
            "abs_mean_spearman": abs(mean) if mean is not None else None,
            "mean_abs_spearman": float(series.abs().mean()) if len(series) else None,
            "max_abs_spearman": float(series.abs().max()) if len(series) else None,
        }

    return describe(valid) | {
        "by_year": {str(y): describe(valid[valid.index.year == y]) for y in YEARS}
    }


def _summarize(pairs):
    valid = [p for p in pairs if p["common_days"]]
    return {
        "status": "ESTIMATED" if valid else "NOT_ESTIMABLE",
        "pair_count": len(pairs),
        "estimable_pairs": len(valid),
        "above_reference": sum(p["abs_mean_spearman"] > PAIR_LIMIT for p in valid),
        "max_abs_mean_spearman": max((p["abs_mean_spearman"] for p in valid), default=None),
        "mean_abs_mean_spearman": float(np.mean([p["abs_mean_spearman"] for p in valid]))
        if valid
        else None,
        "mean_of_mean_abs_spearman": float(np.mean([p["mean_abs_spearman"] for p in valid]))
        if valid
        else None,
        "max_abs_spearman": max((p["max_abs_spearman"] for p in valid), default=None),
    }


def _pairs(vectors, groups):
    buckets = {"within_structure": [], "within_risk": [], "across_presets": []}
    for a, b in combinations(sorted(vectors), 2):
        name = (
            "across_presets"
            if groups[a] != groups[b]
            else "within_structure"
            if groups[a] == STRUCTURE
            else "within_risk"
        )
        buckets[name].append({"first": a, "second": b, **_correlations(vectors[a], vectors[b])})
    return {
        name: _summarize(pairs)
        | {
            "pairs": pairs,
            "by_year": {
                str(y): _summarize([p["by_year"][str(y)] for p in pairs]) for y in YEARS
            },
        }
        for name, pairs in buckets.items()
    }


def _receipt(folder, row, bound, task):
    """Match each direction and formula to the immutable local trial, without executing it."""
    key = row["factor_id"]
    name = row["export_id"]
    strict = bound["config"].get("enforce_expected_sign", False)
    _require(type(strict) is bool, "Invalid sign policy in frozen run")
    spec = Factor.from_dict(row, enforce_expected_sign=strict)
    _require(
        not strict or sign_audit(spec.expected_sign, row) is None,
        "Frozen orientation contradicts the declared training sign",
    )
    spec.validate(task.fields)
    binding = identity(key, spec.code, task, spec.registered())
    _require(
        key == digest(row["trial"])
        and type(row["direction"]) is int
        and row["direction"] in (-1, 1)
        and row["ast_hash"] == spec.ast_hash
        and name == _export_id(task, digest(bound), row)
        and row["status"] == "EVALUATED"
        and all(row.get(k) == v for k, v in binding.items()),
        "Inconsistent export identity",
    )
    trial = read(folder / "trials" / (key + ".json"))
    _require(
        all(row.get(k) == v for k, v in trial.items() if k != "fitness_class"),
        "Trial differs from frozen candidate",
    )
    review = bound["config"]["enable_llm_review"]
    _require(
        row["review_status"] == ("REVIEW_PASSED" if review else "LOCAL_ONLY"),
        "Frozen review status mismatch",
    )
    if review:
        for role in ("code_quality_agent", "judge_agent"):
            verdict = read(folder / "reviews" / (digest(row["trial"] + [role]) + ".json"))
            _require(
                verdict.get("verdict") == "PASS"
                and verdict.get("role") == role
                and all(verdict.get(k) == v for k, v in binding.items()),
                "Missing bound review",
            )


def _values(path, expected, keys, labels):
    before = path.stat()
    _require(
        path.is_file() and not before.st_mode & 0o222 and file_hash(path) == expected,
        "Expected an intact read-only value file",
    )
    values = pd.read_parquet(path)
    after = path.stat()
    _require(
        (before.st_ino, before.st_mtime_ns, before.st_size)
        == (after.st_ino, after.st_mtime_ns, after.st_size),
        "Value file changed during audit",
    )
    _require(
        list(values) == KEYS + ["value"] and values[KEYS].equals(keys),
        "Export keys differ from the physically truncated panel",
    )
    _require(
        pd.api.types.is_numeric_dtype(values.value) and not np.isinf(values.value).any(),
        "Non-numeric or infinite export",
    )
    # The sorted full key sequence has been verified, including warmup history.
    # Project using the exact positions used by the event worker.
    selected = values.iloc[labels.index].reset_index(drop=True)
    _require(
        selected[KEYS].equals(labels[KEYS].reset_index(drop=True)), "Eligible key mismatch"
    )
    coverage = {
        "value_rows": len(values),
        "finite_rows": int(values.value.notna().sum()),
        "eligible_rows": len(selected),
        "eligible_nonmissing": int(selected.value.notna().sum()),
        "eligible_coverage": float(selected.value.notna().mean()),
    }
    return selected, coverage


def _verify_score(preset, row, selected, labels, cfg):
    # A replay must recover the original orientation as well as the realized
    # metrics. Never replace the published vector with the diagnostic result.
    raw = selected.assign(value=selected.value * row["direction"])
    strict = cfg.get("enforce_expected_sign", False)
    options = {"enforce_expected_sign": strict, "expected_sign": row.get("expected_sign")}
    if preset == RISK:
        measured = tail_fitness(raw, labels, cfg["k"], cfg["tail_threshold"], **options)
    else:
        measured = event_fitness(raw, labels, cfg["k"], **options)
    _require("status" not in measured, "Frozen score or orientation mismatch")
    checked = {k: v for k, v in measured.items() if k != "original"}

    def same(a, b):
        if isinstance(a, dict):
            return (
                isinstance(b, dict)
                and a.keys() == b.keys()
                and all(same(a[k], b[k]) for k in a)
            )
        return (
            a == b
            if type(a) is not float
            else type(b) in (int, float) and np.isclose(a, b, atol=1e-12, rtol=1e-9)
        )

    _require(
        all(same(v, row.get(k)) for k, v in checked.items()),
        "Frozen score or orientation mismatch",
    )
    if strict:
        # A safety ranking and the underlying return ranking can disagree.
        metric = "return_rank_ic" if preset == RISK else "rank_ic"
        _require(
            same(measured["original"][metric], row["original"].get(metric)),
            "Frozen raw return RankIC mismatch",
        )
        checked["expected_sign"] = row["expected_sign"]
    return checked


def _batch(root, run, preset, dev, keys, vectors, groups):
    folder = destination(root, run)
    if not (folder / "status.json").is_file():
        return {"status": "NO_TERMINAL_RECEIPT", "frozen_count": 0, "factors": []}
    state = read(folder / "status.json")
    status = state["status"]
    _require(
        isinstance(status, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", status),
        "Invalid search status",
    )
    pool = read(folder / "candidate_pool.json")
    _require(
        isinstance(pool, list) and len(pool) == state["candidates"], "Candidate count mismatch"
    )
    summary = {"status": status, "frozen_count": 0, "factors": []}
    if status != "COMPLETE":
        _require(status != "NO_FINAL_ELITE" or not pool, "Empty search has candidates")
        return summary | {"excluded_interim_candidates": len(pool)}
    bound = read(folder / "identity.json")
    task = TaskSpec.from_dict(bound["task_spec"])
    manifest = read(folder / "run_manifest.json")
    cfg = bound["config"]
    schema = read(root / "configs" / (preset + ".json"))
    source = bound["data"]
    _require(
        manifest["run_identity"] == digest(bound)
        and task.hash == bound["task_hash"] == manifest["task_hash"]
        and source["input_sha256"] == dev.evidence["input_sha256"]
        and source["schema_digest"] == digest(schema)
        and schema["preset"] == cfg["preset"] == preset
        and source["end"] == END
        and cfg["max_pool_corr"] == PAIR_LIMIT
        and cfg["k"] == 2
        and cfg["cost_bps"] == 0
        and (preset != RISK or cfg["tail_threshold"] == -0.05)
        and source["evaluation_rows"] == len(dev.labels),
        "Run is not bound to the specified input, task and schema",
    )
    frozen = read(folder / "frozen.json")
    hashes = read(folder / "value_hashes.json")
    _require(
        frozen and [{k: v for k, v in r.items() if k != "export_id"} for r in frozen] == pool,
        "Frozen pool mismatch",
    )
    names = {r["export_id"] for r in frozen}
    _require(
        len(names) == len(frozen)
        and not names.intersection(vectors)
        and names == set(hashes)
        and {p.name for p in (folder / "values").iterdir()} == {n + ".parquet" for n in names},
        "Invalid or incomplete export inventory",
    )
    for row in frozen:
        _receipt(folder, row, bound, task)
        name = row["export_id"]
        selected, coverage = _values(
            folder / "values" / (name + ".parquet"), hashes[name], keys, dev.labels
        )
        _require(
            coverage["eligible_coverage"] >= cfg["min_eligible_coverage"]
            and np.isclose(
                coverage["eligible_coverage"], row["local_validation"]["eligible_coverage"]
            ),
            "Eligible coverage mismatch",
        )
        checked = _verify_score(preset, row, selected, dev.labels, cfg)
        summary["factors"].append(
            {"factor_id": name, "sha256": hashes[name], **coverage, **checked}
        )
        vectors[name] = selected.set_index(KEYS).value
        groups[name] = preset
    return summary | {
        "frozen_count": len(frozen),
        "frozen_digest": digest(frozen),
        "run_identity": digest(bound),
    }


def audit(root, inputs, structure_run, risk_run):
    root = Path(root).resolve()
    schemas = [read(root / "configs" / (p + ".json")) for p in (STRUCTURE, RISK)]
    for key in (
        "fields",
        "target_col",
        "maturity_col",
        "tradable_col",
        "cost_bps",
        "horizon",
        "development_start",
        "development_end",
        "k",
    ):
        _require(
            schemas[0][key] == schemas[1][key], "Presets must use one development population"
        )
    _require(
        (schemas[0]["development_start"], schemas[0]["development_end"]) == (START, END),
        "Unexpected development dates",
    )
    dev = load_panel(root, inputs, root / "configs" / (STRUCTURE + ".json"))
    keys = dev.inputs[KEYS]
    _require(
        dev.labels.date.between(START, END).all()
        and dev.inputs.date.max() <= pd.Timestamp(END),
        "Development read boundary failed",
    )
    vectors, groups = {}, {}
    batches = {
        preset: _batch(root, run, preset, dev, keys, vectors, groups)
        for preset, run in ((STRUCTURE, structure_run), (RISK, risk_run))
    }
    return {
        "classification": "FROZEN_DEVELOPMENT_AUDIT_ONLY",
        "selection_changed": False,
        "development": [START, END],
        "input_sha256": dev.evidence["input_sha256"],
        "eligible_rows": len(dev.labels),
        "eligible_days": int(dev.labels.date.nunique()),
        "batches": batches,
        "correlation": {
            "population": "Common mature tradable observations with finite values",
            "daily_rule": "At least three pairs, average ties, exclude constant ranks, equal date weights",
            "reference_statistic": "abs_mean_spearman",
            "reference_limit": PAIR_LIMIT,
            "cross_batch_is_descriptive": True,
            **_pairs(vectors, groups),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--structure-run", required=True)
    parser.add_argument("--risk-run", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    report = audit(root, args.inputs, args.structure_run, args.risk_run)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        output = args.output.resolve()
        if any(
            output.is_relative_to(root / name)
            for name in ("docs", "results", ".local/panel_runs", ".local/data")
        ):
            parser.error("Keep diagnostics separate from inputs and historical evidence")
        freeze(output, report)
    print(payload)


if __name__ == "__main__":
    main()
