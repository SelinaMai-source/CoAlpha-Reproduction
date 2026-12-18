"""Read-only, fixed-direction CSI300 diagnostic with an exclusive 2021 boundary."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from coalpha.contracts import TaskSpec, identity
from coalpha.data import KEYS, OHLCV, paper_panel
from coalpha.factor import Factor
from coalpha.fitness import daily_spearman
from coalpha.parallel_checks import PanelSandbox
from coalpha.snapshot import prefix_identity, require_prefix
from coalpha.state import digest, freeze, read

PERIODS = {
    "development": ("2011-01-01", "2019-12-31"),
    "validation": ("2020-01-01", "2020-12-31"),
}
END = pd.Timestamp(PERIODS["validation"][1])
TRAIN_END = pd.Timestamp(PERIODS["development"][1])


def _read_prefix(path):
    # Pass both predicates to PyArrow *at scan time*. Never hash the entire
    # bars file or load an unfiltered table to compute the validation slice.
    def scan(name):
        frame = pd.read_parquet(path / name, engine="pyarrow", filters=[("date", "<=", END)])
        if frame.empty or not pd.to_datetime(frame.date).le(END).all():
            raise ValueError("Missing data or the temporal read boundary failed")
        return frame

    calendar = scan("bars.calendar.parquet").date
    return scan("bars.parquet"), calendar


def _pair(left, right):
    rho, count = daily_spearman(left, right)
    return {"signed_mean": rho, "abs_mean": None if rho is None else abs(rho), "dates": count}


def _mean(observations):
    values = [v for v in observations if v is not None]
    return float(np.mean(values)) if values else None


def _change(development, validation):
    comparable = development is not None and validation is not None and abs(development) > 1e-12
    ratio = validation / development if comparable else None
    return {
        "development_rank_ic": development,
        "validation_rank_ic": validation,
        "validation_over_development": ratio,
        "fractional_decay": None if ratio is None else 1 - ratio,
        "same_direction": bool(development * validation > 0) if comparable else None,
    }


def _signal(series, targets):
    pairs = {key: _pair(series.reindex(y.index), y) for key, y in targets.items()}
    return _change(*(pairs[key]["signed_mean"] for key in PERIODS)) | {
        "valid_dates": {key: pair["dates"] for key, pair in pairs.items()}
    }


def _pool(matrix, targets):
    # All columns have been oriented exactly once. Use a common support
    # within the composite so that missing values cannot change its weights.
    diagnostics = {col: _signal(matrix[col], targets) for col in matrix}
    paired = [v for v in diagnostics.values() if v["same_direction"] is not None]
    macro = _change(*(_mean(v[key + "_rank_ic"] for v in paired) for key in PERIODS))
    composite = None
    if not matrix.empty:
        common = matrix.dropna()
        ranks = common.groupby(level="date").rank(pct=True)
        composite = _signal(ranks.mean(axis=1), targets)
    comparisons = {}
    for key, target in targets.items():
        values = matrix.reindex(target.index)
        pairs = [
            {"first": a, "second": b, **_pair(values[a], values[b])}
            for a, b in combinations(values.columns, 2)
        ]
        valid = [p["abs_mean"] for p in pairs if p["abs_mean"] is not None]
        comparisons[key] = {
            "pairs": pairs,
            "valid_pairs": len(valid),
            "mean_abs_daily_mean_spearman": _mean(valid),
            "max_abs_daily_mean_spearman": max(valid, default=None),
        }
    return {
        "count": len(matrix.columns),
        "status": "NOT_ESTIMABLE" if not paired else "ESTIMATED",
        "factors": diagnostics,
        "paired_factors": len(paired),
        "direction_agreement": _mean(v["same_direction"] for v in paired),
        "mean_factor_rank_ic": macro,
        "equal_rank_composite": composite,
        "pairwise": comparisons,
    }


def _trial(run, key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid trial ID")
    row = read(run / "trials" / (key + ".json"))
    if row["factor_id"] != key or digest(row["trial"]) != key:
        raise ValueError("Mismatched source trial")
    return row


def _verified_spec(row, task, review_required):
    spec = Factor.from_dict(row)
    spec.validate(OHLCV)
    expected = identity(row["factor_id"], spec.code, task, spec.registered())
    if (
        row["status"] != "EVALUATED"
        or type(row["direction"]) is not int
        or row["direction"] not in (-1, 1)
        or spec.ast_hash != row["ast_hash"]
        or spec.kind != "STOCK_CROSS_SECTIONAL"
        or spec.clock != "close"
        or row["review_status"] != ("REVIEW_PASSED" if review_required else "LOCAL_ONLY")
        or any(row.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("Inconsistent frozen trial")
    return spec


def _compute(runner, spec, inputs, dev_inputs, index):
    # Independent cutoff replay catches a future dependence that could have
    # slipped through the two within-development perturbation probes.
    before = runner.compute(spec, dev_inputs).set_index(KEYS).value
    extended = runner.compute(spec, inputs).set_index(KEYS).value
    prefix = extended.loc[extended.index.get_level_values("date") <= TRAIN_END]
    if not before.index.equals(prefix.index) or not np.allclose(
        before, prefix, rtol=1e-9, atol=1e-12, equal_nan=True
    ):
        raise ValueError("Validation extension altered frozen development outputs")
    return extended.reindex(index)


def validate(root, run_id, *, sandbox=None, include_parents=False):
    root = Path(root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id) or ".." in run_id:
        raise ValueError("Expected a path-free run identifier")
    run = root / ".local/runs/gf_light" / run_id
    bound = read(run / "identity.json")
    manifest = read(run / "run_manifest.json")
    cfg = bound["config"]
    task = TaskSpec.from_dict(bound["task_spec"])
    if (
        cfg["dataset"] != "CSI300"
        or manifest["profile"] != "gf_light"
        or manifest["run_identity"] != digest(bound)
        or manifest["task_hash"] != task.hash
        or bound["task_hash"] != task.hash
        or bound["data"]["prefix"]["last"] != "2019-12-31"
        or task.objective["horizon"] != cfg["horizon"]
        or set(task.fields) != set(OHLCV)
    ):
        raise ValueError("Expected the frozen CSI300 light run")
    state = read(run / "status.json")
    pool = read(run / "candidate_pool.json")
    if state["candidates"] != len(pool):
        raise ValueError("Pool size does not match run status")
    # An interrupted run may include interim candidates. Never promote those
    # to the final sample or silently add a diagnostic parent to the pool.
    final = pool if state["status"] == "COMPLETE" else []
    ids = [r["factor_id"] for r in final]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate frozen ID")
    rows = {key: _trial(run, key) for key in ids}
    for candidate in final:
        if any(
            candidate.get(k) != v
            for k, v in rows[candidate["factor_id"]].items()
            if k != "fitness_class"
        ):
            raise ValueError("Candidate differs from the source trial")
    parent_ids = []
    initial = run / "generations/initial.json"
    if include_parents and initial.is_file():
        qualified = read(initial).get("qualified", [])[: cfg["parent_pool"]]
        parent_ids = [key for key in qualified if key not in rows]
        for key in parent_ids:
            parent = _trial(run, key)
            if parent["trial"][0] != "initial":
                raise ValueError("Qualified diagnostic is not an initial parent")
            rows[key] = parent

    bars, calendar = _read_prefix(root / ".local/data/deepseek_reproduction/CSI300")
    panel = paper_panel(bars, calendar, cfg["horizon"])
    require_prefix(panel.inputs, calendar, bound["data"]["prefix"])
    labels = {
        key: panel.known(start, end, asof=pd.Timestamp(end) + pd.Timedelta(days=1))
        for key, (start, end) in PERIODS.items()
    }
    if any(table.empty for table in labels.values()):
        raise ValueError("No mature observations in one or more evaluation periods")
    targets = {key: table.set_index(KEYS).target for key, table in labels.items()}
    index = targets["development"].index.append(targets["validation"].index)
    matrix = pd.DataFrame(index=index)
    if rows:
        runner = sandbox or PanelSandbox(root)
        runner.probe()
        inputs = panel.features(END, scoped=True)
        dev_inputs = inputs.loc[inputs.date <= TRAIN_END].reset_index(drop=True)
        for key, row in rows.items():
            spec = _verified_spec(row, task, cfg["enable_llm_review"])
            matrix[key] = _compute(runner, spec, inputs, dev_inputs, index) * row["direction"]
            observed = _pair(
                matrix[key].reindex(targets["development"].index), targets["development"]
            )["signed_mean"]
            if observed is None or not np.isclose(
                observed, row["score"]["rank_ic"], atol=1e-9, rtol=1e-8
            ):
                raise ValueError("Frozen development RankIC did not reproduce")

    def summarize(keys):
        result = _pool(matrix[keys], targets)
        for key in keys:
            result["factors"][key]["frozen_direction"] = rows[key]["direction"]
        return result

    return {
        "classification": "FIXED_DIRECTION_VALIDATION_ONLY",
        "run_id": run_id,
        "search_status": state["status"],
        "pool_digest": digest(pool),
        "horizon": cfg["horizon"],
        "development_prefix_verified": True,
        "through_validation": prefix_identity(panel.inputs, calendar, END),
        "periods": {
            key: {
                "signal_bounds": PERIODS[key],
                "observations": len(table),
                "last_signal": str(table.date.max().date()),
                "last_maturity": str(table.matured_at.max()),
            }
            for key, table in labels.items()
        },
        "final_pool": summarize(ids),
        "qualified_initial_diagnostics_only": summarize(parent_ids)
        if include_parents
        else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--include-parents",
        action="store_true",
        help="Separately report qualified non-final initial parents",
    )
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    result = validate(root, args.run_id, include_parents=args.include_parents)
    if args.output:
        output = args.output.resolve()
        if any(
            output.is_relative_to(root / name)
            for name in ("docs", "results", ".local/runs", ".local/data")
        ):
            parser.error("Write diagnostics separately from archived evidence and inputs")
        freeze(output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
