"""Run one reviewed instrument formula in the numeric sandbox.

The returned correlations and exported values are always in the original sign.
New searches require a declared sign consistent with raw five-session training RankIC. Pass a
separate output directory for each search and each replay. Replays accept only
unlabelled market inputs and do not score, orient or select the factor.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from coalpha.contracts import definition_hash, source_hash
from coalpha.data import KEYS, MEMBER_SCOPE
from coalpha.factor import Factor, Sandbox
from coalpha.fitness import expected_sign_status
from coalpha.state import digest, file_hash
from scipy.stats import rankdata
from studies.full_market.panel import END, HORIZONS, INPUTS, REPLAY_END, SPLIT, START

ROOT = Path(__file__).resolve().parents[2]
TARGETS = [f"target_{h}" for h in HORIZONS]
# The trusted child applies a 128 MiB output limit to the float64 vector.
BLOCK_ROWS = 10_000_000


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _reviewed(row):
    key = row.get("factor_id")
    _require(
        isinstance(key, str)
        and re.fullmatch("[0-9a-f]{64}", key)
        and isinstance(row.get("trial"), list)
        and digest(row["trial"]) == key == row.get("candidate_id")
        and row.get("status") == "EVALUATED"
        and row.get("review_status") == "REVIEW_PASSED"
        and isinstance(row.get("local_validation"), dict),
        "Expected a locally verified, reviewed trial",
    )
    spec = Factor.from_dict(row)
    _require(
        spec.kind == "STOCK_CROSS_SECTIONAL"
        and spec.clock == "close"
        and spec.stock_scope == "instrument"
        and spec.dependency == "finite"
        and len(set(spec.fields)) == len(spec.fields),
        "Expected a finite, instrument-scoped close signal",
    )
    _, function = spec.validate(INPUTS)
    _require(
        row.get("source_hash") == source_hash(spec.code)
        and row.get("ast_hash") == spec.ast_hash
        and row.get("definition_hash") == definition_hash(spec.registered()),
        "Formula no longer matches the reviewed trial",
    )
    return spec, function


def _project(path, fields, replay):
    meta = pq.ParquetFile(path)
    schema = meta.schema_arrow
    columns = [*KEYS, *fields]
    if not replay:
        columns.extend(["tradable", *TARGETS])
    _require(
        set(columns).issubset(schema.names)
        and len(set(schema.names)) == len(schema.names)
        and (not replay or set(schema.names) <= set(KEYS + INPUTS)),
        "Development requires targets and a mask. Replay requires features only",
    )
    dtype = schema.field("date").type
    _require(
        pa.types.is_date(dtype) or (pa.types.is_timestamp(dtype) and dtype.tz is None),
        "Expected session dates without a timezone",
    )
    end = REPLAY_END if replay else END
    low, high = (
        (START, end) if pa.types.is_date(dtype) else (pd.Timestamp(START), pd.Timestamp(end))
    )
    # Project only declared fields. Reject a truncated input rather than quietly
    # running development on a file which also contains later observations.
    table = pq.read_table(
        path,
        columns=columns,
        filters=[("date", ">=", low), ("date", "<=", high)],
        partitioning=None,
        use_threads=False,
    )
    _require(
        table.num_rows and table.num_rows == meta.metadata.num_rows,
        "The input must be physically confined to the requested period",
    )
    frame = table.to_pandas(ignore_metadata=True, date_as_object=False, use_threads=False)
    del table
    frame["date"] = frame.date.astype("datetime64[ns]")
    _require(
        pd.api.types.infer_dtype(frame.instrument_id, skipna=False) == "string"
        and frame.date.equals(frame.date.dt.normalize())
        and frame.date.between(pd.Timestamp(START), pd.Timestamp(end)).all(),
        "Invalid market key",
    )
    symbols, names = pd.factorize(frame.instrument_id, sort=True)
    _require(all(name.strip() for name in names), "Blank instrument")
    day = frame.date.to_numpy()
    if not frame.date.is_monotonic_increasing or np.any(
        (day[1:] == day[:-1]) & (symbols[1:] < symbols[:-1])
    ):
        order = np.lexsort((symbols, day))
        frame = frame.iloc[order].reset_index(drop=True)
        symbols = symbols[order]
        day = frame.date.to_numpy()
    _require(
        not np.any((day[1:] == day[:-1]) & (symbols[1:] == symbols[:-1])),
        "Duplicate panel keys",
    )
    if not replay:
        _require(
            pd.api.types.is_bool_dtype(frame.tradable) and not frame.tradable.isna().any(),
            "Expected an explicit boolean eligibility mask",
        )
    for name in [*fields, *([] if replay else TARGETS)]:
        _require(
            pd.api.types.is_numeric_dtype(frame[name])
            and not pd.api.types.is_bool_dtype(frame[name])
            and not np.isinf(frame[name].to_numpy(dtype=float, na_value=np.nan)).any(),
            "Expected numeric fields without infinity",
        )
    return frame, symbols.astype(np.int32, copy=False)


def _compute(frame, symbols, spec, function):
    """Partition complete histories, not calendar ranges. No forward or mask columns enter."""
    engine = Sandbox(ROOT, memory_gib=12, timeout=300)
    engine.probe()
    # Select only a few columns before handing this frame to the sandbox.
    # Members here denote source coverage. Tradability is a scoring-only mask.
    frame[MEMBER_SCOPE] = True
    if len(frame) <= BLOCK_ROWS:
        return engine._run_ordered(spec, frame, KEYS, True, function)
    counts = np.bincount(symbols)
    _require(counts.max() <= BLOCK_ROWS, "A single history exceeds sandbox capacity")
    # Bin histories by their start position and cap the last block size.
    blocks = np.empty(len(counts), dtype=np.int32)
    block = total = 0
    for i, n in enumerate(counts):
        if total + n > BLOCK_ROWS:
            block += 1
            total = 0
        blocks[i] = block
        total += n
    assignment = blocks[symbols]
    result = np.full(len(frame), np.nan)
    for i in range(block + 1):
        selected = assignment == i
        chunk = frame.loc[selected].reset_index(drop=True)
        values = engine._run_ordered(spec, chunk, KEYS, True, function)
        result[selected] = values.value.to_numpy()
    return frame[KEYS].assign(value=result)


def _corr(a, b):
    x, y = a - a.mean(), b - b.mean()
    norm = np.sqrt(x @ x) * np.sqrt(y @ y)
    if not np.isfinite(norm) or norm == 0:
        return None
    return float(np.clip((x @ y) / norm, -1.0, 1.0))


def _ratio(v):
    # Repeated decimals can have a nonzero floating standard deviation.
    if len(v) < 2 or v.min() == v.max():
        return None
    sd = v.std(ddof=1)
    return float(v.mean() / sd) if sd > 0 else None


def _stats(values, target, trade, days, offsets, horizon):
    """Equal day weight and average ties on exactly the same paired observations."""
    correlations, ranks, dates = [], [], []
    eligible = matched = withheld = 0
    lo, hi = offsets[0], offsets[-1]
    tradable = int(trade[lo:hi].sum())
    finite = int(np.count_nonzero(trade[lo:hi] & np.isfinite(values[lo:hi])))
    for i, day in enumerate(days):
        sl = slice(offsets[i], offsets[i + 1])
        known = trade[sl] & np.isfinite(target[sl])
        # Entry D+1, exit D+1+h on the observed exchange calendar. Verify
        # censoring independently at both the training and validation endpoints.
        if i + horizon + 1 >= len(days):
            withheld += int(known.sum())
            continue
        valid = known & np.isfinite(values[sl])
        eligible += int(known.sum())
        n = int(valid.sum())
        matched += n
        if n < 3:
            continue
        x, y = values[sl][valid], target[sl][valid]
        if x.min() == x.max() or y.min() == y.max():
            continue
        # Positive scaling guards the Pearson denominator against extreme units.
        a = _corr(x / np.abs(x).max(), y / np.abs(y).max())
        b = _corr(rankdata(x), rankdata(y))
        if a is not None and b is not None:
            dates.append(day)
            correlations.append(a)
            ranks.append(b)
    ic, ric = np.array(correlations), np.array(ranks)
    yearly = {}
    if dates:
        years = pd.DatetimeIndex(dates).year
        yearly = {str(year): float(ric[years == year].mean()) for year in years.unique()}
    return {
        "ic": float(ic.mean()) if len(ic) else None,
        "rank_ic": float(ric.mean()) if len(ric) else None,
        "icir": _ratio(ic),
        "rank_icir": _ratio(ric),
        "valid_dates": len(ric),
        "annual_rank_ic": yearly,
        "tradable_rows": tradable,
        "value_coverage": finite / tradable if tradable else None,
        "eligible_rows": eligible,
        "matched_rows": matched,
        "coverage": matched / eligible if eligible else None,
        "boundary_targets_excluded": withheld,
    }


def _scores(values, trade, targets, *, expected_sign=None, enforce_expected_sign=False):
    dates = values.date.to_numpy()
    offsets = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
    days = dates[offsets[:-1]]
    cut = int(days.searchsorted(np.datetime64(SPLIT), side="right"))
    _require(0 < cut < len(days), "Missing training or validation sessions")
    raw = values.value.to_numpy()
    summary = {}
    for name, start, stop in (("train", 0, cut), ("validation", cut, len(days))):
        summary[name] = {
            f"target_{h}": _stats(
                raw,
                targets[f"target_{h}"],
                trade,
                days[start:stop],
                offsets[start : stop + 1],
                h,
            )
            for h in HORIZONS
        }
    return orient(summary, expected_sign, enforce_expected_sign=enforce_expected_sign)


def orient(summary, expected_sign, *, enforce_expected_sign=True):
    """Record a rejected declaration without assigning a usable orientation."""
    primary = summary["train"]["target_5"]["rank_ic"]
    if enforce_expected_sign or expected_sign is not None:
        issue = expected_sign_status(expected_sign, primary)
        return {
            **summary,
            "primary": "target_5",
            "expected_sign": expected_sign,
            "direction": None if issue else expected_sign,
            "sign_status": issue or "PASS",
        }
    # Legacy archived inputs predate signed proposals.
    return {
        **summary,
        "primary": "target_5",
        "direction": None if primary is None else (-1 if primary < 0 else 1),
    }


def _publish(values, out, key):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = out / f"{key}.parquet"
    with TemporaryDirectory(dir=out) as scratch:
        staged = Path(scratch) / "values.parquet"
        values.to_parquet(staged, index=False, compression="zstd", row_group_size=131072)
        staged.chmod(0o400)
        checksum = file_hash(staged)
        try:
            os.link(staged, dest)
        except FileExistsError:
            _require(
                not dest.is_symlink()
                and dest.is_file()
                and not dest.stat().st_mode & 0o222
                and file_hash(dest) == checksum,
                "Conflicting existing factor export",
            )
    return checksum


def run(
    panel_path: Path, row: dict, out: Path, replay=False, *, enforce_expected_sign=False
) -> dict:
    """Evaluate a Search trial. Persist only raw values in canonical date/ID order."""
    _require(type(replay) is bool, "Expected boolean replay")
    spec, function = _reviewed(row)
    path = Path(panel_path)
    before = path.stat()
    frame, symbols = _project(path, spec.fields, replay)
    if not replay:
        trade = frame.pop("tradable").to_numpy(dtype=bool)
        targets = {
            name: frame.pop(name).to_numpy(dtype=float, na_value=np.nan) for name in TARGETS
        }
    _require(list(frame) == [*KEYS, *spec.fields], "Unexpected sandbox input")
    values = _compute(frame, symbols, spec, function)
    del frame, symbols
    key = row["factor_id"]
    report = {
        "factor_id": key,
        "definition_hash": row["definition_hash"],
        "rows": len(values),
        "finite_values": int(values.value.notna().sum()),
        "replay": replay,
    }
    if not replay:
        report.update(
            _scores(
                values,
                trade,
                targets,
                expected_sign=row.get("expected_sign"),
                enforce_expected_sign=enforce_expected_sign,
            )
        )
    after = path.stat()
    _require(
        (before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_ino, after.st_size, after.st_mtime_ns),
        "Panel changed during execution",
    )
    report["sha256"] = _publish(values, Path(out), key)
    return report
