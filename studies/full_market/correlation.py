"""Pairwise-complete, equal-day Spearman correlations on eligible stocks.

Repeated finite masks share work. The optional in-memory Numba backend sorts
each factor only once per day. The SciPy backend computes the same ranks from
scratch on the common observations of each pair of masks.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata

try:
    import numba as nb
except ImportError:  # no acceleration dependency required
    nb = None

MINIMUM = 30
START = pd.Timestamp("2016-01-01")
END = pd.Timestamp("2023-12-31")
KEY = ["date", "instrument_id"]


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(path, column):
    file = pq.ParquetFile(path)
    date_type = file.schema_arrow.field("date").type
    _check(
        pa.types.is_date(date_type)
        or (pa.types.is_timestamp(date_type) and date_type.tz is None),
        "Expected local dates",
    )
    table = pq.read_table(
        path,
        columns=[*KEY, column],
        partitioning=None,
        use_threads=False,
        filters=[("date", ">=", START), ("date", "<=", END)],
    )
    _check(
        len(table) == file.metadata.num_rows and len(table) > 0,
        "Unexpected development horizon",
    )
    day = pc.cast(table["date"].combine_chunks(), pa.timestamp("ns"))
    symbol = pc.cast(table["instrument_id"].combine_chunks(), pa.string())
    _check(not day.null_count and not symbol.null_count, "Null panel keys")
    return day, symbol, table[column]


def _index(path):
    dates, symbols, mask = _read(path, "tradable")
    _check(
        pa.types.is_boolean(mask.type) and not mask.null_count,
        "Expected a complete Boolean mask",
    )
    if len(dates) > 1:
        same_day = pc.equal(dates[:-1], dates[1:])
        ordered = pc.or_(
            pc.less(dates[:-1], dates[1:]),
            pc.and_(same_day, pc.less(symbols[:-1], symbols[1:])),
        )
        _check(
            pc.all(ordered).as_py(), "Panel keys must be unique, ordered by date then symbol"
        )
    use = mask.to_numpy(zero_copy_only=False)
    dt = dates.to_numpy(zero_copy_only=False)[use]
    _check(np.all(dt == dt.astype("datetime64[D]")), "Non-midnight market date")
    edges = np.r_[0, np.flatnonzero(dt[1:] != dt[:-1]) + 1, len(dt)].astype(np.int64)
    return dates, symbols, use, edges


def _numpy_days(values, edges):
    m = values.shape[0]
    result = np.full((len(edges) - 1, m, m), np.nan)
    for day in range(len(edges) - 1):
        a = values[:, edges[day] : edges[day + 1]]
        if a.shape[1] < MINIMUM:
            continue
        masks, inverse = np.unique(np.isfinite(a), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        groups = [np.flatnonzero(inverse == k) for k in range(len(masks))]
        for g, first in enumerate(groups):
            for h in range(g, len(groups)):
                common = masks[g] & masks[h]
                n = int(common.sum())
                if n < MINIMUM:
                    continue
                second = groups[h]
                selected = first if g == h else np.r_[first, second]
                ranks = rankdata(a[np.ix_(selected, common)], axis=1, method="average")
                ranks -= (n + 1) / 2
                left = ranks[: len(first)]
                right = left if g == h else ranks[len(first) :]
                scale = np.outer(np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1))
                block = np.full(scale.shape, np.nan)
                np.divide(left @ right.T, scale, out=block, where=scale > 0)
                result[day][np.ix_(first, second)] = block
                result[day][np.ix_(second, first)] = block.T
    return result


if nb is not None:

    @nb.njit(cache=False)
    def _rank(order, span, size, other, n, out):
        # Twice the centered midrank is integral. Missing keys receive zero,
        # which contributes to neither numerator nor squared rank norm.
        out[:] = 0
        before = 0
        t = 0
        while t < size:
            width = span[t]
            if width == 1:
                loc = order[t]
                if other[loc]:
                    out[loc] = 2 * before + 1 - n
                    before += 1
            else:
                after = before
                for k in range(t, t + width):
                    after += int(other[order[k]])
                mid = before + after - n
                for k in range(t, t + width):
                    loc = order[k]
                    if other[loc]:
                        out[loc] = mid
                before = after
            t += width
        squared = np.int64(0)
        for s in range(len(out)):
            squared += np.int64(out[s]) * out[s]
        return squared

    @nb.njit(cache=False)
    def _sort_and_group(x, flags, order, span, members, sizes, totals):
        m, length = x.shape
        ng = 0
        for i in range(m):
            size = 0
            low, high = np.inf, -np.inf
            for s in range(length):
                v = x[i, s]
                ok = np.isfinite(v)
                flags[i, s] = ok
                if ok:
                    size += 1
                    low = min(low, v)
                    high = max(high, v)
            if size < MINIMUM or low == high:
                continue
            # A signature collision cannot merge masks: compare actual bits.
            found = -1
            for g in range(ng):
                if totals[g] != size:
                    continue
                rep = members[g, 0]
                match = True
                for s in range(length):
                    if flags[i, s] != flags[rep, s]:
                        match = False
                        break
                if match:
                    found = g
                    break
            if found < 0:
                found = ng
                ng += 1
                totals[found] = size
            members[found, sizes[found]] = i
            sizes[found] += 1
            written = 0
            for pos in np.argsort(x[i]):
                if flags[i, pos]:
                    order[i, written] = pos
                    written += 1
            k = 0
            while k < size:
                end = k + 1
                v = x[i, order[i, k]]
                while end < size and x[i, order[i, end]] == v:
                    end += 1
                span[i, k] = end - k
                k = end
        return ng

    @nb.njit(cache=False)
    def _day(x, result):
        m, length = x.shape
        if length < MINIMUM:
            return
        flags = np.empty((m, length), dtype=np.bool_)
        order = np.empty((m, length), dtype=np.int32)
        span = np.empty((m, length), dtype=np.int32)
        ranks = np.empty((m, length), dtype=np.int32)
        members = np.empty((m, m), dtype=np.int32)
        sizes = np.zeros(m, dtype=np.int32)
        totals = np.empty(m, dtype=np.int32)
        norm2 = np.empty(m, dtype=np.int64)
        ng = _sort_and_group(x, flags, order, span, members, sizes, totals)
        for g in range(ng):
            for h in range(g, ng):
                a = members[g, 0]
                b = members[h, 0]
                n = totals[g]
                if g != h:
                    n = 0
                    for s in range(length):
                        n += int(flags[a, s] & flags[b, s])
                if n < MINIMUM:
                    continue
                for ii in range(sizes[g]):
                    i = members[g, ii]
                    norm2[i] = _rank(order[i], span[i], totals[g], flags[b], n, ranks[i])
                if g != h:
                    for jj in range(sizes[h]):
                        j = members[h, jj]
                        norm2[j] = _rank(order[j], span[j], totals[h], flags[a], n, ranks[j])
                for ii in range(sizes[g]):
                    i = members[g, ii]
                    if norm2[i] == 0:
                        continue
                    for jj in range(ii if g == h else 0, sizes[h]):
                        j = members[h, jj]
                        if norm2[j] == 0:
                            continue
                        cross = np.int64(0)
                        for s in range(length):
                            cross += np.int64(ranks[i, s]) * ranks[j, s]
                        value = cross / math.sqrt(float(norm2[i]) * float(norm2[j]))
                        result[i, j] = value
                        result[j, i] = value

    @nb.njit(cache=False, parallel=True)
    def _compiled_days(values, edges):
        m = values.shape[0]
        result = np.full((len(edges) - 1, m, m), np.nan)
        for day in nb.prange(len(edges) - 1):
            _day(values[:, edges[day] : edges[day + 1]], result[day])
        return result


def _all_days(values, edges):
    if nb is None:
        return _numpy_days(values, edges)
    previous = nb.get_num_threads()
    try:
        nb.set_num_threads(min(20, previous))
        return _compiled_days(values, edges)
    finally:
        nb.set_num_threads(previous)


def matrix(panel_path, raw_dir, ids):
    """Return signed mean daily Spearman and valid day counts in caller order.

    Every raw file must include the development panel's entire ordered key set.
    Eligible stocks only are retained in memory. Never replace missing values
    with zero or drop a stock because an unrelated factor is missing.
    """
    ids = list(ids)
    _check(
        len(set(ids)) == len(ids)
        and all(isinstance(k, str) and k and Path(k).name == k for k in ids),
        "Expected unique factor identifiers",
    )
    if not ids:
        return pd.DataFrame(dtype=float), pd.DataFrame(dtype="int64")
    dates, symbols, use, edges = _index(Path(panel_path))
    values = np.empty((len(ids), int(use.sum())), dtype=np.float64)

    def load(i):
        day, names, source = _read(Path(raw_dir) / (ids[i] + ".parquet"), "value")
        _check(dates.equals(day) and symbols.equals(names), "Factor and panel keys differ")
        _check(
            pa.types.is_floating(source.type) or pa.types.is_integer(source.type),
            "Expected numeric factor values",
        )
        values[i] = source.to_numpy(zero_copy_only=False)[use]

    with ThreadPoolExecutor(max_workers=min(len(ids), 4)) as threads:
        list(threads.map(load, range(len(ids))))
    daily = _all_days(values, edges)
    counts = np.isfinite(daily).sum(axis=0)
    means = np.full(counts.shape, np.nan)
    np.divide(np.nansum(daily, axis=0), counts, out=means, where=counts > 0)
    return (
        pd.DataFrame(means, index=ids, columns=ids),
        pd.DataFrame(counts, index=ids, columns=ids),
    )
