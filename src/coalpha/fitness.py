"""Signed cross-sectional fitness and deterministic selection."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

METRICS = ("ic", "rank_ic", "icir", "rank_icir", "mi")


def ratio(values):
    deviation = values.std(ddof=1)
    return float(values.mean() / deviation) if np.isfinite(deviation) and deviation > 0 else None


def metrics(frame, *, min_mi=20, with_mi=True, seed=34):
    pearson, spearman, mutual = [], [], []
    for _, rows in frame[["date", "value", "target"]].dropna().groupby("date", sort=True):
        x, y = rows.value, rows.target
        if len(rows) < 3 or x.nunique() < 2 or y.nunique() < 2:
            continue
        pearson.append(x.corr(y))
        spearman.append(x.rank().corr(y.rank()))
        if with_mi and len(rows) >= min_mi:
            mutual.append(mutual_info_regression(x.to_numpy().reshape(-1, 1), y.to_numpy(),
                                                random_state=seed, n_neighbors=3)[0])
    ic, ric = pd.Series(pearson, dtype=float), pd.Series(spearman, dtype=float)
    return {
        "ic": float(ic.mean()) if len(ic) else None,
        "rank_ic": float(ric.mean()) if len(ric) else None,
        "icir": ratio(ic), "rank_icir": ratio(ric),
        "mi": float(np.mean(mutual)) if mutual else None,
        "valid_dates": len(ic), "mi_dates": len(mutual),
    }


def signed(values, labels):
    joined = values.merge(labels, on=["date", "instrument_id"], validate="one_to_one")
    original = metrics(joined)
    direction = -1 if original["rank_ic"] is not None and original["rank_ic"] < 0 else 1
    score = {key: (value * direction if key in METRICS[:-1] and value is not None else value)
             for key, value in original.items()}
    return {"direction": direction, "original": original, "score": score}


def select(rows, quantiles, floors, capacity, carry=()):
    usable = [row for row in rows if row.get("score") and
              all(row["score"].get(m) is not None for m in METRICS)]
    unique = {}
    for row in usable:
        unique.setdefault(row["ast_hash"], row)
    usable = list(unique.values())
    if not usable:
        return list(carry)[:capacity], [], [], {}
    table = pd.DataFrame([row["score"] for row in usable], index=[r["factor_id"] for r in usable])
    table = table[list(METRICS)]
    q_min, e_min = (table.quantile(q).combine(pd.Series(floor, index=METRICS), max)
                    for q, floor in zip(quantiles, floors, strict=True))
    means = table.rank(pct=True, method="average").mean(axis=1)
    ranks = {r["factor_id"]: float(means.at[r["factor_id"]]) for r in usable}
    ordered = sorted(usable, key=lambda r: (-ranks[r["factor_id"]], r["ast_hash"]))
    elite = [r for r in ordered if table.loc[r["factor_id"]].ge(e_min).all()]
    passed = [r for r in ordered if table.loc[r["factor_id"]].ge(q_min).all()]
    parents = {r["ast_hash"]: r for r in [*carry, *passed]}
    return list(parents.values())[:capacity], elite, ordered, {
        "qualified_threshold": q_min.to_dict(), "elite_threshold": e_min.to_dict(), "rank": ranks,
        "qualified": [r["factor_id"] for r in passed], "elite": [r["factor_id"] for r in elite],
    }


def freeze_pool(rows, size=20):
    unique = {row["ast_hash"]: row for row in rows}
    if not unique:
        return []
    data = list(unique.values())
    by_id = pd.DataFrame([row["score"] for row in data], index=[row["factor_id"] for row in data])
    ranks = by_id[list(METRICS)].rank(pct=True).mean(axis=1)
    return sorted(data, key=lambda row: (-ranks[row["factor_id"]], row["ast_hash"]))[:size]


def moving_block_ci(values, size=20, draws=2000, seed=34):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2 * size:
        return None
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - size + 1, (draws, int(np.ceil(n / size))))
    sample = (starts[..., None] + np.arange(size)).reshape(draws, -1)[:, :n]
    return [float(x) for x in np.quantile(values[sample].mean(axis=1), (.025, .975))]
