"""Signed cross-sectional fitness and deterministic selection."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

METRICS = ("ic", "rank_ic", "icir", "rank_icir", "mi")


def ratio(values):
    deviation = values.std(ddof=1)
    return (
        float(values.mean() / deviation) if np.isfinite(deviation) and deviation > 0 else None
    )


EVENT_METRICS = ("topk_net_return", "ndcg_at_k", "rank_ic", "annual_sign_rate", "head_pair_accuracy", "annual_rank_sign_rate")


def metric_names(config):
    if config.get("fitness_mode") == "topk_event":
        return EVENT_METRICS
    return METRICS if config.get("use_mi", False) else METRICS[:-1]


def metrics(frame, *, min_mi=20, with_mi=False, use_mi=None, mi_sample_dates=None, seed=34):
    """Each date has equal weight. Sampling affects only MI, never IC."""
    enabled = with_mi if use_mi is None else use_mi
    if mi_sample_dates is not None and (
        type(mi_sample_dates) is not int or mi_sample_dates < 1
    ):
        raise ValueError("mi_sample_dates must be a positive integer")
    df = frame[["date", "value", "target"]].replace([np.inf, -np.inf], np.nan).dropna()
    df = df.loc[df.groupby("date").value.transform("size") >= 3]
    x = df.set_index("date")[["value", "target"]]

    def correlations(y):
        residual = y - y.groupby(level=0).transform("mean")
        squared = residual.pow(2).groupby(level=0).sum()
        cov = (residual.value * residual.target).groupby(level=0).sum()
        return (cov / np.sqrt(squared.value * squared.target).replace(0, np.nan)).dropna()

    ic = correlations(x)
    ric = correlations(x.groupby(level=0).rank())
    valid = ic.index.intersection(ric.index)
    ic, ric = ic.loc[valid], ric.loc[valid]
    mutual = []
    if enabled:
        counts = df.groupby("date").size()
        eligible = valid.intersection(counts.index[counts >= min_mi]).sort_values()
        if mi_sample_dates and len(eligible) > mi_sample_dates:
            eligible = eligible.take(
                np.sort(
                    np.random.default_rng(seed).choice(
                        len(eligible), mi_sample_dates, replace=False
                    )
                )
            )
        for _, rows in df[df.date.isin(eligible)].groupby("date", sort=True):
            mutual.append(
                float(
                    mutual_info_regression(
                        rows[["value"]].to_numpy(),
                        rows.target.to_numpy(),
                        random_state=seed,
                        n_neighbors=3,
                    )[0]
                )
            )
    return {
        "ic": float(ic.mean()) if len(ic) else None,
        "rank_ic": float(ric.mean()) if len(ric) else None,
        "icir": ratio(ic),
        "rank_icir": ratio(ric),
        "mi": float(np.mean(mutual)) if mutual else None,
        "valid_dates": len(ic),
        "mi_dates": len(mutual),
    }


def expected_sign_status(expected_sign, raw_rank_ic):
    """Compare *unoriented* training ranks with the ex ante economic direction."""
    if (type(expected_sign) is not int or expected_sign not in (-1, 1)
            or isinstance(raw_rank_ic, (bool, np.bool_))
            or not isinstance(raw_rank_ic, (int, float, np.integer, np.floating))
            or not np.isfinite(raw_rank_ic) or raw_rank_ic == 0):
        return "SIGN_UNVERIFIED"
    return "SIGN_CONTRADICTION" if expected_sign * raw_rank_ic < 0 else None


def sign_audit(expected_sign, measured):
    """Safety classifiers must use the forward return, not the binary proxy."""
    original = measured.get("original", {})
    raw = original.get("return_rank_ic", original.get("rank_ic"))
    status = expected_sign_status(expected_sign, raw)
    if not status and (type(measured.get("direction")) is not int
                       or measured["direction"] != expected_sign):
        status = "SIGN_UNVERIFIED"
    if status:
        return {"status": status, "original": original, "expected_sign": expected_sign,
                "reason": f"Declared {expected_sign!r}, raw training return RankIC {raw!r}"}
    return None


def signed(values, labels, *, expected_sign=None, enforce_expected_sign=False, **options):
    joined = values.merge(labels, on=["date", "instrument_id"], validate="one_to_one")
    original = metrics(joined, **options)
    direction = -1 if original["rank_ic"] is not None and original["rank_ic"] < 0 else 1
    if enforce_expected_sign:
        rejection = sign_audit(expected_sign, {"direction": direction, "original": original})
        if rejection:
            return rejection
        direction = expected_sign
    score = {
        key: (value * direction if key in METRICS[:-1] and value is not None else value)
        for key, value in original.items()
    }
    return {"direction": direction, "original": original, "score": score}


def select(
    rows,
    quantiles,
    floors,
    capacity,
    carry=(),
    *,
    selection_mode="composite_percentile",
    use_mi=False,
    names=None,
):
    if selection_mode not in {"strict_all", "composite_percentile"}:
        raise ValueError("Unknown selection mode")
    names = tuple(names or (METRICS if use_mi else METRICS[:-1]))
    if (
        len(floors) != 2
        or any(len(f) < len(names) for f in floors)
        or len(quantiles) != 2
        or not 0 <= quantiles[0] <= quantiles[1] <= 1
    ):
        raise ValueError("Invalid selection bounds")
    unique = {}
    carry = [r for r in carry if r.get("status", "EVALUATED") == "EVALUATED"]
    for row in rows:
        if row.get("status", "EVALUATED") != "EVALUATED":
            continue
        score = row.get("score") or {}
        if all(score.get(k) is not None and np.isfinite(score[k]) for k in names):
            unique.setdefault(row["ast_hash"], row)
    usable = list(unique.values())
    if not usable:
        return list(carry)[:capacity], [], [], {}
    table = pd.DataFrame([r["score"] for r in usable], index=[r["factor_id"] for r in usable])[
        list(names)
    ]
    means = table.rank(pct=True, method="average").mean(axis=1)
    ranks = means.to_dict()
    ordered = sorted(usable, key=lambda r: (-ranks[r["factor_id"]], r["ast_hash"]))

    def gate(q, floor):
        threshold = pd.Series(floor[: len(names)], index=names, dtype=float)
        if not np.isfinite(threshold).all():
            raise ValueError("Missing metric floor")
        if selection_mode == "strict_all":
            threshold = table.quantile(q).combine(threshold, max)
        passing = table.ge(threshold, axis=1).all(axis=1)
        if selection_mode == "composite_percentile":
            passing &= means.ge(q)
        return [r for r in ordered if passing.at[r["factor_id"]]], threshold.to_dict()

    passed, q_min = gate(quantiles[0], floors[0])
    elite, e_min = gate(quantiles[1], floors[1])
    parents = {r["ast_hash"]: r for r in [*carry, *passed]}
    return (
        list(parents.values())[:capacity],
        elite,
        ordered,
        {
            "selection_mode": selection_mode,
            "quantiles": list(quantiles),
            "qualified_threshold": q_min,
            "elite_threshold": e_min,
            "rank": ranks,
            "qualified": [r["factor_id"] for r in passed],
            "elite": [r["factor_id"] for r in elite],
        },
    )


def freeze_pool(rows, size=20, *, names=METRICS):
    data = list({r["ast_hash"]: r for r in rows if r.get("status", "EVALUATED") == "EVALUATED"}.values())
    if not data:
        return []
    scores = pd.DataFrame(
        [row["score"] for row in data], index=[row["factor_id"] for row in data]
    )
    ranks = scores[list(names)].rank(pct=True).mean(axis=1)
    return sorted(data, key=lambda r: (-ranks[r["factor_id"]], r["ast_hash"]))[:size]


def daily_spearman(left, right, *, absolute=False):
    """Re-rank pairs on common observed identifiers before averaging session correlations."""
    common = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="inner").dropna()
    ranks = common.groupby(level="date").rank()
    z = ranks - ranks.groupby(level="date").transform("mean")
    ss = z.pow(2).groupby(level="date").sum()
    corr = (z.a * z.b).groupby(level="date").sum() / np.sqrt(ss.a * ss.b).replace(0, np.nan)
    valid = corr.where(z.groupby(level="date").size() >= 3).dropna()
    if absolute:
        valid = valid.abs().clip(upper=1.0)
    return (float(valid.mean()), len(valid)) if len(valid) else (None, 0)


class PoolNovelty:
    """One active cohort + selected parents and all elites. Only development rows enter."""

    def __init__(self, limit=0.75, eligible=None):
        if limit is not None and (type(limit) not in (float, int) or not 0 <= limit <= 1):
            raise ValueError("Invalid max_pool_corr")
        self.limit = limit
        self.eligible = eligible
        self.values = {}
        self.elite = set()
        self.seed = set()
        self.parents = set()

    def vector(self, frame):
        series = frame.set_index(["date", "instrument_id"]).value
        return series if self.eligible is None else series.reindex(self.eligible)

    def compare(self, frame):
        if self.limit is None:
            return {}
        data = self.vector(frame)
        best = {}
        for key, ref in self.values.items():
            corr, days = daily_spearman(data, ref)
            if corr is not None and (not best or abs(corr) > abs(best["mean_spearman"])):
                best = {
                    "reference": key,
                    "mean_spearman": corr,
                    "common_dates": days,
                    "threshold": self.limit,
                }
        return best

    def remember(self, key, frame):
        if self.limit is not None:
            self.values[key] = self.vector(frame)

    def selected(self, parents, elites, *, initial=False):
        self.parents = {x["factor_id"] for x in parents}
        if initial:
            self.seed = self.parents.copy()
        self.elite.update(x["factor_id"] for x in elites)
        keep = self.seed | self.elite | self.parents
        self.values = {k: v for k, v in self.values.items() if k in keep}


def moving_block_ci(values, size=20, draws=2000, seed=34):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2 * size:
        return None
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - size + 1, (draws, int(np.ceil(n / size))))
    sample = (starts[..., None] + np.arange(size)).reshape(draws, -1)[:, :n]
    return [float(x) for x in np.quantile(values[sample].mean(axis=1), (0.025, 0.975))]
