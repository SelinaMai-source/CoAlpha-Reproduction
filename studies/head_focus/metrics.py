"""Training-only ranks, overlap diagnostics and explicit historical comparator."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from coalpha.fitness import daily_spearman
from coalpha.micro_panel import require
from coalpha.panel_mining import event_fitness
from coalpha.state import file_hash, freeze, read
from studies.intraday_v2.mine import check_boundary

from .mine import PLAN, panel
from .panel import KEYS, ROOT, WORK

EVIDENCE = ROOT / "studies/head_focus/evidence"


def split_stats(base, values, sign, *, splits=("train", "validation")):
    """Compute both splits in the ex ante direction. Retain failures as diagnostics only."""
    pd.testing.assert_frame_equal(base[KEYS], values[KEYS])
    out = {}
    for split in splits:
        mask = base.date.between(*PLAN[split]) & base.tradable & base.target.notna()
        feats, labels = values.loc[mask], base.loc[mask, KEYS + ["target"]]
        coverage = float(feats.value.notna().mean())
        try:
            result = event_fitness(
                feats, labels, 2, direction=sign, expected_sign=sign, enforce_expected_sign=True
            )
            status = result.get("status")
            if status:
                # Diagnostics preserve the declared direction even on sign rejection.
                result = event_fitness(feats, labels, 2, direction=sign)
            stats = result["score"]
            out[split] = {
                "dates": PLAN[split],
                "coverage": coverage,
                "day_coverage": result["day_coverage"],
                "rank_ic": stats["rank_ic"],
                "head_pair_accuracy": stats["head_pair_accuracy"],
                "head_pairs": result["head_pairs"],
                "head_days": result["head_days"],
                "ndcg_at_2": stats["ndcg_at_k"],
                "top2_net_return": stats["topk_net_return"],
                "sign_gate": status or "PASS",
            }
        except ValueError as exc:
            if str(exc) != "No evaluable event dates":
                raise
            out[split] = {"dates": PLAN[split], "coverage": coverage, "sign_gate": "NO_DATES"}
    return out


def gate(row):
    for split in ("train", "validation"):
        s = row[split]
        if s["sign_gate"] != "PASS" or not s["rank_ic"] > 0:
            return "DIRECTION_" + split
        if min(s["coverage"], s["day_coverage"]) < PLAN["min_coverage"]:
            return "SPARSE_" + split
        if not (s["head_pair_accuracy"] or 0) > PLAN["head_floor"]:
            return "HEAD_" + split
    return "PASS"


def training_order(records):
    if not records:
        return []
    weights = pd.Series(PLAN["training_weights"])
    frame = pd.DataFrame.from_dict({r["id"]: r["train"] for r in records}, orient="index")
    rank = frame[weights.index].rank(pct=True, na_option="bottom", ascending=False)
    # Rank 1 is best. Convert to a high-is-good empirical percentile.
    scores = (1 + 1 / len(frame) - rank).dot(weights)
    for row in records:
        row["training_fitness"] = float(scores.at[row["id"]])
    return sorted(records, key=lambda row: (-row["training_fitness"], row["id"]))


def reference_files():
    for name in ("intraday", "intraday_v2", "full_market"):
        manifest = read(ROOT / "studies" / name / "evidence/replay.json")
        mapping = manifest.get("mapping") or {
            item["id"]: item["id"] for item in manifest["files"]
        }
        folder = "micro_v2" if name == "intraday_v2" else name
        for key, prefix in mapping.items():
            (path,) = (ROOT / ".local" / folder / "raw").glob(prefix + "*.parquet")
            yield name + "/" + key, path


def references(train):
    """Read physically cut 2018-23 factor values, projecting only eligible training keys."""
    pool, hashes = {}, {}
    for key, path in reference_files():
        # Broad historical series include unscored warm-up years.
        pf = pq.ParquetFile(path)
        idx = pf.schema.names.index("date")
        for i in range(pf.num_row_groups):
            stat = pf.metadata.row_group(i).column(idx).statistics
            require(
                stat
                and stat.has_min_max
                and not stat.null_count
                and pd.Timestamp("2016-01-01")
                <= pd.Timestamp(stat.min)
                <= pd.Timestamp(stat.max)
                <= pd.Timestamp(PLAN["validation"][1]),
                "Reference contains dates outside the development archive",
            )
        hashes[key] = file_hash(path)
        values = pd.read_parquet(
            path,
            columns=KEYS + ["value"],
            filters=[
                ("date", ">=", pd.Timestamp(PLAN["train"][0])),
                ("date", "<=", pd.Timestamp(PLAN["train"][1])),
            ],
        )
        require(not values.duplicated(KEYS).any(), "Duplicate reference observations")
        pool[key] = values.set_index(KEYS).value.reindex(train)
    freeze(WORK / "reference_hashes.json", hashes)
    return pool


def correlations(vec, refs):
    return {
        key: {"mean_abs": rho, "common_dates": n}
        for key, other in refs.items()
        for rho, n in [daily_spearman(vec, other, absolute=True)]
    }


def orthogonal(corr):
    return bool(corr) and all(
        row["mean_abs"] is not None
        and np.isfinite(row["mean_abs"])
        and row["mean_abs"] < PLAN["max_pool_corr"]
        for row in corr.values()
    )


def history_review(base, refs, train):
    folder = ROOT / ".local/review_6d"
    meta = read(folder / "manifest.json")
    source = folder / meta["file"]
    require(
        meta == read(ROOT / "studies/review_6d/evidence.json")
        and meta["oriented"]
        and meta["short_id"] == "6dada59b"
        and meta["expected_sign"] == -1,
        "Unverified comparator",
    )
    check_boundary(source)
    require(file_hash(source) == meta["sha256"], "Historical values changed")
    values = pd.read_parquet(source)
    vec = values.set_index(KEYS).value.reindex(train)
    aligned = base[KEYS].merge(values, on=KEYS, how="left", validate="one_to_one")
    # Restore raw sign exactly once for consistency checking. Do not reorient the file.
    stats = split_stats(base, aligned.assign(value=-aligned.value), -1)
    corr = correlations(vec, refs)
    row = {
        "short_id": meta["short_id"],
        "origin": "historical_reassessment",
        "new_universe": stats,
        "new_universe_gate": gate(stats),
        "pool_correlations": corr,
        "orthogonal": orthogonal(corr),
    }
    freeze(WORK / "historical.json", row)
    return row, meta, source, vec


def prepare():
    base = panel("A", training=False)
    train = base.loc[base.date.between(*PLAN["train"]) & base.tradable].set_index(KEYS).index
    refs = references(train)
    return base, train, refs, history_review(base, refs, train)


if __name__ == "__main__":
    row = prepare()[3][0]
    print(row["new_universe"], row["new_universe_gate"], row["orthogonal"])
    print(max(row["pool_correlations"].items(), key=lambda pair: pair[1]["mean_abs"]))
