"""Independently count Top-5 pairs and verify daily RankIC and NDCG@2 on frozen scores."""

from itertools import combinations

import numpy as np
import pandas as pd
from coalpha.micro_panel import require
from coalpha.state import digest, file_hash, freeze, read
from scipy.stats import rankdata

from .mine import EVIDENCE, KEYS, WORK, panel

MEASURES = ("rank_ic", "head_pair_accuracy", "ndcg_at_2")


def direct(signal, target):
    """Both arrays must already be ordered by ascending instrument ID for stable score ties."""
    if len(signal) < 5 or np.ptp(signal) == 0 or np.ptp(target) == 0:
        return None
    ic = np.corrcoef(rankdata(signal), rankdata(target))[0, 1]
    head = np.argsort(-signal, kind="stable")[:5]
    selected = [
        0.5 if signal[a] == signal[b] else float(target[a] > target[b])
        for a, b in combinations(head, 2)
        if target[a] != target[b]
    ]
    gain = target - np.min(target)
    weights = np.array([1, 1 / np.log2(3)])
    ndcg = (gain[head[:2]] @ weights) / (np.sort(gain)[-2:][::-1] @ weights)
    return ic, np.mean(selected) if selected else np.nan, ndcg, len(selected)


def check():
    frozen = read(EVIDENCE / "frozen.json")
    require(digest(frozen) == digest(read(WORK / "frozen.json")), "Frozen candidates disagree")
    base = panel(training=False)
    records = []
    for row in frozen["evaluated"]:
        path = WORK / "development" / (row["id"] + ".parquet")
        require(file_hash(path) == row["development_sha256"], "Corrupted scores")
        data = base[KEYS + ["tradable", "target"]].merge(
            pd.read_parquet(path), on=KEYS, validate="one_to_one"
        )
        data = data[data.tradable].dropna().sort_values(KEYS)
        for period in ("train", "validation"):
            saved = row[period]
            reports = []
            for _, part in data[data.date.between(*saved["dates"])].groupby("date"):
                estimate = direct(
                    part.value.to_numpy() * row["expected_sign"], part.target.to_numpy()
                )
                if estimate is not None:
                    reports.append(estimate)
            a = np.array(reports)
            require(
                np.isfinite(a[:, 1]).sum() == saved["head_days"]
                and a[:, 3].sum() == saved["head_pairs"],
                "Different number of pairs",
            )
            error = np.abs(
                np.nanmean(a[:, :3], axis=0) - np.array([saved[k] for k in MEASURES])
            )
            require((error < 1e-12).all(), "Independent metric mismatch")
            records.append(
                {
                    "short_id": row["short_id"],
                    "period": period,
                    "head_pairs": saved["head_pairs"],
                    "max_abs_error": float(error.max()),
                }
            )
    summary = {"records": records, "frozen_hash": digest(frozen), "metrics": MEASURES}
    freeze(EVIDENCE / "independent.json", summary)
    print(
        "Verified", len(records), "periods with", sum(r["head_pairs"] for r in records), "pairs"
    )


if __name__ == "__main__":
    check()
