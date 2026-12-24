"""Summarize complete Pro receipts under the development cutoff without changing decisions."""

from collections import Counter
import csv
from coalpha.state import file_hash, read
import pandas as pd
import numpy as np
from .__main__ import configure, WORK, MODEL


def main():
    configure()
    from studies.intraday_v2 import evaluate as ev

    ev.check_identity(read(WORK / "identity.json"))
    panel = ev.inputs(ev.PANEL, development=True)
    training = panel[
        panel.date.le("2021-12-31") & panel.target.notna() & panel.tradable
    ].set_index(ev.KEYS)
    sources = sorted((WORK / "agents").glob("*/trials/*.json"))
    requests = [read(f) for f in (WORK / "agents").glob("*/requests/*.json")]
    assert all(
        r["model"] == r["model_requested"] == MODEL and r["response_id"] for r in requests
    )
    stats = []
    columns = {}
    for f in sources:
        if read(f)["status"] != "EVALUATED":
            continue
        proposal = ev.read_reviewed(f)
        k = proposal["factor_id"]
        v = read(WORK / "metrics" / f"{k}.json")
        raw = WORK / "raw" / f"{k}.parquet"
        assert v["panel"] == file_hash(ev.PANEL) and v["raw_hash"] == file_hash(raw)
        assert v["definition_hash"] == proposal["definition_hash"]
        if proposal["fields"] == ["mins_3pct_to_limit"]:
            columns[k[:8]] = (
                pd.read_parquet(raw).set_index(ev.KEYS).value.reindex(training.index)
            )
        r = dict(
            study_model=MODEL,
            agent=proposal["agent"],
            definition_hash=proposal["definition_hash"],
            slot=k[:8],
            declared=proposal["expected_sign"],
            reason=v["reason"],
        )
        for split in ["train", "validation"]:
            x = v.get(split, {})
            r[split + "_raw_rank_ic"] = x.get("original", {}).get("rank_ic")
            r[split + "_pair_accuracy"] = x.get("score", {}).get("head_pair_accuracy")
        stats.append(r)
    if stats:
        with (WORK / "reviewed.csv").open("w", encoding="utf-8", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
    if columns:
        frame = pd.DataFrame(columns)
        ranks = frame.groupby(level="date").rank()
        matrix = ranks.groupby(level="date").corr().groupby(level=-1).mean()
        assert np.isfinite(matrix.to_numpy()).all()
        matrix.to_csv(WORK / "timing_correlations.csv")
        print(matrix.round(6))
    print(
        "Complete calls",
        len(requests),
        "bound",
        sum(read(f)["bound_count"] for f in (WORK / "agents").glob("*/batches/*.json")),
    )
    print("Slots", Counter(read(f)["status"] for f in sources))
    print("Scores", Counter(r["reason"] for r in stats))


if __name__ == "__main__":
    main()
