# Minute aggregates and event ranking

A seven-layer search tested whether trading activity within a session can help rank **the next open-to-open return** among exchange upper-limit closes. Six factors survived a predeclared correlation and direction screen. Three exceeded 50% pair accuracy among their own first five names in validation. These are conditional ranking statistics. They establish neither a tradable return nor a causal explanation.

## Population and clock

The two archives contain all available upper-limit closing events including repeats. Continuous whole-market minute histories were incomplete. The 2018–2023 daily cross-check found 97,285 eligible closes, 97,270 with minute data, and 82,414 with eligible mature outcomes. The [yearly checks](evidence/development.json) retain data discrepancies. Each event uses exchange-local time, two 120-minute sessions and the official daily close. First extrema are one-based minute indices divided by 240. End-of-session extra ticks are merged with the preceding bin. No lag across sparse events is treated as a daily lag.

The 20 inputs are seven daily marks, six session statistics, four intraday distribution measurements and three price-limit measurements. The closing state is constant by construction. The minute archive carries a 15:00 event clock. A historical arrival timestamp at a particular client cannot be inferred from it.

The signal uses only same-row close information. The masked outcome is adjusted open at t+2 divided by adjusted open at t+1 minus one. A suspended session, an entry at the upper limit or a missing required price prevents evaluation. The outcome mask is kept out of generated functions. The last two sessions at each split are purged where necessary. Training spans 2018–2021, validation spans 2022–2023. The full replay has 149,271 unlabelled rows through 2026-07-24 and matches every development value exactly.

## Search and review

[Protocol](protocol.json) · [Attempt ledger summary](evidence/lock.json) · [All verified scores](evidence/scores.json) · [Source and hypotheses](evidence/library.json) · [Replay fingerprints](evidence/replay.json)

Fourteen roles proposed two ideas each. The 42 trial versions include 14 repair parents. The gateway returned 78 responses across 82 chat attempts, leaving four disconnected calls without individual receipts. Every admitted formula passed field, prefix, future-perturbation, code-review and economic-review checks. Eighteen reached scoring, two lost directional consistency and ten were correlated with retained formulas. The largest absolute mean daily Spearman correlation within the final set was 0.575.

Training RankIC fixes orientation. The mean of training percentile ranks for NDCG@2, head accuracy, oriented RankIC and fraction of positive RankIC years fixes priority. Only strictly positive oriented RankIC in each split, sufficient coverage and absolute mean daily common-pair correlation below 0.60 allow admission. NDCG uses return above the daily minimum and a logarithmic discount. Head accuracy weights dates equally and compares unequal outcomes in up to five predicted leaders, with half credit for tied scores. Dates require at least three observations. The split scores below show training followed by validation.

| Export ID | Signal, after training orientation | RankIC | NDCG@2 | Head pair accuracy |
|---|---|---|---|---|
| 464a1a59 | Longer low-to-touch time relative to turnover | .1274 / .0994 | .4901 / .4728 | .5202 / .5052 |
| cd14d55c | More afternoon activity per touch minute | .1015 / .0736 | .4753 / .4673 | .5135 / .5092 |
| a24fd114 | Afternoon versus morning activity per touch minute | .0164 / .0148 | .4745 / .4711 | .5057 / .5031 |
| ed9826a2 | Lower touch-adjusted afternoon return spread | .0206 / .0033 | .4689 / .4681 | .5074 / .4992 |
| 1efc1551 | Lower occupancy after the first touch | .0485 / .0351 | .4751 / .4664 | .4887 / .4968 |
| 1322ce06 | Lower product of volatility and time at the limit | .0547 / .0539 | .4054 / .4242 | .4628 / .4797 |

**Mechanism audit.** The observed directions of 464a1a59, cd14d55c, ed9826a2 and 1efc1551 contradict the generators' original directional arguments. The code for 464a1a59 also divides by turnover, so higher turnover at constant span raises its raw signed score. Several descriptions conflate touch minutes with a count of separate events. A touch means a minute high at the ceiling, without proof of queue persistence. Automated reviews missed these limitations. The frozen evidence preserves the original claims for review. The other two hypotheses concern late demand and fragile high-volatility participation. Only a24fd114 combines a consistent prior direction and validation head accuracy above chance, by 0.31 percentage points. There is no significance claim.

## Reproduce

Install the project with DuckDB and enable its network-isolated sandbox. The generic daily root supplies partitioned raw daily, adjusted daily and valuation tables. The minute roots supply daily minute partitions. See [the reader](panel.py) for the column and clock checks. Configure gateway credentials locally. The live step requires a reconciled ledger and an authorized transport budget. Search artifacts in this checkout are immutable, so use a fresh study location for a different run.

```bash
python -m studies.intraday.panel --daily "$DAILY" --minutes "$EARLY" "$LATE" --out .local/intraday/development.parquet
python -m studies.intraday.mine --max-attempts 400
python -m studies.intraday.evaluate --freeze
python -m studies.intraday.panel --daily "$DAILY" --minutes "$EARLY" "$LATE" --out .local/intraday/replay.parquet --replay
python -m studies.intraday.evaluate --export "$NEW_EXPORT_DIRECTORY"
python -m pytest -q
```

Only the private working directory holds credentials, observations and individual transport receipts. Each export is a read-only Parquet file with date, instrument_id and value. The manifest binds the content and sample counts. Neither the training target nor generated code travels with the observations.
