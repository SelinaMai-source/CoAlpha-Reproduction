# A seven-level daily equity factor library

[Study results](evidence/REPORT.md) · [Protocol](protocol.json) · [Attempts](evidence/attempts.csv) · [Independent semantic audit](semantics.json) · [Frozen formulas and review evidence](evidence/frozen.json) · [Replay checksums](evidence/replay.json)

This study asks whether a causal daily formula predicts the cross-sectional order of subsequent returns. The unit of observation is one listed security on one trading day. It uses CogAlpha's 21 roles across seven levels, an isolated code worker, two model reviewers, bounded repairs and one fixed allocation of initial proposals. It does not test the full evolutionary schedule of the paper.

## What each step can see

| Step | Data and decisions |
|---|---|
| [Panel](panel.py) | Read separate yearly and monthly source partitions through December 2023. Filter listing anniversaries, time-stamped status changes, suspensions and one-price limit days. Keep historical prices for trailing calculations. |
| [Proposal and review](mine.py) | Send field definitions, economic task and candidate code to a text model. Local workers test 64 training histories at two cut points, each with an independently truncated prefix and a perturbed future. They also check the terminal lookback, finite coverage and variation. Labels and market rows stay local. |
| [Scoring](score.py) and [worker](evaluate.py) | Verify both approvals against task, source and definition hashes. Each worker receives only the declared raw fields. Compute daily IC and RankIC on the full eligible universe. Raw signal values stay in private storage. |
| [Eligibility](freeze.py) | Apply the independent sign, dimension, window and formula audit, minimum primary coverage and number of dates, positive sign agreement after orientation, and the training composite percentile. |
| [Correlation](correlation.py) | Rerank ties on each common cross-section. Require at least 30 observations per day. Exclude undefined pairs and absolute mean daily Spearman at or above 0.60. Cycle through the seven levels in order, taking each level's highest remaining training score. |
| [Replay](replay.py) | Bind the source snapshot to the freeze receipt, recompute on unlabelled data through 2026-07-24 and demand exact development keys and values, including missing positions. Apply the training sign and publish three-column files only after every file passes. |

## Measurement

Raw open, high, low and close use CNY per share. Volume uses shares, amount and float capitalization use CNY, and turnover is a fraction. The eligible time is the close. Rolling formulas use available instrument observations. Unadjusted prices can exhibit corporate-action jumps. The data archive cannot establish the delivery time of every past correction.

Training spans 2016–2021. Development validation spans 2022–2023. The primary label is the adjusted opening return from session t+1 to t+6. The secondary label ends on t+11. Each endpoint uses the market calendar, excluding missing prices, suspended trading, an upper-limit entry, a lower-limit exit or an exit outside the same segment. These exclusions affect labels only. The label measures gross returns conditional on execution.

The five-session training RankIC fixes orientation. Multiply the daily Pearson IC, RankIC and RankICIR by that sign, compute their percentile ranks among unique reviewed formulas with sufficient coverage, then average the three percentiles. RankICIR is the daily mean divided by the daily sample standard deviation. Mutual information is disabled. The secondary horizon does not control selection. Validation enters the sign check, so its statistics are descriptive. Overlapping labels induce serial dependence.

Model reviewers can accept erroneous comments. After observing discrepancies during this run, we added a [separate blinded reading](review_protocol.md) of the source and economic narrative. The reviewer had no access to the score tables. Flags reject clear formula, object, direction, timing or unit contradictions. This additional check is disclosed separately from the original protocol. The audit binds to this set of trial IDs. Repeating generation with a different model response requires a new audit.

## Run from the repository root

Use the pinned environment, Bubblewrap and a licensed daily snapshot. The snapshot must provide the columns read by `panel.py` in `daily_raw`, `daily_post_adjusted`, `daily_valuation`, `trade_calendar`, `instruments` and `special_treatment`. Keep credentials in a private environment file. The model step sends billable requests with an aggregate limit of 300. Resolve any pre-existing pending receipts first. A disconnected review has no verified approval and contributes no factor.

```bash
umask 077
python -m studies.full_market.panel --source-root "$SOURCE_ROOT"
python -m studies.full_market.mine
python -m studies.full_market.score
```

Inspect the trial code, docstrings and mechanisms without the performance files. Record each reviewed factor ID with a verdict and explanation in `semantics.json`. Verify that every generation batch and reviewer has terminated before closing the run.

```bash
touch .local/full_market/search.closed
python -m studies.full_market.freeze
python -m studies.full_market.panel --source-root "$SOURCE_ROOT" --replay \
  --freeze studies/full_market/evidence/frozen.json
python -m studies.full_market.replay --output "$NEW_PRIVATE_DIRECTORY"
python -m studies.full_market.report
python -m studies.full_market.verify
python -m pytest -q
```

If a batch stops after generation, first audit the ledger and the failed receipts. An explicitly abandoned batch requires a separate local marker named `close_unverified` next to `search.closed`. It records each outstanding slot as rejected. It cannot approve a proposal, erase an existing receipt or settle a charge.

Use a fresh output path and an isolated workspace for a new experiment. Existing receipts are immutable. The release directory is owner-traversable only. Files are read-only. Only the manifest and numeric values cross this boundary. The evidence directory contains no source market observations.
