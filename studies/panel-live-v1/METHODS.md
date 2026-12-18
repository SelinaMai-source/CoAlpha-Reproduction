# Live study protocol

See [the frozen hypotheses](preregistration.json), [provider change](transport-amendment.json), [bounded continuation](probe-continuation.json) and [input fingerprints](panel-input.json). All three searches share the small [gf_light schedule](../../configs/profiles.json). This study tests live generation, review and rejection under a budget. Reproducing the full paper requires the separate reference runs.

## Inputs and timing

The CSI300 exercise uses the standard daily OHLCV task. It scores 10-session outcomes in 2011–2019. The [offline validator](../../scripts/validate_light_pool.py) checks the development prefix first. Only after search termination does it measure 2020 RankIC, keeping the direction of each factor fixed. A negative validation to development ratio means the effect reversed. A missing denominator yields an undefined ratio. The validator distinguishes frozen factors from diagnostic initial parents.

The two generic event searches use a different physically truncated daily panel. Each key is unique. A separate preparer constructs the input from historical daily observations, including earlier observations for instruments that subsequently disappear. Session offsets use the exchange calendar. Missing bars never become zero-volume days.

| Column | Contract |
|---|---|
| date, instrument_id | Session and instrument key in ascending order |
| open, high, low, close | Post-adjusted price in CNY, using the cumulative adjustment through that session |
| volume, amount | Shares divided by that adjustment, traded amount in CNY |
| turnover | Vendor daily turnover as a fraction. The denominator was not independently established. |
| forward_return | Next session open to second session close, net of five basis points on each leg |
| eligible | Observed event satisfying the entry and maturity conditions |
| matured_on | Actual session on which the closing price for the target is available |

The last three columns belong to the evaluator. A worker receives only the declared price and activity fields for each instrument in chronological order. Neither outcomes nor eligibility enter the function. The language model receives definitions and feedback, with no row-level panel. The first four years, 2014–2017, provide history only. Both the last bar and the last label maturity fall on 2023-12-29. Presets reject any input with a later observation or maturity than the declared cutoff.

The input contains 8,588,204 rows from 5,251 instruments. The scoring mask starts with 69,280 events in 2018–2023. It excludes 4,337 observations opening at the next upper price limit, including 2,207 that subsequently reopened. Another 444 events lack at least one of the next two observations. Exclusion reasons overlap. There are 64,517 usable outcomes on 1,455 dates, of which 14,150 are below −5%. The net label is `close[t+2] * 0.9995 / (open[t+1] * 1.0005) - 1`. It is conditional on observing the exit. Top-k label means do not establish implementable portfolio returns.

## Source audit and limitations

- Hashes were checked for 370 historical source partitions. All 8,588,204 rows matched the supplier by stable ID and day on close, volume, amount, ceiling and adjustment. Nonmissing turnover matched the supplied fraction. Five eligible events lack turnover.
- An independent positive-price, volume and amount screen found all 5,251 supplier IDs in the panel. The 473 additional rows comprised 471 suspension records and two ticker-transition overlaps. A current snapshot cannot establish completeness of all upstream vintages.
- Among eligible events, the source maintenance timestamp followed the next session's open for 5,835 price records, 26,101 adjustment records and 123 ceiling records. These stamps do not establish first publication times. Truncation and future perturbations test code causality only. Point-in-time availability of every historical revision remains unverified.
- The sample excludes 156 otherwise buyable observations without an exit close. There were 2,037 exits at a lower price limit including 112 locked all day. Assuming fills at that close may overstate the achievable result.

## Selection

Both presets require local validation and both model reviews. Before review the framework executes independent prefix truncations and future perturbations at 40% and 75% of history. A mismatch rejects the implementation. A declared-window mismatch alone generates a warning. Eligible observations must have at least 70% valid scores. Each search rejects redundant signals using the absolute value of the mean daily Spearman correlation with retained reference signals, at a threshold of 0.70. The CSI300 reference for this diagnostic is 0.75. Pool comparisons across independent searches remain descriptive.

- [Price and volume structure](../../configs/chip_structure_ohlcv.json) orients the series by development RankIC. It measures mean daily top-two net return, NDCG at two, RankIC and yearly direction agreement. Gains for NDCG are measured above the day's minimum outcome.
- [Left-tail safety](../../configs/left_tail_risk.json) orients the series by safety lift. A higher score predicts a safer observation. Lift subtracts the same-day fraction avoiding losses below −5% from the selected fraction. The other metrics are daily class separation AUC, RankIC against binary safety and the fraction of years with positive lift. AUC requires both classes.
- Each enabled metric has a floor. Average percentile rank must reach 0.65 for parents and 0.80 for elites. Years with eligible opportunities but no usable scores stay in the annual denominator. Mutual information is disabled. A search with no elite is an empirical failure of its hypothesis. An interrupted run has no publishable final pool.

## Running against a prepared development file

These commands require provider credentials and consume live inference requests. The panel file must be prepared separately and retained privately. Reuse the same run ID only for an identical checkpoint. Each fresh ID has a separate request budget.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export DEEPSEEK_STREAM=1 DEEPSEEK_TIMEOUT=240 DEEPSEEK_GENERATION_BATCH_SIZE=3
python -m coalpha ledger reconcile --older-than-minutes 30 --mark failed --dry-run
# Inspect the affected requests before confirming the same operation without --dry-run.
python -m coalpha mine --profile gf_light --dataset CSI300 --horizon 10 --run-id example-small --max-attempts 20
# After checking the probe, use a new ID and a 300-attempt ceiling for the full schedule.
python -m coalpha mine --profile gf_light --dataset CSI300 --horizon 10 --run-id example-full --max-attempts 300
python scripts/validate_light_pool.py --run-id example-full --include-parents --output .local/validation.json
python -m coalpha mine-panel --inputs "$PANEL" --schema configs/chip_structure_ohlcv.json --run-id example-structure --max-attempts 300 --export-values
python -m coalpha mine-panel --inputs "$PANEL" --schema configs/left_tail_risk.json --run-id example-safety --max-attempts 300 --export-values
python scripts/audit_panel_pool.py --inputs "$PANEL" --structure-run example-structure --risk-run example-safety --output .local/pairs.json
python scripts/audit_live.py --paper example-small --paper example-full --panel example-structure --panel example-safety --output .local/report
~~~

Only an offline caller can invoke `iter_frozen_values` with unlabelled data after selection. It validates identities, the final pool and orientations. Check the entire overlapping history against the development export before releasing any values. Each export has exactly three columns, `date`, `instrument_id` and `value`. The manifest contains the export ID and file SHA-256. No inference request, retraining or reselection is part of replay.

### Receipt handling

The normal default halts on uncertain billing. The [technical continuation](transport-recovery.json) explicitly opted into `COALPHA_DEFER_RECEIPTS=1` for bounded exploratory searches with unlimited monetary authorization. A lost transport consumes an attempt and leaves an unknown billing entry. The client records the missing reply and may continue to other slots within this one live process. Same-key retries are refused. After three consecutive unverified replies the process stops. A new session still requires review of existing uncertain entries. Aged records were reconciled after 30 minutes. Archiving a failed transport makes no assertion about whether it was charged.
