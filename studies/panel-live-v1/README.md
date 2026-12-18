# Live generation and validation

**Two reviewed CSI300 factors survived four generations.** Both measure how unevenly recent volume was distributed across sessions. They share an economic mechanism. The validation result covers one calendar year and a small search. The paper-scale results remain unreplicated.

[Preregistration](preregistration.json) · [Methods and data audit](METHODS.md) · [Frozen code and lineage](frozen_definitions.json) · [Validation](csi_validation.json) · [Usage and totals](stage_totals.json) · [Search coverage](live_metrics.json) · [All proposal attempts](multiple_testing_registry.csv) · [Transport log](transport_log.csv)

## CSI300, ten-session horizon

The two formulas measure concentration as the sum of squared daily volume shares, H = Σ(vᵢ / Σv)² over a trailing window. The first docstring says Gini. The executable formula computes Herfindahl concentration. The original generated text is preserved with that discrepancy. Both directions were fixed at −1 before validation. In the table a larger score represents more evenly distributed participation relative to its own history.

| Frozen score | 2011–2019 RankIC | 2020 RankIC | Validation / development |
|---|---:|---:|---:|
| 60-session median of H₂₀ minus H₂₀ | 0.01854 | 0.02984 | 1.610 |
| 90-session median of log H₁₀ minus log H₁₀ | 0.01520 | 0.02323 | 1.528 |
| Equal mean of same-day percentile ranks | 0.01868 | 0.02892 | 1.548 |

A prefix check covered the original development observations. The two factors had a mean daily Spearman correlation of 0.503 over 2,178 development dates and 0.494 over 232 validation dates. Their correlation clears the 0.75 ceiling. The composite's signed fractional decay was −54.84%, meaning RankIC increased on the validation slice. Overlapping forward returns and the shared mechanism limit the interpretation of these numbers.

The final schedule bound 16 initial proposals and recorded all four generations. It generated 21 out of 72 nominal evolutionary children, evaluated nine of them and had two unverified feedback groups. The schedule deliberately permits fewer children when parents are scarce. It filled two of 15 possible final places. One factor came from the initial set and the other from a mutation.

## Model and accounting

Ten older unknown rows were previewed and archived before inference. A Pro request returned HTTP 404. Verified responses in this study identify the gateway model as `deepseek-v4.1-flash`. Gateway receipts establish which model the gateway acknowledged. They cannot independently attest to the upstream weights. Server errors, disconnections and missing receipts remain in the transport log. A read-only catalog check with backoff was used after service errors during later stages.

| Stage | Inference attempts | Verified receipts | First-pass batches / attempts | Slots bound / requested | Slots locally valid / checked | Duplicate versions / delivered | Scored | Frozen | Gateway USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Probe | 20 | 18 | 2/3 | 4/5 | 3/3 | 0/10 | 2 | 0 | 9.50 |
| CSI300 | 153 | 142 | 41/45 | 57/62 | 55/57 | 20/65 | 30 | 2 | 72.50 |
| Structure | 126 | 122 | 17/18 | 36/37 | 30/36 | 4/64 | 24 | 1 | 62.50 |
| Safety | 171 | 165 | 39/45 | 54/60 | 40/54 | 16/89 | 23 | 5 | 84.50 |

The probe took 909 seconds of combined process time over 1,164 seconds of wall time. Two of two returned generation replies parsed on the first attempt. Including the missing reply reduces delivery to 2/3. Two of three checked proposals passed locally before repair and three of three after repair. Six of eight code versions passed execution and the temporal checks. The remaining two failed execution. One delivered slot was never evaluated because the attempt budget ended. The sample supports a workflow check only.

The CSI300 schedule took 11,348 seconds including outages. Its two technical segments used 2 and 151 attempts against a combined ceiling of 300. The first stopped before any proposal. Across segments 59 of 60 locally tested versions passed, with no temporal instability observed among the 59. Attempts include unavailable replies. The USD figures measure changes in the gateway's cumulative Flash usage counter. Probe and CSI300 counter increases were 19 and 145 requests. Unacknowledged or rejected attempts can differ from billed usage. These are account deltas, without a claim of per-request charges or settlement in CNY.

The [trial count](registry_summary.json) includes a new trial for each requested proposal slot and each logical repair. Rewrites, review calls and pure formatting retries stay in the transport log. [Missing slots](unfinished-slots.json) from interrupted batches are explicit. Neither an absent reply nor a pending review can enter a frozen pool. The two panel batches account for 167 of the 251 registered attempts. The others relate to the independent ten-session task.

Across all stages 470 inference attempts produced 447 verifiable receipts. One request returned 404. Twenty-two missing receipts were archived, preserving uncertain charges. The Flash usage counter increased by 459 requests and USD 229.00. Counts need not match. The amount is the measured counter change for the study window.

## Two event-panel searches

[Development verification](panel_verification.json) · [Input and vintage audit](panel-input.json) · [Diagnostic registration](diagnostic-plan.json) · [Gate attribution](diagnostics.json)

Both schedules ran four generations using 2018–2023 eligible outcomes only. These metrics describe the data used for discovery. None estimates out-of-sample investment performance. Each row below identifies the first eight characters of the immutable export ID.

**Structure** produced one elite, `cd3ec38b`. It scores the negative deviation of the close from 40-session traded cost divided by 20-session return volatility. The code includes a short-history fallback. Its top-two mean was +4.09 basis points per event date, RankIC 0.0326 and NDCG@2 0.4525. The yearly mean was negative in 2018 and 2019 and positive in 2020–2023. The daily equal-weight event population returned −38.48 basis points on average, negative in each of the six years. One positive mean has little margin for additional trading friction.

In an explanatory check registered after observing the first 18 scores, 23 of 24 scored proposals failed the absolute net return floor and four missed the parent RankIC floor. Failures overlap. The structure search had no selected parent in the first three generations and generated just one evolutionary child out of a nominal 72. A fresh proposal in generation three supplied the surviving factor.

**Safety** produced five elites. Each exported score reverses the raw risk measure. Lift is the percentage-point improvement in avoiding losses below −5% for two selected observations against the same day's available population. The denominator for annual agreement is six. The AUC calculation used 1,403 dates containing both outcomes. All five factors were scored on 1,455 dates for lift.

| ID | Raw risk measure read from executable code | Safety lift | AUC | Safety RankIC | Positive years |
|---|---|---:|---:|---:|---:|
| 64a134c3 | Five-day mean of positive open-to-open moves | 6.29 pp | 0.5933 | 0.1187 | 6/6 |
| 1798b2eb | Five-day mean open-to-open return scaled by smoothed dispersion of opening price levels | 6.02 pp | 0.5704 | 0.0905 | 6/6 |
| ea32c91e | Close location near highs, cumulative positive momentum and turnover | 3.96 pp | 0.5841 | 0.1093 | 5/6 |
| c5647e97 | Mean traded-price location in the daily range weighted by turnover | 4.47 pp | 0.5591 | 0.0794 | 5/6 |
| 295ee002 | Upper wick weighted by turnover relative to its trailing mean | 0.83 pp | 0.5366 | 0.0486 | 4/6 |

The first two use opening prices only. Their original docstrings incorrectly imply upper wicks and previous closes respectively. The second divides a dimensionless return by dispersion in price units and can inherit price-level exposure. Model approval did not catch these interpretation defects. The safety search bound 14 initial slots. It generated 20 of 72 nominal children and evaluated ten. This run alone cannot establish transferability.

**Correlation** was recomputed for all 15 pairs using common eligible dates. The average and maximum absolute values of the mean daily Spearman were 0.371 and 0.659 within the safety batch and 0.378 and 0.534 across batches. Individual days reached 0.986 in absolute correlation across batches. Clearing the mean threshold does not establish economic independence.

**Data handoff** used six frozen orientations. An offline replay after both searches closed produced 11,764,152 rows per factor through 2026-07-24. For each factor every overlapping key and all 8,588,204 development values matched the earlier export, including missingness, at relative tolerance 1e−9 and absolute tolerance 1e−12. Inputs and outputs stay private. No post-cutoff outcome entered the search or the diagnostics.

**Engineering limits** included 30 structure and 34 safety versions with key errors. In 63 of those 64 versions the response declared only the first schema field. Workers correctly limited access to declared inputs. The single-field response example likely contributed to the problem. The published live measurements use the engine at commit `a1d9de3` for the continuation and both event searches. Changes to future prompts cannot improve these recorded outcomes retroactively.

Subsequent engineering work removed the one-column field example from generation and repair responses for these presets. Model code can now rely on the existing allowlist-based field inference without copying a template. An explicit incomplete declaration is rejected before worker allocation with the missing column names. The review prompt also checks units and consistency with the actual formula. Offline tests cover these changes. Their effect on live proposal quality is unmeasured.
