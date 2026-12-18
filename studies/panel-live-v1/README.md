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

The probe took 909 seconds of combined process time over 1,164 seconds of wall time. Two of two returned generation replies parsed on the first attempt. Including the missing reply reduces delivery to 2/3. Two of three checked proposals passed locally before repair and three of three after repair. Six of eight code versions passed execution and the temporal checks. The remaining two failed execution. One delivered slot was never evaluated because the attempt budget ended. The sample supports a workflow check only.

The CSI300 schedule took 11,348 seconds including outages. Its two technical segments used 2 and 151 attempts against a combined ceiling of 300. The first stopped before any proposal. Across segments 59 of 60 locally tested versions passed, with no temporal instability observed among the 59. Attempts include unavailable replies. The USD figures measure changes in the gateway's cumulative Flash usage counter. Probe and CSI300 counter increases were 19 and 145 requests. Unacknowledged or rejected attempts can differ from billed usage. These are account deltas, without a claim of per-request charges or settlement in CNY.

The [trial count](registry_summary.json) includes a new trial for each requested proposal slot and each logical repair. Rewrites, review calls and pure formatting retries stay in the transport log. [Missing slots](unfinished-slots.json) from interrupted batches are explicit. Neither an absent reply nor a pending review can enter a frozen pool. Panel results are recorded separately when both searches have closed.
