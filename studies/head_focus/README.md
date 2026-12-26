# Distinguishing leaders after an upper-limit close

How well can a signal order the five strongest predictions on a given day? A positive RankIC across all events can coexist with poor decisions at the top. This study gives top-five pair accuracy and NDCG@2 a combined weight of 90% in parent selection. [The registration](PROTOCOL.md) fixes the sample, search budget, thresholds and tie handling.

## Closed exploratory cohort

The primary model returned three proposals across two field sets. Two further responses reviewed the first proposal, for four verified responses in total. The two intraday proposals were left unreviewed when the search scope changed. No further requests are scheduled for this cohort. The shared daily meter also blocked the alternative model before any call. Every proposal has a separate definition hash. Only a completed, verified pair of reviews allows scoring.

| Proposal | Channel | Review | Training RankIC | Top-five pair accuracy | NDCG@2 | Mean net return of first two |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `9acdce4e` | Prior-session history | Both passed | +0.010668 | 50.4886% | 0.450394 | −0.2098% |

Of 45,995 eligible training observations, 44,824 had a finite score. Pair accuracy covers 971 days and 9,709 non-tied outcome pairs. Its unrounded value is below the strict 50.5% threshold. The proposal cannot qualify for export even if validation performs well. The new proposals' validation results remain sealed at this checkpoint.

### Historical comparator

The [independent review](../review_6d/) reconstructed the previously excluded definition without changing its formula or sign. Its original sample includes consecutive events. Applying the narrower sample removes 27,836 rows and changes the interpretation materially.

| Population | Split | Directed RankIC | Top-five pair accuracy | NDCG@2 | Mean net return of first two |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | 2018–2021 | +0.004986 | 51.4447% | 0.470951 | +0.0613% |
| Original | 2022–2023 | +0.007086 | 52.0954% | 0.466750 | −0.1552% |
| First event | 2018–2021 | +0.003843 | 51.2644% | 0.462329 | +0.0750% |
| First event | 2022–2023 | −0.000006 | 53.0187% | 0.455409 | −0.0285% |

The negative validation RankIC on first events is economically near zero. Its sign fails the registered gate. The historical definition remains separately identifiable under its original sample and cannot count as a newly selected signal. Against 20 prior signals, its highest training mean absolute daily Spearman was 0.307259 over 971 dates.

Daily pair accuracy weights dates equally and gives score ties half credit. NDCG@2 discounts the realized return above that day's lowest return in each of the first two positions. Both are relative measures. Negative absolute returns can still coexist with strong ordering.

## Data and limitations

The event archive contains 97,270 upper-limit closes. Requiring a preceding unpaused, non-limit session leaves 69,434 events. Channel A uses only the prior 60 exchange sessions. For each historical upper-limit close, even the next opening price must precede today's event. Historical turnover above the previous close is measured using adjusted daily VWAP. Channel B aggregates completed minute bars. Its price-limit amounts are proxies based on minutes closing at the limit. They can include trades away from the limit.

A size-flow observation must come from the previous session and be released strictly before the event date. Archive publication dates imply zero timely observations in 2018 and 2019, 1,169 in 2020, 7,487 in 2021, 13,025 in 2022 and 7,953 in 2023. Missing observations are neutral zeros. This sharp coverage shift makes effects dominated by size flows difficult to interpret. No same-day size-flow release is assumed.

See [event counts](evidence/event_counts.json), [initial proposal hashes](evidence/initial_receipts.json), [historical overlap](evidence/legacy_comparison.json) and [the registration digest](evidence/registration.json).

The highest average absolute pairwise Spearman among the three initial proposals was 0.229472. All three passed offline sandbox checks on 45,995 eligible training observations. Neither unreviewed proposal was scored against validation labels.

## Offline verification

The archive requires the original masked development panels, daily and minute partitions, and signed provider receipts. Generation and final validation ended at the change in research scope. The following commands inspect the captured requests and reproduce training evidence without contacting a model.

```sh
python -m studies.head_focus.mine check
python -m studies.head_focus.score preview
```
