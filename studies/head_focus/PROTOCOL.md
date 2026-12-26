# Head ranking in price-limit events

## Population and information sets

The sample requires a close at the upper trading limit after an unpaused exchange session that did not close at the limit. The previous archived population also includes consecutive events. Its separately reassessed signal retains its original eligibility criteria. Its metrics on this narrower population are diagnostic. It occupies one of at most four handoff slots if its original review and independent correlation check pass. It cannot enter parent selection.

The development archive spans 2018 through 2023. Training ends on the last exchange session of 2021. Validation spans 2022 and 2023. A target is available only after the second subsequent close and must mature in the same split as the observation. Both stages use the pre-existing eligibility mask. No later raw partition may enter this study.

Each agent receives one vocabulary. Channel A contains trailing session measurements through T−1, including historical next-opening premiums where both sessions are inside the history. Channel B contains completed intraday turnover bins, directional volume and lagged net flows released before T. Missing lagged flows have a neutral value of zero. The last two 15-minute bins count turnover of minutes closing at the price limit. Those amounts approximate price-limit turnover because the bars contain no transaction-level prices. Neither panel exposes current event times, durations or counts.

## Generation and parent selection

The initial job list, prompt hashes, data hashes and metrics are frozen before the first call. One primary model has seven initial slots. The separate fallback has five conditional slots if the joint meter has insufficient primary capacity. Both models share an absolute cap of 40 external generation, repair and review requests. Only fully verified receipts can enter scoring. A model cannot complete the other model's reviews. Each candidate must pass local temporal and future-perturbation checks before review. Across agents and models a training mean daily absolute Spearman above 0.90 blocks review.

This addendum was sealed after the initial partial batch and the historical comparator check, before any new proposal was scored on validation. A completed model batch may have at most one mutation per channel. No extra paid feedback step is permitted. Within each channel, use only initial dual-approved proposals, excluding sign failures and those with less than 70% coverage by rows or eligible dates. On training data, rank the survivors by mean percentile with weights 45% top-five pair accuracy, 45% NDCG@2 and 10% directed RankIC. Equal values use average ranks. Break score ties by the full identifier in ascending order. The highest scorer supplies the sole parent. An empty eligible set skips mutation. Freeze both parent choices before requesting any child. Feed only the selected source and a generic request to improve head separation. Exclude labels, observed metrics and data from the request.

## Final screen and export

Compute training percentiles across the initial and child proposals with complete training metrics. Rank by the same weighted training score and identifier. Evaluate validation once with the declared direction unchanged. Both splits require positive directed RankIC, top-five pair accuracy strictly above 50.5%, and coverage of at least 70% by rows and eligible dates. An inconsistent economic explanation, sign, measurement unit or formula is a veto. No failed sign may be reversed. No further mutation or gate changes follow validation.

For each candidate, rerank overlapping stocks on each eligible training date with at least three common values. Average absolute Spearman across valid dates. Reject missing correlations and any mean of at least 0.60 against any of the 20 previously selected daily and intraday signals, the separately admitted historical comparator and earlier admissions. Keep at most four signals including that comparator. Recompute all development values in isolation, check training-prefix equality, and export each approved series once in the forecast direction. A partial batch has no authority to admit an unreviewed proposal.

