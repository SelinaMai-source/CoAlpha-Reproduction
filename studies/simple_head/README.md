# Short arithmetic signals for head ranking

This study asks whether a formula using just two or three observations can order the five strongest forecasts within a day. The [registered contract](evidence/protocol.json) fixes the feature vocabulary, training objective, provider ceiling and selection criteria before generation. The separate historical reassessment is the only imported comparator.

## Event sample

An observation requires an equity to close at its upper price limit after an unpaused exchange session that did not close at that limit. From the next opening price to the following close, the target subtracts five basis points on each side. Its entire measurement window must fall within the same split. The tradability mask and outcome dates never appear in model inputs.

| Period | Events | Mature, tradable observations | Complete 120-session history |
| --- | ---: | ---: | ---: |
| Training, 2 January 2018 to 31 December 2021 | 47,841 | 45,995 | 45,792 |
| Validation, 1 January 2022 to 29 December 2023 | 21,593 | 20,762 | 20,917 |

[Yearly counts and panel fingerprints](evidence/panels.json) are available for inspection. The two physically distinct tables share only keys, eligibility, the evaluation target and its maturity date.

* **Channel A** exposes the prior adjusted closing price and six statistics for each trailing 60 and 120 exchange sessions. They cover counts of prior limit closes, mean subsequent opening premium, highest adjusted high, lowest adjusted low, average daily share volume and average daily traded amount. All windows end on T−1. Each measured premium requires both the limit close and its following opening inside the window. A complete window with no qualifying event gets a neutral zero.
* **Channel B** exposes four columns. They measure shares and CNY traded in minutes with rising or falling closing prices. Flat minutes enter neither bucket. The first minute compares against the opening price.

## Decision process

1. Require a single arithmetic return with two or three distinct inputs, at most three binary operations and no more than two arithmetic levels. Only addition, subtraction, multiplication and division are valid. Reject every numerical constant, call, assignment, time shift and cross-channel reference. Test temporal truncation and future-only perturbations in the sandbox.
2. Compare eligible training cross-sections across all agents. A mean daily absolute Spearman correlation above 0.85 stops a proposal before the two model reviews. Correlations use common nonmissing instruments, reranked daily.
3. Within each channel, rank dual-approved initial proposals with positive directed training RankIC and adequate coverage by training percentiles. Top-five pair accuracy and NDCG@2 each have 45% weight, directed RankIC has 10%. At most one parent per channel can receive one mutation. The parent selection uses no validation outcomes.
4. Seal the definitions. Require the declared sign to hold, positive directed RankIC, at least 70% row and date coverage and top-five accuracy strictly above 50.5% in **each** split. Reject inconsistent semantics. In training fitness order, keep every passing signal whose training mean daily absolute Spearman is strictly below 0.60 against the historical comparator and all prior admissions. No export count cap applies.

Daily pair accuracy gives tied predictions half credit and skips pairs with identical outcomes. NDCG@2 measures discounted gain above the day's minimum return against the ideal ordering. Neither criterion guarantees positive absolute returns.

## Historical comparator

The [independent reconstruction](../review_6d/) confirmed the original code and corrected its written definition. The [separate measurement](evidence/historical.json) preserves the original event population for its historical status.

| Population | Split | Directed RankIC | Top-five pair accuracy | NDCG@2 | Mean net return of first two |
| --- | --- | ---: | ---: | ---: | ---: |
| Original, including repeated events | Training | +0.004986 | 51.4447% | 0.470951 | +0.0613% |
| Original, including repeated events | Validation | +0.007086 | 52.0954% | 0.466750 | −0.1552% |
| First event | Training | +0.003843 | 51.2644% | 0.462329 | +0.0750% |
| First event | Validation | −0.000006 | 53.0187% | 0.455409 | −0.0285% |

On the restricted validation sample, the near-zero RankIC has the opposite sign. The historical candidate fails the new direction gate. Its original qualification is reported separately and never counted as a new discovery.

## Reproduction

The study requires the prior development event panels, original daily market partitions and verified historical comparator. All private study inputs, provider receipts, ledgers and local outputs are confined to the dedicated workspace under `.local/simple_head`. Only the generate command contacts the configured HTTPS gateway. It checks the shared subscription, attempts the primary Pro model first and permits an independently accounted Flash run only when insufficient room remains for the primary model. The ceiling covers 36 new transport attempts across both models, including repairs and reviews. A receipt-based estimate protects against a lagging usage counter.

```sh
python -m studies.simple_head.panel --daily "$DAILY_ROOT"
python -m studies.simple_head check
python -m studies.simple_head legacy
python -m studies.simple_head generate
```

Record any semantic exclusions in [the review file](evidence/exclusions.json) before sealing validation. Calling freeze ends generation. Each exported series already contains its declared orientation exactly once.

```sh
python -m studies.simple_head freeze
python -m studies.simple_head export --output "$NEW_EXTERNAL_DIRECTORY"
```
