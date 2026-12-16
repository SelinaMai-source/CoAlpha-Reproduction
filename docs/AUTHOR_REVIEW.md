# Review guide for the paper authors

This independent implementation follows the [ACL version](https://aclanthology.org/2026.acl-long.538.pdf) and [public prompts](https://github.com/OpenFinMind/CogAlpha_Prompt). We would appreciate clarification on the following choices. The [source inventory](source_manifest.json) and [specification](paper_spec.md) identify the editions used.

## A minimal review

1. Inspect [the profile](../configs/profiles.json) and [the CSI300, 10-session row T1-22](reproduction_matrix.csv).
2. Follow the proposal, review, generation and selection path in [Search](../src/coalpha/search.py). Run **make demo** to check its control flow without a model.
3. Inspect the [reviewed initial parent](../results/v3/parent.json), [fixed-direction ranks](../results/diagnostics/fixed_direction.json) and [estimator results](../results/diagnostics/README.md). The one-parent replay is outside T1-22.
4. Compare the [exit statuses](../results/diagnostics/reference.csv) to the [earlier run ledger](../results/whole_paper_experiment_status.csv). Model and dataset substitutions must be evaluated separately.

## Questions that could change the result

| Source | Choice made here | Clarification sought |
|---|---|---|
| §3.1 and Appendix B | Sample 13 of 21 roles with seed 34. Split 80 slots by quotient and remainder. Share that pool across leaders. | Is the initial sample shared across leaders and restarts? |
| §3.3 | Bind both reviews to the task and the complete formula including scope, direction-independent code and window. Repeat reviews after repair. | Which exact prompt revision, response format, repair limit and reviewer model produced Table 1? |
| §3.4 and B.3 | Orient by development Rank IC. Apply all five floors and empirical quantiles together. Average per-date mutual information with three neighbors. | How are negative signs, ties and MI estimated? Is the percentile population pooled across agents or generations? |
| §3.5–3.6 and B.4 | Rotate qualified parents to fill slots. A single parent permits mutation only. Count terminal proposals independently of scored children. | How are fewer than 32 parents handled? What counts toward 96 after rejection, repair or duplication? |
| Appendix B | At restart keep up to two elites and request fresh seeds. Default plateau stopping is disabled. | What are the exact restart, injection and plateau parameters? |
| §4 | Historical membership, per-instrument available rows, next-open labels, mature labels only, 126-session roll. | What are the provider versions, adjustment conventions, pre-membership warm-up, fit/validation intervals and exact execution settings? |

A sanitized reference trace for one generation with counts before and after each gate would help distinguish a protocol discrepancy from a data discrepancy. No proprietary data or credentials are needed for that review.
