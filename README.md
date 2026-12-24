# CogAlpha reproduction

[DeepSeek V4 Pro · intraday study, partial results](studies/intraday_pro/README.md) · [Review evidence](studies/intraday_pro/evidence/progress.json)

[Minute microstructure study · signed proposals and separate validation](studies/intraday_v2/README.md)

[![Engineering tests](https://github.com/SelinaMai-source/CoAlpha-Reproduction/actions/workflows/engineering.yml/badge.svg?branch=main)](https://github.com/SelinaMai-source/CoAlpha-Reproduction/actions/workflows/engineering.yml)
[ACL 2026 paper](https://aclanthology.org/2026.acl-long.538/) · [Upstream prompts](https://github.com/OpenFinMind/CogAlpha_Prompt/tree/69387e2e227b031d7a76c1f7533a1c874efa96f1) · [中文指南](README.zh-CN.md) · [Author review](docs/AUTHOR_REVIEW.md)

An independent implementation of CogAlpha, a framework that uses language models to propose financial factors as code. This repository traces a proposal from its prompt and data boundary through review, evolutionary selection, rolling prediction and a Qlib portfolio.

**Reproduction status** · The engineering pipeline is testable offline. An earlier bounded search produced one initial parent and zero final factors. The [live light-profile study](studies/panel-live-v1/README.md) subsequently froze two related volume concentration factors and validated them in 2020. **Full paper metrics remain unreplicated.** See [measured results and blockers](results/diagnostics/README.md) and the [69-row experiment registry](docs/reproduction_matrix.csv).

[Full-market daily factor library](studies/full_market/README.md) · A seven-level live search with a development-only freeze and exact causal replay.

[Intraday event study](studies/intraday/README.md) · Minute aggregates, top-five pair accuracy, independent validation and read-only replay.

**Training direction check** · New paper, panel and study runs require a mechanism and an integer `expected_sign` of +1 or −1 before scoring. The sign refers to future returns, even for a safety score. An opposite raw training RankIC gives `SIGN_CONTRADICTION`. Missing, zero or nonfinite evidence gives `SIGN_UNVERIFIED`. Neither case enters the pool. Historical unsigned archives retain their original orientation and hashes. Separate signed study outputs use `signed-v1`.

## Run the offline example

Use Python 3.13 and the [pinned TA-Lib setup](.github/workflows/engineering.yml). No credentials, inference or market data are required for the example.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt pytest==9.1.1
make demo
make readiness
make test
~~~

The demo exercises screening, three evolutionary operations, checkpoint replay and deliberate failure cases with deterministic fixtures. It produces no empirical performance claim. The readiness inventory checks local fingerprints and configured model names without network requests.

## Run a small search

With a working Bubblewrap sandbox, run `make demo-light` to exercise the complete `gf_light` schedule on synthetic inputs with an offline model client. A skipped test means the sandbox was unavailable. The test runs seven initial roles, 16 proposals and four generations, including deliberate duplicate candidates. The final pool holds up to 15 factors. Inspect actual coverage before comparing runs.

| Choice | `gf_light` | `paper_reference` and `deepseek_reproduction` |
|---|---|---|
| Selection | Mean percentile across four signed metrics plus a floor on each | Each metric must clear its own quantile and floor |
| Mutual information | Off by default, optionally sample dates with a fixed seed | All qualifying dates |
| Numerical duplicates | Reject absolute mean daily Spearman above 0.75 on overlapping development rows | No additional correlation threshold |
| Reviews | Two by default, optional local-only screening | Both required |

Use the [generic panel interface](src/coalpha/panel_mining.py) to mine an independently prepared Parquet file keyed by `date` and `instrument_id`. Adapt the [example schema](configs/panel.example.json) to your fields. Supply either `cross_sectional` for IC, Rank IC and their stability ratios or `topk_event` for equal-weight daily Top-K net return, NDCG@K, conditional Rank IC and annual sign agreement. The first command below runs entirely offline. The second uses a configured provider and a ceiling of 20 transport attempts, including retries. A capped run may stop before the first generation completes.

~~~bash
export PYTHONPATH=src
python -m coalpha mine-panel --inputs .local/panel.parquet --schema configs/panel.example.json --run-id check --check-only
python -m coalpha mine-panel --inputs .local/panel.parquet --schema configs/panel.example.json --run-id trial-01 --max-attempts 20 --export-values
~~~

Use only fields observable at the decision time. Target, maturity and eligibility columns stay outside the worker. The model sees field descriptions, generated source and aggregate feedback. Without row maturity dates, scoring excludes the last `horizon` sessions. Factor sources and metadata stay in `.local/panel_runs/<run-id>/`. Exported values are direction-adjusted, read-only Parquet files with columns `date, instrument_id, value`. See the [execution guide](README.zh-CN.md) for scoring, cost units and audited recovery of old unknown transport records.

## Follow a factor through the implementation

~~~mermaid
flowchart LR
    A[Point-in-time inputs] --> B[Task and prompt]
    B --> C[Candidate code]
    C --> F[Static checks, sandbox, time checks and duplicate filters]
    F -->|Invalid code| E[At most two repairs]
    F -->|Duplicate| R[Reject]
    E --> F
    F -->|Valid| D[Code and economic reviews]
    D -->|Flag| E
    D -->|Pass| G[Development fitness]
    F -->|Local-only mode| G
    G --> H[Qualified parents]
    H -->|Feedback and evolution| C
    G --> I[Frozen elites]
    I --> J[Rolling prediction]
    J --> K[Qlib portfolio]
~~~

| Paper section | Implementation | What to inspect |
|---|---|---|
| §3.1–3.2 | [Prompts](src/coalpha/prompts.py) · [Contracts](src/coalpha/contracts.py) | Seven levels, 21 roles, five rewrite styles, field availability |
| §3.3 | [Message validation](src/coalpha/exchange.py) · [Sandbox](src/coalpha/factor.py) | Local slot bindings, repairs, future perturbation, sparse histories |
| §3.4 | [Fitness](src/coalpha/fitness.py) | Signed IC, Rank IC, stability, mutual information and both selection gates |
| §3.5–3.6 | [Search](src/coalpha/search.py) · [Schedule](src/coalpha/schedule.py) | Parent sampling, mutation, crossover, restarts and generation counts |
| §4 and Appendix B | [Data](src/coalpha/data.py) · [Evaluation](src/coalpha/paper.py) | Membership, label maturity, rolling windows and net excess returns |
| Tables and ablations | [Configuration](configs/) · [Comparators](docs/comparator_protocols.md) | Reference conditions, substitutions and unavailable inputs |

[Source pins](docs/source_manifest.json) · [Paper specification](docs/paper_spec.md) · [Assumptions](docs/paper_assumptions.md) · [Detailed audit](docs/paper_audit_full.csv) · [Earlier runs](REPRODUCTION_REPORT.md)

## Reproduce a measured diagnostic

With the [authorized CSI300 data and Qlib environment](docs/data_interface.md) matching the published fingerprints, replay the same reviewed parent under two estimators. This path checks the independent review receipt on main and never adds the parent to a search pool.

~~~bash
export PYTHONPATH=src
git worktree add --detach ../archive-factor-v3 origin/因子_v3
git worktree add --detach ../archive-reader 26cf87f5e5fdd090406c3285752c05f56d2077bb
PYTHONPATH=../archive-reader/src python -m coalpha --root ../archive-reader verify-archive --archive ../archive-factor-v3
python -m coalpha replay-reviewed --archive ../archive-factor-v3 --run-id parent-study --model Ridge
python -m coalpha replay-reviewed --archive ../archive-factor-v3 --run-id parent-study --model LightGBM
python scripts/trace_parent.py ../archive-factor-v3 .local/fixed-direction.json
~~~

The original model configuration requires a locally served gpt-oss-120b and matched data. The alternative DeepSeek profile is a separate method experiment. Read the [execution guide](README.zh-CN.md) before starting a live search. A full reference search schedules 48,384 terminal child slots before reviews, repairs and intermediate generations. The live validation command has a separate 20-attempt ceiling.

## Artifacts and review

[Archive 01](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/因子_v1) · [Archive 02](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/因子_v2) · [Archive 03](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/因子_v3) · [Archive policy and pinned readers](docs/BRANCHES.md)

Main contains the framework, tests and evidence. Archive branches preserve search outputs, including failures, with their original qualification status. Credentials, provider files and raw requests stay local. For a discrepancy, use the [review checklist](docs/AUTHOR_REVIEW.md) and include only sanitized metadata.
