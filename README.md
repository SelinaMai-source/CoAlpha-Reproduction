# CogAlpha reproduction

[![Engineering tests](https://github.com/SelinaMai-source/CoAlpha-Reproduction/actions/workflows/engineering.yml/badge.svg?branch=main)](https://github.com/SelinaMai-source/CoAlpha-Reproduction/actions/workflows/engineering.yml)
[ACL 2026 paper](https://aclanthology.org/2026.acl-long.538/) · [Upstream prompts](https://github.com/OpenFinMind/CogAlpha_Prompt/tree/69387e2e227b031d7a76c1f7533a1c874efa96f1) · [中文指南](README.zh-CN.md) · [Author review](docs/AUTHOR_REVIEW.md)

An independent implementation of CogAlpha, a framework that uses language models to propose financial factors as code. This repository traces a proposal from its prompt and data boundary through review, evolutionary selection, rolling prediction and a Qlib portfolio.

**Reproduction status** · The engineering pipeline is testable offline. A bounded DeepSeek search produced one reviewed initial parent and zero final factors. Its standalone out-of-period result was negative. **Full paper metrics remain unreplicated.** See [measured results and blockers](results/diagnostics/README.md) and the [69-row experiment registry](docs/reproduction_matrix.csv).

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

## Follow a factor through the implementation

~~~mermaid
flowchart LR
    A[Historical OHLCV] --> B[Task and prompt]
    B --> C[Candidate code]
    C --> D[Code and economic reviews]
    D -->|Flag| E[Bounded repair]
    E --> D
    D -->|Pass| F[Sandbox and time checks]
    F --> G[Development fitness]
    G --> H[Qualified parents]
    H -->|Feedback and evolution| C
    G --> I[Frozen elites]
    I --> J[Rolling prediction]
    J --> K[Qlib portfolio]
~~~

| Paper section | Implementation | What to inspect |
|---|---|---|
| §3.1–3.2 | [Prompts](src/coalpha/prompts.py) · [Contracts](src/coalpha/contracts.py) | Seven levels, 21 roles, five rewrite styles, field availability |
| §3.3 | [Message validation](src/coalpha/exchange.py) · [Sandbox](src/coalpha/factor.py) | Exact bindings, repairs, future perturbation, sparse histories |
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
python -m coalpha verify-archive --archive ../archive-factor-v3
python -m coalpha replay-reviewed --archive ../archive-factor-v3 --run-id parent-study --model Ridge
python -m coalpha replay-reviewed --archive ../archive-factor-v3 --run-id parent-study --model LightGBM
python scripts/trace_parent.py ../archive-factor-v3 .local/fixed-direction.json
~~~

The original model configuration requires a locally served gpt-oss-120b and matched data. The alternative DeepSeek profile is a separate method experiment. Read the [execution guide](README.zh-CN.md) before starting a live search. A default full search schedules 48,384 terminal child slots before reviews, repairs and intermediate generations. The live validation command has a separate 20-attempt ceiling.

## Artifacts and review

[Archive 01](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/因子_v1) · [Archive 02](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/因子_v2) · [Archive 03](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/因子_v3) · [Archive policy and pinned readers](docs/BRANCHES.md)

Main contains the framework, tests and evidence. Archive branches preserve search outputs, including failures, with their original qualification status. Credentials, provider files and raw requests stay local. For a discrepancy, use the [review checklist](docs/AUTHOR_REVIEW.md) and include only sanitized metadata.
