# Daily state factors for expert selection

The `head_pool_routing` task evaluates date-level state formulas against the future difference between two fixed experts. Each trading session contributes one observation. Use a local adapter to construct the feature panel, paired outcomes and availability timestamps.

`coalpha.routing` supplies the formula contract, sandbox checks, a maturity-aware forward target and a one-variable threshold. A missing cohort stays unavailable. An observed no-trade outcome can have a zero return when the adapter verifies that disposition. The threshold falls back to expert A when support or expected improvement is insufficient.

The public feature contracts cover paired opening and post-entry spreads, and deviations from an earlier training reference. Formula generation and evaluation use separate windows. A formula that passes static checks is still a research candidate. Actual portfolio performance depends on the external execution adapter and must be reported separately.

Run the task contract tests with `PYTHONPATH=src python -m pytest -q tests/test_routing.py`.
