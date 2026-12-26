# Architecture

The India and US command-line scripts remain the entry points. Their defaults,
market time zones, news queries, lexicons, benchmarks and output column names
remain market-specific.

## Shared components

| Component | Responsibility |
| --- | --- |
| `stock_core.stock_analysis` | Analyze one stock using supplied articles, prices, rules and regime. |
| `stock_core.rating` | Apply the common rating thresholds and filters. |
| `stock_core.market_metrics` | Calculate price indicators. |
| `stock_core.market_data` | Fetch price snapshots and market regimes from Yahoo Finance. |
| `stock_core.rule_learning` | Calculate historical price effects and aggregate rule statistics. |

## Design decisions

`NewsPolicy` supplies market-specific headline classification and sentiment
functions to the shared analysis. This uses the Strategy pattern and keeps the
analysis independent of either market's news rules. The CLI scripts act as
composition roots, wiring their existing functions to the policy.

Shared calculations have one implementation. Market adapters retain their
existing public function names where applicable, so existing imports and CLI
calls continue to work. Yahoo Finance access remains in the price adapter.

## Verification

Run `python -m unittest discover -s tests -v` from the repository root.
Tests use local inputs and mocked benchmark data. Live provider availability
and GitHub Actions execution require separate verification.
