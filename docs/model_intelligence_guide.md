# Model Intelligence

The fifth dashboard tab summarizes forward captures for India and the US.
The same diagnostics are exported to dedicated Google Sheets tabs when sync is configured.
Displayed timestamps use IST. Market session dates retain their exchange-local meaning.

## What is measured

- Weekly accuracy includes graded signals, net returns, benchmark excess and mean absolute forecast error.
- Confidence is the observed frequency of positive net returns in a score band, using only grades
  available before capture. At least 20 signals across 5 sessions are required. Brier scores evaluate
  the probabilities saved at capture.
- Gemini comparison uses bullish, source-grounded pre-open picks and equally many top-score
  rules picks from a completely graded captured universe. Late or incomplete sessions are excluded.
- Regime results use the regime saved at capture. Older records without a regime appear as unknown.
- Drift alerts compare the last 5 graded sessions with the preceding 20. An alert appears when
  the pooled win rate falls by at least 10 percentage points. This is a monitoring threshold.
- Rule tracking includes proposed-rule review and forward outcomes for matched rules.
  New LLM phrases need at least 5 distinct stock-days in both chronological training and holdout
  periods, and must pass the existing directional and excess-return gates in both.
  Legacy phrase rules without holdout evidence are not used for scoring.
- News age is measured at capture. Missing publication times and news older than 24 hours are flagged.
  Capture failures and skipped windows are recorded separately.
- Price charts compare saved predicted and observed closes for symbols with multiple graded sessions.

## Automation

The Forward Prediction Validation workflow captures and grades on its existing schedule.
When `GEMINI_API_KEY` is configured, it also requests a pre-open Gemini selection for the active
market. This adds up to two Gemini requests per weekday, plus model discovery and retries.
Google Sheets requires the existing spreadsheet ID and service-account secrets.
An empty report means sufficient forward observations have not been collected yet.

Run locally with `python tabbed_dashboard_builder.py` to rebuild the dashboard and diagnostics.
Run `python -m unittest discover -s tests` for the automated tests.
These diagnostics do not establish future profitability.
