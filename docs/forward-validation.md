# Forward validation and Google Sheets

The daily workflow captures same-day predictions before the market opens.
Predictions and later outcomes are stored separately in
`data/forward_predictions.jsonl` and `data/forward_outcomes.jsonl`.
Repeated runs keep the first prediction for each market, date and symbol.
Reports captured after the regular open are skipped. Holidays and unavailable
prices remain ungraded.

## Google Sheets

1. Enable the Google Sheets API in a Google Cloud project and create a service
   account with a JSON key.
2. Create a spreadsheet and share it with the service account email as Editor.
3. In the repository's GitHub Actions secrets, add
   `GOOGLE_SHEETS_SPREADSHEET_ID` (the ID from the spreadsheet URL) and
   `GOOGLE_SHEETS_SERVICE_ACCOUNT_JSON` (the complete service account JSON).
4. Run the Daily Stock Dashboard workflow. It creates or updates
   `StockAnalysis_Predictions`, `StockAnalysis_Outcomes` and
   `StockAnalysis_Summary` in that spreadsheet.

The workflow skips syncing when either secret is missing. Keep the JSON key
private and out of the repository. Sync publishes the ledger columns listed in
`sync_google_sheets.py` to the configured spreadsheet. The local ledger remains
the source of truth. Existing cells in those dedicated tabs are updated.

For a local sync, install `requirements-sheets.txt`, set the same two
environment variables and run `python sync_google_sheets.py`.

## Validation

```powershell
python forward_validate.py capture india
python forward_validate.py capture us
python forward_validate.py grade
python walk_forward_validate.py
python -m unittest discover -s tests -v
```

Forward trading returns use regular-session open to close, with fixed estimated
round-trip costs of 0.20% for India and 0.05% for the US. These are assumptions.
Actual fills and slippage can differ. The benchmark uses the same session.
Forecast MAE compares the existing close-to-close forecast target with
close-to-close returns. It is separate from the trading-return metric.

The historical walk-forward command evaluates a category/sentiment mean model
against a historical mean baseline in monthly expanding windows. It excludes
articles published after the session open and saves results under
`reports/walk_forward`. It is exploratory. Historical publication timestamps
do not establish when the feed was actually observed, and this model does not
replay the full live scoring pipeline. The last month is flagged for holdout
review. Once inspected or used for tuning, it is no longer an untouched test.

Forward results are the stronger evidence for the live pipeline. Track them
over time before drawing conclusions about predictive accuracy.

## Scheduled capture and model comparisons

The Forward Prediction Validation workflow runs India at 08:00 IST and the US
at 08:30 EDT / 07:30 EST on weekdays. GitHub may delay scheduled runs. It grades
completed sessions at 22:45 UTC. You can also run the workflow manually with
India, US or grade selected. Capture after the regular open is rejected.

Scoring uses the committed top-100 watchlists and live data. Missing prices,
news or scores are recorded as excluded and do not count toward performance.
Check the workflow logs if a market has no valid captures. Refresh the
watchlists through the daily dashboard workflow when needed.

The comparison uses the current score as champion and ranks the same eligible
universe by five-day momentum, news sentiment and deterministic random order
as baselines. Each selects the top 10. A session is included only when all
eligible candidates have outcomes. Results appear in
`docs/forward_comparison.json` and the `StockAnalysis_Comparisons` Sheets tab
when sync is configured. The paired interval uses a five-session block
bootstrap and is shown after 20 complete sessions. It is exploratory.
No model is automatically promoted. Review results over longer periods and
different market conditions before changing the scoring policy.

## Daily price report

The capture step writes `data/forward_price_report.csv` and, when configured,
publishes `StockAnalysis_PriceReport` in Google Sheets. Before the open it shows
the last available reference close, the model's estimated closing price
(`reference close × (1 + predicted percent / 100)`), rating and score.
The actual close is blank and the status is PENDING.

After the session, grading fills in the observed open, previous close, actual
close, actual close-to-close change and price error. Absolute error is measured
as a percentage of the actual close. EXCLUDED rows failed data-quality checks.
The report retains the original forecast for comparison. A reference close can
be stale if the data provider has not updated.

## Previous session reference

The `StockAnalysis_PreviousSession` tab and `data/previous_session_report.csv`
show the latest completed captured session for each market. They include the
original rating, score, headline, forecast, observed close and price error.
Weekends and holidays use the most recent captured session. Missing outcomes
remain pending. The tab includes all valid ratings for reference.

## News evidence and LLM rules

New captures retain the original RSS links, headlines, publication times,
sentiment diagnostics and scoring flags. Find them in
`data/forward_news_links.csv` or the `StockAnalysis_NewsLinks` Sheets tab.
Older predictions cannot recover links that were never saved.

Gemini picks must cite an exact supplied article URL for the same stock.
Unsupported picks are discarded. Context sentiment flags mixed and some
negated headlines for review. The production scoring formula remains unchanged
until the diagnostic has been validated.

The LLM rule refiner requires at least five distinct stock-day occurrences of
the same phrase. Duplicate articles for a stock on the same day count once.
The existing excess-return and directional gates must also pass. Set
`MIN_RULE_SAMPLES` higher to require more evidence. Benchmark data must be
available for a directional rule to pass. Five occurrences alone do not
establish predictive accuracy.
