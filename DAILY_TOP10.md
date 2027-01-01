# Daily India and US Top 10

The **Daily Full-Universe Top 10** GitHub Action scans the symbols in
`data/nse_universe_1000plus.csv` and `data_us/us_universe_1000plus.csv`.
It searches Google News RSS for each company, scores recent headlines using
the existing Phase 2 rules and price snapshots, and ranks stocks separately
for each market. Qualified BUYs appear first. If fewer than ten qualify,
remaining places can be filled with clearly labeled HOLD or research
watchlist entries with recent linked news and a valid price. A missing
historical forecast is shown as unavailable.

## Schedule and outputs

- India starts at 08:00 IST daily.
- US starts at 18:00 IST daily, which is 08:30 Eastern daylight time or
  07:30 Eastern standard time.
- GitHub may start scheduled runs late. A full scan can take substantial time
  and may finish after the market opens.
- The dashboard has a **Daily Top 10** tab. Google Sheets receives
  `StockAnalysis_DailyTop10India`, `StockAnalysis_DailyTop10US` and
  `StockAnalysis_DailyTop10History`.
- Each pick includes a source link, score, reference price and, when
  available, an estimated percentage move and price. The Action also uploads the full
  scoring CSV, including collected news evidence, as a seven-day artifact.
- Dated Top 10 snapshots are retained in `data/daily_top10_*.json`.

## Run manually

Open **GitHub → Actions → Daily Full-Universe Top 10 → Run workflow**.
Choose India, US or both. Google Sheets sync uses the existing
`GOOGLE_SHEETS_SPREADSHEET_ID` and `GOOGLE_SHEETS_SERVICE_ACCOUNT_JSON`
repository secrets. Share the spreadsheet with the service account as an editor.

## Limits

The scan covers the configured universes, and RSS returns at most 100 search
results per stock. Only news from the preceding 24 hours with a link and
timestamp can qualify. It does not cover every listed stock or every article.
Unavailable prices, negative vetoes and insufficient evidence can leave fewer
than ten picks. Watchlist entries do not train sentiment feedback. If no recent linked news is found, the run fails before
publishing an empty replacement.

The move estimate comes from historical Phase 2 rules, and the estimated price
is the reference price adjusted by that move. These are unverified estimates,
not guarantees. This scan is separate from the strictly timed pre-market
forward-validation ledger. Weekend and holiday scans may use the last
available close. The scan uses rules and headline sentiment, while the
existing LLM News Feed remains a separate feature.

## Daily sentiment feedback

**Daily Sentiment Feedback** runs at 05:15 IST on Tuesday through Saturday,
after the previous US and India sessions. It compares frozen, pre-open Top 10
prices with the same session's close and the benchmark's close-to-close return,
less the configured market cost. Late, weekend and holiday captures do not
qualify. Missing prices remain pending for a later run.

Each stock contributes at most once per category and sentiment per session,
using the scored news attached to that pick. Rules are tracked separately for
India and the US. A pattern needs at least five occurrences across five
sessions. The latest two sessions are held out. The earlier sessions and
holdout must both show at least 0.1 percentage points of average net excess
return in the same direction. Active rules adjust the daily ranking score by
at most three points. A stock's adjustment averages its distinct patterns,
including zero for patterns without an active rule. The underlying Phase 2
forecast and other dashboards' scoring rules remain unchanged.

Google Sheets receives `StockAnalysis_SentimentOutcomes` and
`StockAnalysis_SentimentRules`. The source ledger is
`data/daily_sentiment_outcomes.jsonl` and rules are stored in
`docs/daily_sentiment_rules.json`. The feedback is observational and based
on selected Top 10 stocks, so it cannot establish that a headline caused a
return or measure performance across all stocks.
