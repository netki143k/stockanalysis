# US Stocks Analyzer (NYSE / NASDAQ)

Same two-phase news-to-price system adapted for **US equities**:
- Benchmark: **S&P 500 (`^GSPC`)**
- Market hours: **US Eastern Time (`America/New_York`, 09:30–16:00 ET)**
- Categories tuned for US news (`SEC/FTC/DOJ`, `Fed/FOMC/CPI`, `guidance`, `EPS`, `repurchase`)
- Outputs `prev_day_close` and `day0_close` (USD) in `data_us/historical_events.csv`

## Run Locally (Windows PowerShell)

```powershell
cd D:\stockanalysis\stockanalysis
.\.python312\python.exe us_phase1_learn_rules.py --universe us_watchlist_sample.csv --days 365 --sleep 0.2 --min-samples 3
.\.python312\python.exe us_phase2_premarket_score.py --watchlist us_watchlist_sample.csv --rules data_us/learned_rules.json --hours 72 --sleep 0.2
```

## Automated Daily WhatsApp Report
Add `CALLMEBOT_PHONE` and `CALLMEBOT_APIKEY` in GitHub → **Settings → Secrets and variables → Actions** and push `.github/workflows/us_premarket_whatsapp.yml` to `main`. It runs automatically **Monday–Friday at 13:45 UTC** (08:45 EST / 19:15 IST).
