# stockanalysis

Two-phase personal stock research tool for Indian **NSE** equities:

1. **Phase 1 (`phase1_learn_rules.py`)** — Scans up to 1,000 NSE companies over 365 days of historical news (Google News RSS in monthly windows) and daily OHLCV prices (`yfinance` + `^NSEI` Nifty 50 benchmark), computes sentiment & abnormal returns, and exports discovered rules to `data/learned_rules.json`.
2. **Phase 2 (`phase2_premarket_score.py`)** — Runs **before market open (09:15 IST)** on your daily 50-stock watchlist, pulls overnight news, matches against `data/learned_rules.json`, and outputs Buy/Hold/Avoid ratings, 0–100 scores, and expected `%` move ranges.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Phase 1 — Discover Rules from 365-Day Data

Test on the 10-stock starter CSV first:

```powershell
python phase1_learn_rules.py --universe watchlist_sample.csv --days 365
```

Then drop in your full 1,000-company NSE CSV (`symbol,company_name,sector`, using `.NS` tickers like `RELIANCE.NS`) and run:

```powershell
python phase1_learn_rules.py --universe nse_top_1000.csv --days 365 --min-samples 10
```

Outputs:
- `data/historical_events.csv` — Every aligned news article with sentiment, category, gap %, 1D/3D returns, and abnormal return vs. Nifty 50.
- `data/learned_rules.json` — Historical rulebook your agent loads every morning.

## Run Phase 2 — Daily Pre-Market Report (50 Stocks)

Run between **08:00–09:10 IST** on trading days:

```powershell
python phase2_premarket_score.py --watchlist watchlist_50.csv --rules data/learned_rules.json --hours 24
```

Output:
- Console ranking + `data/premarket_report_YYYY-MM-DD.csv` with `rating`, `score`, `expected_move_pct`, `upside_p75_pct`, `hist_win_rate_pct`, and `top_headline`.

> Note: This software is for personal research and informational purposes only, not financial advice.
