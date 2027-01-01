"""
US Phase 2: Daily Pre-Market Analysis & Scoring (NYSE / NASDAQ — Top 100 + Risk Controls)
----------------------------------------------------------------------------------------
Features:
  - Batch yfinance download for 100+ stocks (EMA20, EMA50, RSI14, ATR14, Vol Ratio)
  - Market Regime Gate (^GSPC vs 20-DMA + ^VIX) -> adjusts BUY/STRONG BUY thresholds
  - Concurrent Google News RSS with retry-with-backoff
  - Listicle/noise headline filter + Hard Negative Veto (fraud/probe/penalty/miss)
  - ATR(14)-based Stop-Loss (1.5x ATR) & Target (3.0x ATR, 1:2 R:R)
  - Data-quality flag (No recent news / Price unavailable)
  - Exports data_us/premarket_report_YYYY-MM-DD.csv and data_us/market_regime.json
"""

from __future__ import annotations

from stock_core.display_time import format_ist

import argparse
import concurrent.futures
import datetime as dt
import json
import re
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf

from stock_core.market_data import batch_price_snapshots, get_market_regime as _get_market_regime
from stock_core.market_metrics import compute_atr, compute_rsi
from stock_core.rating import assign_rating
from stock_core.rss import feed_stats, read_feed
from stock_core.stock_analysis import NewsPolicy, analyze_stock
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from us_phase1_learn_rules import (
    ET,
    classify_category,
    normalize_headline,
    score_sentiment,
    sentiment_bucket,
)

NOISE_PATTERNS = [
    r"\bstocks? to buy\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bwhich is the better buy\b",
    r"\bmagnificent seven\b",
    r"\btop \d+ stocks?\b",
    r"\b\d+ stocks? to\b",
]
REAL_CATALYSTS = {
    "Earnings", "Order Win / Capex", "Dividend / Buyback",
    "M&A / Partnership", "Analyst Rating", "Macro / Fed / Policy",
}
HARD_VETO_KEYWORDS = ["fraud", "scam", "sec probe", "doj probe", "subpoena", "bankruptcy", "insolvency", "default", "trading halt"]


def is_noise_headline(title: str) -> bool:
    low = title.lower()
    return any(re.search(p, low) for p in NOISE_PATTERNS)


def has_hard_veto(title: str) -> bool:
    low = title.lower()
    return any(kw in low for kw in HARD_VETO_KEYWORDS)


def fetch_overnight_news(company_name: str, symbol: str, hours_back: int = 24, max_items: int = 12, retries: int = 2) -> List[Dict]:
    cutoff = dt.datetime.now(ET) - dt.timedelta(hours=hours_back)
    query = f'("{company_name}" OR {symbol}) stock when:2d'
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

    for attempt in range(retries + 1):
        try:
            feed = read_feed(url)
            items = []
            for entry in feed.entries[:max_items]:
                published = None
                if getattr(entry, "published_parsed", None):
                    published = dt.datetime(*entry.published_parsed[:6], tzinfo=dt.timezone.utc).astimezone(ET)
                if published and published < cutoff:
                    continue
                items.append({
                    "title": entry.get("title", "").strip(),
                    "link": entry.get("link", ""),
                    "published_et": published,
                })
            return items
        except Exception:
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
    return []






def get_market_regime(index_sym: str = "^GSPC", vix_sym: str = "^VIX") -> Dict:
    return _get_market_regime(index_sym, vix_sym)






def main() -> None:
    parser = argparse.ArgumentParser(description="US Phase 2: Pre-market scoring for US watchlist stocks")
    parser.add_argument("--watchlist", default="us_watchlist_sample.csv")
    parser.add_argument("--rules", default="data_us/learned_rules.json")
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--news-limit", type=int, default=12, help="Maximum RSS articles per stock")
    parser.add_argument("--out-dir", default="data_us")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rules_path = Path(args.rules)
    if not rules_path.exists():
        raise FileNotFoundError(f"US rulebook not found at {rules_path}. Run us_phase1_learn_rules.py first.")
    rulebook = json.loads(rules_path.read_text(encoding="utf-8"))
    rule_lookup: Dict[Tuple[str, str], Dict] = {
        (r["category"], r["sentiment_bucket"]): r for r in rulebook.get("rules", [])
        if "category" in r and "sentiment_bucket" in r
    }

    regime = get_market_regime("^GSPC", "^VIX")
    (out_dir / "market_regime.json").write_text(json.dumps(regime, indent=2), encoding="utf-8")

    watchlist = pd.read_csv(args.watchlist)
    symbols = [str(s).strip() for s in watchlist["symbol"].tolist()]
    print(f"Running US Pre-Market Analysis ({format_ist()})")
    print(f"Regime: {regime['status']} | VIX: {regime['vix']} | Watchlist: {len(watchlist)} | Workers: {args.workers}")

    snaps = batch_price_snapshots(symbols)
    analyzer = SentimentIntensityAnalyzer()

    def _fetch(row_dict: Dict) -> Tuple[Dict, List[Dict]]:
        arts = fetch_overnight_news(str(row_dict["company_name"]), str(row_dict["symbol"]).strip(),
                                    hours_back=args.hours, max_items=max(1, args.news_limit))
        if args.sleep > 0:
            time.sleep(args.sleep)
        return row_dict, arts

    rows_list = watchlist.to_dict(orient="records")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        fetched = list(pool.map(_fetch, rows_list))
    print(f"News feed requests: {feed_stats()}")

    results = []
    policy = NewsPolicy(
        normalize_headline, has_hard_veto, is_noise_headline, classify_category,
        score_sentiment, sentiment_bucket, frozenset(REAL_CATALYSTS),
    )
    for row, articles in fetched:
        results.append(analyze_stock(
            row, articles, snaps, rule_lookup, regime, analyzer, policy, "last_close_usd",
            rulebook.get("rules", []),
        ))

    out_df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
    today_tag = dt.datetime.now(ET).date().isoformat()
    report_path = out_dir / f"premarket_report_{today_tag}.csv"
    out_df.to_csv(report_path, index=False)

    print("\n=== TOP 10 US PRE-MARKET PICKS ===")
    cols = ["symbol", "rating", "score", "last_close_usd", "stop_loss", "target_price", "rsi14", "trend_status"]
    print(out_df.head(10)[cols].to_string(index=False))
    print(f"\nFull US report ({len(out_df)} stocks) saved -> {report_path}")


if __name__ == "__main__":
    main()
