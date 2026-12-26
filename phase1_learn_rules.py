"""
Phase 1: Rule Discovery (NSE Companies x 365 Days)
--------------------------------------------------
Collects 365 days of news (Google News RSS in monthly windows) and
daily OHLCV prices (yfinance + ^NSEI benchmark) for a list of NSE stocks,
aligns each news item to the nearest IST trading day, scores sentiment,
measures actual stock price reaction (gap-up/down, 1D return, 3D return,
and abnormal return vs Nifty 50), and exports learned rules to JSON.

Usage:
  python phase1_learn_rules.py --universe watchlist_sample.csv --days 365
  python phase1_learn_rules.py --universe nse_top_1000.csv --days 365 --min-samples 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

CATEGORY_PATTERNS: Dict[str, List[str]] = {
    "Earnings": [
        r"\bq[1-4]\b", r"\bquarter(?:ly)?\b", r"\bprofit\b", r"\brevenue\b",
        r"\bearnings\b", r"\bresults?\b", r"\bebitda\b", r"\bnet income\b",
        r"\bpat\b", r"\bbeat[s]?\b", r"\bmiss(?:es|ed)?\b",
    ],
    "Order Win / Capex": [
        r"\border\b", r"\bcontract\b", r"\bbag[s|ged]*\b", r"\bcapex\b",
        r"\bexpansion\b", r"\bnew plant\b", r"\bcommission(?:s|ed)?\b",
        r"\bdeal\b", r"\baward(?:ed|s)?\b",
    ],
    "Dividend / Buyback": [
        r"\bdividend\b", r"\bbuyback\b", r"\bbonus\b", r"\bstock split\b",
        r"\brights issue\b",
    ],
    "M&A / Partnership": [
        r"\bacquir(?:e|es|ed|ition)\b", r"\bmerger\b", r"\bjoint venture\b",
        r"\bjv\b", r"\bstake\b", r"\bpartner(?:ship)?\b", r"\bcollaboration\b",
    ],
    "Analyst Rating": [
        r"\bupgrade[sd]?\b", r"\bdowngrade[sd]?\b", r"\bbuy rating\b",
        r"\bsell rating\b", r"\btarget price\b", r"\boutperform\b",
        r"\bunderperform\b", r"\boverweight\b", r"\bneutral rating\b",
    ],
    "Regulatory / Legal / SEBI": [
        r"\bsebi\b", r"\bpenalty\b", r"\bfine[sd]?\b", r"\bfraud\b",
        r"\blawsuit\b", r"\binvestigation\b", r"\bnotice\b", r"\braid\b",
        r"\bcompliance\b", r"\bcourt\b", r"\bban(?:ned)?\b",
    ],
    "Management Change": [
        r"\bceo\b", r"\bcfo\b", r"\bmd\b", r"\bresign(?:s|ed|ation)?\b",
        r"\bappoint(?:s|ed|ment)?\b", r"\bpromoter\b", r"\bdirector\b",
    ],
    "Macro / RBI / Policy": [
        r"\brbi\b", r"\brepo rate\b", r"\binflation\b", r"\btariff\b",
        r"\bbudget\b", r"\bpolicy\b", r"\bgovernment\b", r"\bexport duty\b",
    ],
}

FINANCE_LEXICON_BOOSTS = {
    "surge": 0.35, "soar": 0.4, "jump": 0.25, "rally": 0.3, "beat": 0.35,
    "record profit": 0.5, "order win": 0.4, "upgrade": 0.4, "buyback": 0.3,
    "dividend": 0.25, "strong growth": 0.4, "outperform": 0.35,
    "plunge": -0.45, "crash": -0.5, "slump": -0.35, "fall": -0.2,
    "penalty": -0.4, "fraud": -0.65, "probe": -0.4, "downgrade": -0.4,
    "miss": -0.35, "loss widens": -0.5, "resigns": -0.25, "pledge": -0.2,
}


def classify_category(text: str) -> str:
    lower = text.lower()
    for category, patterns in CATEGORY_PATTERNS.items():
        if any(re.search(pat, lower) for pat in patterns):
            return category
    return "General"


def score_sentiment(analyzer: SentimentIntensityAnalyzer, text: str) -> float:
    base = analyzer.polarity_scores(text)["compound"]
    lower = text.lower()
    boost = 0.0
    for phrase, delta in FINANCE_LEXICON_BOOSTS.items():
        if phrase in lower:
            boost += delta
    return float(max(-1.0, min(1.0, base + boost * 0.5)))


def sentiment_bucket(score: float) -> str:
    if score >= 0.50:
        return "Strong Positive"
    if score >= 0.15:
        return "Mild Positive"
    if score > -0.15:
        return "Neutral"
    if score > -0.50:
        return "Mild Negative"
    return "Strong Negative"


def normalize_headline(title: str) -> str:
    title = re.sub(r"\s+-\s+[^-]+$", "", title).strip().lower()
    return re.sub(r"[^a-z0-9\s]", "", title)


def build_monthly_windows(days: int) -> List[Tuple[dt.date, dt.date]]:
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    windows: List[Tuple[dt.date, dt.date]] = []
    cur = start
    while cur < end:
        nxt = min(end, cur + dt.timedelta(days=30))
        windows.append((cur, nxt))
        cur = nxt
    return windows


def fetch_google_news_rss(
    company_name: str,
    after_date: dt.date,
    before_date: dt.date,
    max_items: int = 25,
) -> List[Dict]:
    query = f'"{company_name}" stock OR share OR NSE after:{after_date.isoformat()} before:{before_date.isoformat()}'
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(url)
    items = []
    for entry in feed.entries[:max_items]:
        published = None
        if getattr(entry, "published_parsed", None):
            published = dt.datetime(*entry.published_parsed[:6], tzinfo=dt.timezone.utc).astimezone(IST)
        items.append({
            "title": entry.get("title", "").strip(),
            "link": entry.get("link", ""),
            "published_ist": published,
        })
    return items


def align_to_trading_day(
    published_ist: dt.datetime,
    trading_dates: List[dt.date],
) -> Optional[int]:
    if not trading_dates:
        return None
    pub_date = published_ist.date()
    after_close = (published_ist.hour > 15) or (published_ist.hour == 15 and published_ist.minute >= 30)
    for idx, td in enumerate(trading_dates):
        if (td > pub_date) or (not after_close and td == pub_date):
            return idx
    return None


def compute_price_effects(
    stock_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    day0_idx: int,
    trading_dates: List[dt.date],
) -> Optional[Dict[str, float]]:
    if day0_idx <= 0 or day0_idx >= len(trading_dates):
        return None
    d_prev = trading_dates[day0_idx - 1]
    d0 = trading_dates[day0_idx]
    if d_prev not in stock_df.index or d0 not in stock_df.index:
        return None

    prev_close = float(stock_df.loc[d_prev, "Close"])
    open0 = float(stock_df.loc[d0, "Open"])
    close0 = float(stock_df.loc[d0, "Close"])
    if prev_close <= 0:
        return None

    gap_pct = (open0 - prev_close) / prev_close * 100.0
    ret_1d = (close0 - prev_close) / prev_close * 100.0

    bench_1d = 0.0
    if d_prev in bench_df.index and d0 in bench_df.index:
        b_prev = float(bench_df.loc[d_prev, "Close"])
        b_cur = float(bench_df.loc[d0, "Close"])
        if b_prev > 0:
            bench_1d = (b_cur - b_prev) / b_prev * 100.0

    abn_1d = ret_1d - bench_1d

    ret_3d = np.nan
    abn_3d = np.nan
    if day0_idx + 2 < len(trading_dates):
        d3 = trading_dates[day0_idx + 2]
        if d3 in stock_df.index:
            close3 = float(stock_df.loc[d3, "Close"])
            ret_3d = (close3 - prev_close) / prev_close * 100.0
            if d_prev in bench_df.index and d3 in bench_df.index:
                b_prev = float(bench_df.loc[d_prev, "Close"])
                b3 = float(bench_df.loc[d3, "Close"])
                if b_prev > 0:
                    abn_3d = ret_3d - ((b3 - b_prev) / b_prev * 100.0)

    return {
        "prev_day_close": round(prev_close, 2),
        "day0_close": round(close0, 2),
        "gap_pct": round(gap_pct, 3),
        "ret_1d_pct": round(ret_1d, 3),
        "abn_1d_pct": round(abn_1d, 3),
        "ret_3d_pct": round(float(ret_3d), 3) if not np.isnan(ret_3d) else None,
        "abn_3d_pct": round(float(abn_3d), 3) if not np.isnan(abn_3d) else None,
    }


def download_prices(symbols: List[str], days: int) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    start = (dt.date.today() - dt.timedelta(days=days + 15)).isoformat()
    end = (dt.date.today() + dt.timedelta(days=1)).isoformat()

    bench_raw = yf.download("^NSEI", start=start, end=end, auto_adjust=True, progress=False)
    bench_raw.index = pd.to_datetime(bench_raw.index).date
    if isinstance(bench_raw.columns, pd.MultiIndex):
        bench_raw.columns = bench_raw.columns.get_level_values(0)

    stock_map: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = yf.download(sym, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            continue
        df.index = pd.to_datetime(df.index).date
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        stock_map[sym] = df
    return stock_map, bench_raw


def derive_rules(events_df: pd.DataFrame, min_samples: int = 5) -> Dict:
    rules = []
    grouped = events_df.groupby(["category", "sentiment_bucket"])
    for (cat, bucket), grp in grouped:
        n = len(grp)
        if n < min_samples:
            continue
        avg_gap = float(grp["gap_pct"].mean())
        avg_1d = float(grp["ret_1d_pct"].mean())
        med_1d = float(grp["ret_1d_pct"].median())
        p75_1d = float(grp["ret_1d_pct"].quantile(0.75))
        avg_abn_1d = float(grp["abn_1d_pct"].mean())
        win_rate_pos = float((grp["ret_1d_pct"] > 0).mean() * 100.0)
        win_rate_neg = float((grp["ret_1d_pct"] < 0).mean() * 100.0)

        if bucket in ("Strong Positive", "Mild Positive"):
            direction = "BULLISH" if avg_1d > 0.25 else "NEUTRAL"
            win_rate = win_rate_pos
        elif bucket in ("Strong Negative", "Mild Negative"):
            direction = "BEARISH" if avg_1d < -0.25 else "NEUTRAL"
            win_rate = win_rate_neg
        else:
            direction = "NEUTRAL"
            win_rate = max(win_rate_pos, win_rate_neg)

        rules.append({
            "category": cat,
            "sentiment_bucket": bucket,
            "direction": direction,
            "samples": int(n),
            "avg_gap_pct": round(avg_gap, 2),
            "avg_1d_pct": round(avg_1d, 2),
            "median_1d_pct": round(med_1d, 2),
            "p75_1d_pct": round(p75_1d, 2),
            "avg_abn_1d_pct": round(avg_abn_1d, 2),
            "win_rate_pct": round(win_rate, 1),
        })

    rules.sort(key=lambda r: (r["direction"] == "BULLISH", r["avg_1d_pct"]), reverse=True)
    return {
        "generated_at": dt.datetime.now(IST).isoformat(),
        "total_events": int(len(events_df)),
        "total_companies": int(events_df["symbol"].nunique()) if not events_df.empty else 0,
        "rules": rules,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Learn NSE stock news rules from 365-day history")
    parser.add_argument("--universe", default="watchlist_sample.csv", help="CSV with columns: symbol,company_name,sector")
    parser.add_argument("--days", type=int, default=365, help="Lookback window in days")
    parser.add_argument("--sleep", type=float, default=0.5, help="Pause between RSS requests (seconds)")
    parser.add_argument("--min-samples", type=int, default=5, help="Minimum events required to keep a rule")
    parser.add_argument("--out-dir", default="data", help="Output folder")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    universe = pd.read_csv(args.universe)
    symbols = universe["symbol"].astype(str).tolist()
    print(f"Downloading {args.days}d prices for {len(symbols)} symbols + ^NSEI...")
    stock_map, bench_df = download_prices(symbols, args.days)

    analyzer = SentimentIntensityAnalyzer()
    windows = build_monthly_windows(args.days)
    all_rows: List[Dict] = []
    seen_headlines = set()

    for _, row in universe.iterrows():
        sym = str(row["symbol"])
        name = str(row["company_name"])
        sector = str(row.get("sector", "Unknown"))
        if sym not in stock_map:
            print(f"  [skip] No price data for {sym}")
            continue
        stock_df = stock_map[sym]
        trading_dates = sorted(stock_df.index)
        count_sym = 0

        for w_start, w_end in windows:
            articles = fetch_google_news_rss(name, w_start, w_end)
            for art in articles:
                pub = art["published_ist"]
                title = art["title"]
                if not pub or not title:
                    continue
                norm = normalize_headline(title)
                dedup_key = (sym, pub.date().isoformat(), norm[:60])
                if dedup_key in seen_headlines:
                    continue
                seen_headlines.add(dedup_key)

                day0_idx = align_to_trading_day(pub, trading_dates)
                if day0_idx is None:
                    continue
                effects = compute_price_effects(stock_df, bench_df, day0_idx, trading_dates)
                if not effects:
                    continue

                cat = classify_category(title)
                sent = score_sentiment(analyzer, title)
                bucket = sentiment_bucket(sent)
                all_rows.append({
                    "symbol": sym,
                    "company_name": name,
                    "sector": sector,
                    "published_ist": pub.isoformat(),
                    "day0_date": trading_dates[day0_idx].isoformat(),
                    "category": cat,
                    "sentiment": round(sent, 3),
                    "sentiment_bucket": bucket,
                    "title": title,
                    "link": art["link"],
                    **effects,
                })
                count_sym += 1
            time.sleep(args.sleep)
        print(f"  {sym}: {count_sym} aligned news events")

    events_df = pd.DataFrame(all_rows)
    events_path = out_dir / "historical_events.csv"
    events_df.to_csv(events_path, index=False)
    print(f"Saved {len(events_df)} historical events -> {events_path}")

    if events_df.empty:
        print("No events collected; skipping rule generation.")
        return

    rulebook = derive_rules(events_df, min_samples=args.min_samples)
    rules_path = out_dir / "learned_rules.json"
    rules_path.write_text(json.dumps(rulebook, indent=2), encoding="utf-8")
    print(f"Saved {len(rulebook['rules'])} learned rules -> {rules_path}")


if __name__ == "__main__":
    main()
