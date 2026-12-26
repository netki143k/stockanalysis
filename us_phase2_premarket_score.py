"""
US Phase 2: Daily Pre-Market Analysis & Scoring (NYSE / NASDAQ — supports 100+ stocks)
-------------------------------------------------------------------------------------
Loads learned US rules (data_us/learned_rules.json), downloads price snapshots in one
batch call, fetches overnight news concurrently via Google News RSS, matches each
stock against historical rules, and writes data_us/premarket_report_YYYY-MM-DD.csv.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import feedparser
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from us_phase1_learn_rules import (
    ET,
    classify_category,
    normalize_headline,
    score_sentiment,
    sentiment_bucket,
)


def fetch_overnight_news(company_name: str, symbol: str, hours_back: int = 24, max_items: int = 12) -> List[Dict]:
    cutoff = dt.datetime.now(ET) - dt.timedelta(hours=hours_back)
    query = f'("{company_name}" OR {symbol}) stock when:2d'
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    try:
        feed = feedparser.parse(url)
    except Exception:
        return []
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


def batch_price_snapshots(symbols: List[str]) -> Dict[str, Dict[str, Optional[float]]]:
    snaps: Dict[str, Dict[str, Optional[float]]] = {
        s: {"last_close": None, "vol_ratio": None, "ret_5d_pct": None} for s in symbols
    }
    if not symbols:
        return snaps
    try:
        raw = yf.download(symbols, period="1mo", auto_adjust=True, progress=False, group_by="ticker", threads=True)
    except Exception as exc:
        print(f"Batch price download warning: {exc}")
        return snaps

    single = len(symbols) == 1
    for sym in symbols:
        try:
            df = raw if single else raw[sym]
            if df is None or df.empty:
                continue
            df = df.dropna(subset=["Close"])
            if df.empty:
                continue
            last_close = float(df["Close"].iloc[-1])
            avg_vol = float(df["Volume"].iloc[:-1].tail(20).mean()) if len(df) > 2 else 0.0
            last_vol = float(df["Volume"].iloc[-1])
            vol_ratio = round(last_vol / avg_vol, 2) if avg_vol > 0 else None
            ret_5d = None
            if len(df) >= 6:
                c5 = float(df["Close"].iloc[-6])
                if c5 > 0:
                    ret_5d = round((last_close - c5) / c5 * 100.0, 2)
            snaps[sym] = {"last_close": round(last_close, 2), "vol_ratio": vol_ratio, "ret_5d_pct": ret_5d}
        except Exception:
            continue
    return snaps


def rating_from_score(score: float) -> str:
    if score >= 75:
        return "STRONG BUY"
    if score >= 60:
        return "BUY"
    if score >= 45:
        return "HOLD"
    return "AVOID"


def main() -> None:
    parser = argparse.ArgumentParser(description="US Phase 2: Pre-market scoring for US watchlist stocks")
    parser.add_argument("--watchlist", default="us_watchlist_sample.csv", help="CSV with symbol,company_name,sector")
    parser.add_argument("--rules", default="data_us/learned_rules.json", help="Learned US rulebook from Phase 1")
    parser.add_argument("--hours", type=int, default=24, help="Overnight news lookback window in hours")
    parser.add_argument("--sleep", type=float, default=0.05, help="Pause per worker RSS request")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent RSS fetch workers")
    parser.add_argument("--out-dir", default="data_us", help="Output folder")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rules_path = Path(args.rules)
    if not rules_path.exists():
        raise FileNotFoundError(f"US rulebook not found at {rules_path}. Run us_phase1_learn_rules.py first.")
    rulebook = json.loads(rules_path.read_text(encoding="utf-8"))
    rule_lookup: Dict[Tuple[str, str], Dict] = {
        (r["category"], r["sentiment_bucket"]): r for r in rulebook.get("rules", [])
    }

    watchlist = pd.read_csv(args.watchlist)
    symbols = [str(s).strip() for s in watchlist["symbol"].tolist()]
    print(f"Running US Pre-Market Analysis ({dt.datetime.now(ET).strftime('%Y-%m-%d %H:%M ET')})")
    print(f"Watchlist: {len(watchlist)} stocks | Loaded US rules: {len(rule_lookup)} | Workers: {args.workers}")

    snaps = batch_price_snapshots(symbols)
    analyzer = SentimentIntensityAnalyzer()

    def _fetch(row_dict: Dict) -> Tuple[Dict, List[Dict]]:
        arts = fetch_overnight_news(str(row_dict["company_name"]), str(row_dict["symbol"]).strip(), hours_back=args.hours)
        if args.sleep > 0:
            time.sleep(args.sleep)
        return row_dict, arts

    rows_list = watchlist.to_dict(orient="records")
    fetched: List[Tuple[Dict, List[Dict]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for res in pool.map(_fetch, rows_list):
            fetched.append(res)

    results = []
    for row, articles in fetched:
        sym = str(row["symbol"]).strip()
        name = str(row["company_name"])
        sector = str(row.get("sector", "Unknown"))

        seen = set()
        matched_moves, matched_p75, matched_wins, sentiments = [], [], [], []
        top_headline, top_category, best_abs = "", "None", -1.0

        for art in articles:
            title = art["title"]
            if not title:
                continue
            norm = normalize_headline(title)[:60]
            if norm in seen:
                continue
            seen.add(norm)

            cat = classify_category(title)
            sent = score_sentiment(analyzer, title)
            bucket = sentiment_bucket(sent)
            sentiments.append(sent)

            if abs(sent) > best_abs:
                best_abs, top_headline, top_category = abs(sent), title, cat

            rule = rule_lookup.get((cat, bucket))
            if rule:
                matched_moves.append(rule["avg_1d_pct"])
                matched_p75.append(rule["p75_1d_pct"])
                matched_wins.append(rule["win_rate_pct"])

        snap = snaps.get(sym, {"last_close": None, "vol_ratio": None, "ret_5d_pct": None})
        avg_sent = round(sum(sentiments) / len(sentiments), 3) if sentiments else 0.0
        exp_move = round(sum(matched_moves) / len(matched_moves), 2) if matched_moves else 0.0
        exp_high = round(max(matched_p75), 2) if matched_p75 else 0.0
        win_rate = round(sum(matched_wins) / len(matched_wins), 1) if matched_wins else 50.0

        sent_pts = max(0.0, min(35.0, (avg_sent + 1.0) / 2.0 * 35.0))
        move_pts = max(0.0, min(35.0, (exp_move + 3.0) / 8.0 * 35.0))
        win_pts = max(0.0, min(20.0, win_rate / 100.0 * 20.0))
        vol_pts = 10.0 if (snap["vol_ratio"] and snap["vol_ratio"] >= 1.3) else 5.0
        total_score = round(sent_pts + move_pts + win_pts + vol_pts, 1)

        results.append({
            "symbol": sym,
            "company_name": name,
            "sector": sector,
            "last_close_usd": snap["last_close"],
            "news_count": len(seen),
            "avg_sentiment": avg_sent,
            "matched_rules": len(matched_moves),
            "expected_move_pct": exp_move,
            "upside_p75_pct": exp_high,
            "hist_win_rate_pct": win_rate,
            "score": total_score,
            "rating": rating_from_score(total_score),
            "top_category": top_category,
            "top_headline": top_headline,
        })

    out_df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
    today_tag = dt.datetime.now(ET).date().isoformat()
    report_path = out_dir / f"premarket_report_{today_tag}.csv"
    out_df.to_csv(report_path, index=False)

    print("\n=== TOP 10 US PRE-MARKET PICKS ===")
    cols = ["symbol", "rating", "score", "last_close_usd", "expected_move_pct", "upside_p75_pct", "news_count"]
    print(out_df.head(10)[cols].to_string(index=False))
    print(f"\nFull US report ({len(out_df)} stocks) saved -> {report_path}")


if __name__ == "__main__":
    main()
