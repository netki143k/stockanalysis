"""
Phase 2: Daily Pre-Market Analysis & Scoring (India NSE — Top 100 + Risk Controls)
----------------------------------------------------------------------------------
Features:
  - Batch yfinance download for 100+ stocks (EMA20, EMA50, RSI14, ATR14, Vol Ratio)
  - Market Regime Gate (^NSEI vs 20-DMA + ^INDIAVIX) -> adjusts BUY/STRONG BUY thresholds
  - Concurrent Google News RSS with retry-with-backoff
  - Listicle/noise headline filter + Hard Negative Veto (fraud/probe/penalty/miss)
  - ATR(14)-based Stop-Loss (1.5x ATR) & Target (3.0x ATR, 1:2 R:R)
  - Data-quality flag (No recent news / Price unavailable)
  - Exports data/premarket_report_YYYY-MM-DD.csv and data/market_regime.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import re
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import feedparser
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from phase1_learn_rules import (
    IST,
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
    "M&A / Partnership", "Analyst Rating", "Macro / RBI / Policy",
}
HARD_VETO_KEYWORDS = ["fraud", "scam", "raid", "sebi ban", "trading halt", "bankruptcy", "insolvency", "default", "sec probe"]


def is_noise_headline(title: str) -> bool:
    low = title.lower()
    return any(re.search(p, low) for p in NOISE_PATTERNS)


def has_hard_veto(title: str) -> bool:
    low = title.lower()
    return any(kw in low for kw in HARD_VETO_KEYWORDS)


def fetch_overnight_news(company_name: str, hours_back: int = 24, max_items: int = 12, retries: int = 2) -> List[Dict]:
    cutoff = dt.datetime.now(IST) - dt.timedelta(hours=hours_back)
    query = f'"{company_name}" stock OR share OR NSE when:1d'
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"

    for attempt in range(retries + 1):
        try:
            feed = feedparser.parse(url)
            items = []
            for entry in feed.entries[:max_items]:
                published = None
                if getattr(entry, "published_parsed", None):
                    published = dt.datetime(*entry.published_parsed[:6], tzinfo=dt.timezone.utc).astimezone(IST)
                if published and published < cutoff:
                    continue
                items.append({
                    "title": entry.get("title", "").strip(),
                    "link": entry.get("link", ""),
                    "published_ist": published,
                })
            return items
        except Exception:
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
    return []


def compute_rsi(series: pd.Series, period: int = 14) -> Optional[float]:
    if len(series) < period + 1:
        return None
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 1) if pd.notna(val) else None


def compute_atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    if len(df) < period + 1 or not all(c in df.columns for c in ("High", "Low", "Close")):
        return None
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    val = tr.rolling(period).mean().iloc[-1]
    return round(float(val), 2) if pd.notna(val) else None


def get_market_regime(index_sym: str = "^NSEI", vix_sym: str = "^INDIAVIX") -> Dict:
    regime = {
        "index_symbol": index_sym,
        "vix_symbol": vix_sym,
        "index_close": None,
        "index_dma20": None,
        "vix": None,
        "status": "NEUTRAL",
        "risk_off": False,
        "buy_threshold": 60.0,
        "strong_buy_threshold": 75.0,
        "note": "Normal thresholds (BUY 60+, STRONG BUY 75+).",
    }
    try:
        idx_df = yf.download(index_sym, period="3mo", auto_adjust=True, progress=False)
        if not idx_df.empty:
            if isinstance(idx_df.columns, pd.MultiIndex):
                idx_df.columns = idx_df.columns.get_level_values(0)
            close = idx_df["Close"].dropna()
            if len(close) >= 20:
                last_c = float(close.iloc[-1])
                dma20 = float(close.tail(20).mean())
                regime["index_close"] = round(last_c, 2)
                regime["index_dma20"] = round(dma20, 2)
                above = last_c >= dma20
                regime["status"] = "RISK-ON" if above else "RISK-OFF"
                regime["risk_off"] = not above
    except Exception:
        pass

    try:
        vix_df = yf.download(vix_sym, period="1mo", auto_adjust=True, progress=False)
        if not vix_df.empty:
            if isinstance(vix_df.columns, pd.MultiIndex):
                vix_df.columns = vix_df.columns.get_level_values(0)
            v = float(vix_df["Close"].dropna().iloc[-1])
            regime["vix"] = round(v, 2)
            if v >= 22.0:
                regime["status"] = "RISK-OFF"
                regime["risk_off"] = True
    except Exception:
        pass

    if regime["risk_off"]:
        regime["buy_threshold"] = 68.0
        regime["strong_buy_threshold"] = 82.0
        regime["note"] = "Defensive regime: raised thresholds (BUY 68+, STRONG BUY 82+)."
    return regime


def batch_price_snapshots(symbols: List[str]) -> Dict[str, Dict[str, Optional[float]]]:
    empty = {
        "last_close": None, "vol_ratio": None, "ret_5d_pct": None,
        "ema20": None, "dma50": None, "rsi14": None, "atr14": None,
        "trend_ok": None,
    }
    snaps: Dict[str, Dict[str, Optional[float]]] = {s: dict(empty) for s in symbols}
    if not symbols:
        return snaps
    try:
        raw = yf.download(symbols, period="4mo", auto_adjust=True, progress=False, group_by="ticker", threads=True)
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
            close = df["Close"]
            last_close = float(close.iloc[-1])
            avg_vol = float(df["Volume"].iloc[:-1].tail(20).mean()) if len(df) > 2 else 0.0
            last_vol = float(df["Volume"].iloc[-1])
            vol_ratio = round(last_vol / avg_vol, 2) if avg_vol > 0 else None
            ret_5d = round((last_close - float(close.iloc[-6])) / float(close.iloc[-6]) * 100.0, 2) if len(close) >= 6 else None
            ema20 = round(float(close.ewm(span=20, adjust=False).mean().iloc[-1]), 2) if len(close) >= 20 else None
            dma50 = round(float(close.tail(50).mean()), 2) if len(close) >= 50 else None
            rsi14 = compute_rsi(close, 14)
            atr14 = compute_atr(df, 14)
            trend_ok = bool(last_close >= dma50) if dma50 is not None else None
            snaps[sym] = {
                "last_close": round(last_close, 2),
                "vol_ratio": vol_ratio,
                "ret_5d_pct": ret_5d,
                "ema20": ema20,
                "dma50": dma50,
                "rsi14": rsi14,
                "atr14": atr14,
                "trend_ok": trend_ok,
            }
        except Exception:
            continue
    return snaps


def build_rule_lookup(rulebook: Dict) -> Dict[Tuple[str, str], Dict]:
    return {(r["category"], r["sentiment_bucket"]): r for r in rulebook.get("rules", [])}


def assign_rating(
    score: float,
    buy_thr: float,
    sb_thr: float,
    vetoed: bool,
    trend_ok: Optional[bool],
    rsi14: Optional[float],
    has_real_catalyst: bool,
) -> Tuple[str, str]:
    if vetoed:
        return "AVOID", "Veto: regulatory/negative risk"
    if score >= sb_thr:
        if trend_ok is False:
            return "HOLD", "Capped: below 50-DMA"
        if rsi14 is not None and rsi14 > 75:
            return "BUY", "Capped: RSI overbought"
        if not has_real_catalyst:
            return "BUY", "Capped: no major catalyst"
        return "STRONG BUY", "All filters passed"
    if score >= buy_thr:
        if trend_ok is False:
            return "HOLD", "Capped: below 50-DMA"
        return "BUY", "Uptrend confirmed"
    if score >= 45.0:
        return "HOLD", ""
    return "AVOID", ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Pre-market scoring for NSE watchlist stocks")
    parser.add_argument("--watchlist", default="watchlist_sample.csv")
    parser.add_argument("--rules", default="data/learned_rules.json")
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rules_path = Path(args.rules)
    if not rules_path.exists():
        raise FileNotFoundError(f"Rulebook not found at {rules_path}. Run phase1_learn_rules.py first.")
    rulebook = json.loads(rules_path.read_text(encoding="utf-8"))
    rule_lookup = build_rule_lookup(rulebook)

    regime = get_market_regime("^NSEI", "^INDIAVIX")
    (out_dir / "market_regime.json").write_text(json.dumps(regime, indent=2), encoding="utf-8")

    watchlist = pd.read_csv(args.watchlist)
    symbols = [str(s).strip() for s in watchlist["symbol"].tolist()]
    print(f"Running NSE Pre-Market Analysis ({dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M IST')})")
    print(f"Regime: {regime['status']} | VIX: {regime['vix']} | Watchlist: {len(watchlist)} | Workers: {args.workers}")

    snaps = batch_price_snapshots(symbols)
    analyzer = SentimentIntensityAnalyzer()

    def _fetch(row_dict: Dict) -> Tuple[Dict, List[Dict]]:
        arts = fetch_overnight_news(str(row_dict["company_name"]), hours_back=args.hours)
        if args.sleep > 0:
            time.sleep(args.sleep)
        return row_dict, arts

    rows_list = watchlist.to_dict(orient="records")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        fetched = list(pool.map(_fetch, rows_list))

    results = []
    for row, articles in fetched:
        sym = str(row["symbol"]).strip()
        name = str(row["company_name"])
        sector = str(row.get("sector", "Unknown"))

        seen = set()
        matched_moves, matched_p75, matched_wins, sentiments = [], [], [], []
        top_headline, top_category, best_abs = "", "None", -1.0
        vetoed = False
        has_real_catalyst = False
        noise_skipped = 0

        for art in articles:
            title = art["title"]
            if not title:
                continue
            norm = normalize_headline(title)[:60]
            if norm in seen:
                continue
            seen.add(norm)

            if has_hard_veto(title):
                vetoed = True

            if is_noise_headline(title):
                noise_skipped += 1
                continue

            cat = classify_category(title)
            if cat in REAL_CATALYSTS:
                has_real_catalyst = True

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

        snap = snaps.get(sym, {})
        last_close = snap.get("last_close")
        atr14 = snap.get("atr14")
        rsi14 = snap.get("rsi14")
        trend_ok = snap.get("trend_ok")
        stop_loss = round(last_close - 1.5 * atr14, 2) if (last_close and atr14) else None
        target_price = round(last_close + 3.0 * atr14, 2) if (last_close and atr14) else None

        avg_sent = round(sum(sentiments) / len(sentiments), 3) if sentiments else 0.0
        exp_move = round(sum(matched_moves) / len(matched_moves), 2) if matched_moves else 0.0
        exp_high = round(max(matched_p75), 2) if matched_p75 else 0.0
        win_rate = round(sum(matched_wins) / len(matched_wins), 1) if matched_wins else 50.0

        sent_pts = max(0.0, min(35.0, (avg_sent + 1.0) / 2.0 * 35.0))
        move_pts = max(0.0, min(35.0, (exp_move + 3.0) / 8.0 * 35.0))
        win_pts = max(0.0, min(20.0, win_rate / 100.0 * 20.0))
        vol_pts = 10.0 if (snap.get("vol_ratio") and snap["vol_ratio"] >= 1.3) else 5.0
        total_score = round(sent_pts + move_pts + win_pts + vol_pts, 1)

        rating, flag_note = assign_rating(
            total_score,
            regime["buy_threshold"],
            regime["strong_buy_threshold"],
            vetoed,
            trend_ok,
            rsi14,
            has_real_catalyst,
        )

        quality_flags = []
        if len(sentiments) == 0:
            quality_flags.append("No recent news")
        if last_close is None:
            quality_flags.append("Price unavailable")

        results.append({
            "symbol": sym,
            "company_name": name,
            "sector": sector,
            "last_close_inr": last_close,
            "stop_loss": stop_loss,
            "target_price": target_price,
            "atr14": atr14,
            "rsi14": rsi14,
            "dma50": snap.get("dma50"),
            "trend_status": "UP" if trend_ok is True else ("DOWN" if trend_ok is False else "N/A"),
            "news_count": len(sentiments),
            "noise_skipped": noise_skipped,
            "avg_sentiment": avg_sent,
            "matched_rules": len(matched_moves),
            "expected_move_pct": exp_move,
            "upside_p75_pct": exp_high,
            "hist_win_rate_pct": win_rate,
            "score": total_score,
            "rating": rating,
            "filter_note": flag_note,
            "data_quality": "; ".join(quality_flags) if quality_flags else "OK",
            "top_category": top_category,
            "top_headline": top_headline,
        })

    out_df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
    today_tag = dt.datetime.now(IST).date().isoformat()
    report_path = out_dir / f"premarket_report_{today_tag}.csv"
    out_df.to_csv(report_path, index=False)

    print("\n=== TOP 10 NSE PRE-MARKET PICKS ===")
    cols = ["symbol", "rating", "score", "last_close_inr", "stop_loss", "target_price", "rsi14", "trend_status"]
    print(out_df.head(10)[cols].to_string(index=False))
    print(f"\nFull report ({len(out_df)} stocks) saved -> {report_path}")


if __name__ == "__main__":
    main()
