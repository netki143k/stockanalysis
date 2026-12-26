"""
Strict 30-day out-of-sample walk-forward backtest for BOTH India (NSE) and US markets.
-------------------------------------------------------------------------------------
- Trains Phase 1 rules strictly on events older than (max_date - 30 days) — zero look-ahead.
- Tests every event inside the latest 30-day window.
- Applies the upgraded noise-headline filter and hard-negative veto rules.
- Outputs summary metrics + saves:
    data/realtime_30d_test.csv
    data_us/realtime_30d_test.csv
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from signal_dedup import unique_stock_days

NOISE_PATTERNS = [
    r"\bstocks? to buy\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bwhich is the better buy\b",
    r"\bmagnificent seven\b",
    r"\btop \d+ stocks?\b",
    r"\b\d+ stocks? to\b",
]
HARD_VETO_KEYWORDS = [
    "fraud", "scam", "raid", "sebi ban", "sec probe", "doj probe",
    "subpoena", "bankruptcy", "insolvency", "default", "trading halt",
]


def is_noise(title: str) -> bool:
    low = str(title).lower()
    return any(re.search(p, low) for p in NOISE_PATTERNS)


def is_veto(title: str) -> bool:
    low = str(title).lower()
    return any(kw in low for kw in HARD_VETO_KEYWORDS)


def run_market(name: str, events_path: Path, out_path: Path, min_samples: int = 3) -> None:
    if not events_path.exists():
        print(f"[{name}] Missing {events_path}")
        return

    df = pd.read_csv(events_path)
    date_col = next((c for c in ("day0_date", "event_date", "trading_date", "date") if c in df.columns), None)
    ret_col = next((c for c in ("ret_1d_pct", "actual_1d_pct") if c in df.columns), None)
    if not date_col or not ret_col:
        print(f"[{name}] Unexpected columns in {events_path}: {list(df.columns)}")
        return

    df["_dt"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
    df = df.dropna(subset=["_dt", ret_col]).copy()
    if df.empty:
        print(f"[{name}] No dated returns in {events_path}")
        return
    max_dt = df["_dt"].max()
    cutoff = max_dt - dt.timedelta(days=30)

    train = df[df["_dt"] < cutoff].copy()
    test = df[df["_dt"] >= cutoff].copy()
    if train.empty or test.empty:
        print(f"[{name}] Not enough data for 30d split (train={len(train)}, test={len(test)})")
        return

    # Learn rules strictly from training set
    rules: Dict[Tuple[str, str], Dict] = {}
    # Multiple articles in the same category should not multiply a stock-day's weight.
    if "symbol" in train.columns:
        train = train.assign(symbol=train["symbol"].astype(str).str.strip().str.upper())
        train = train.drop_duplicates(["symbol", "_dt", "category", "sentiment_bucket"])
    for (cat, bucket), grp in train.groupby(["category", "sentiment_bucket"]):
        vals = grp[ret_col].dropna()
        if len(vals) < min_samples:
            continue
        rules[(str(cat), str(bucket))] = {
            "avg_1d": float(vals.mean()),
            "win_rate": float((vals > 0).mean() * 100.0),
            "samples": int(len(vals)),
        }

    # Score unseen last 30 days
    out_rows = []
    skipped_noise = 0
    vetoed_count = 0
    for _, r in test.iterrows():
        headline = str(r.get("title", r.get("headline", "")))
        if is_noise(headline):
            skipped_noise += 1
            continue
        cat = str(r.get("category", "General"))
        bucket = str(r.get("sentiment_bucket", "Neutral"))
        sent = float(r.get("sentiment", 0.0)) if not pd.isna(r.get("sentiment", 0.0)) else 0.0
        actual = float(r[ret_col])

        rule = rules.get((cat, bucket))
        if not rule:
            continue

        exp_move = rule["avg_1d"]
        win_rate = rule["win_rate"]
        sent_pts = max(0.0, min(35.0, (sent + 1.0) / 2.0 * 35.0))
        move_pts = max(0.0, min(35.0, (exp_move + 3.0) / 8.0 * 35.0))
        win_pts = max(0.0, min(20.0, win_rate / 100.0 * 20.0))
        score = round(sent_pts + move_pts + win_pts + 5.0, 1)

        if is_veto(headline):
            rating = "AVOID"
            vetoed_count += 1
        elif score >= 75:
            rating = "STRONG BUY"
        elif score >= 60:
            rating = "BUY"
        elif score >= 45:
            rating = "HOLD"
        else:
            rating = "AVOID"

        out_rows.append({
            "date": r["_dt"].isoformat(),
            "symbol": r.get("symbol", ""),
            "prev_day_close": r.get("prev_day_close", r.get("prev_close", None)),
            "day0_close": r.get("day0_close", r.get("close", None)),
            "category": cat,
            "sentiment_bucket": bucket,
            "score": score,
            "rating": rating,
            "pred_1d_pct": round(exp_move, 2),
            "actual_1d_pct": round(actual, 2),
            "error_pct": round(abs(actual - exp_move), 2),
            "headline": headline,
        })

    res = pd.DataFrame(out_rows, columns=[
        "date", "symbol", "prev_day_close", "day0_close", "category", "sentiment_bucket",
        "score", "rating", "pred_1d_pct", "actual_1d_pct", "error_pct", "headline",
    ])
    if not res.empty:
        res = unique_stock_days(res)
    res.to_csv(out_path, index=False)

    print(f"\n=== {name} 30-DAY OUT-OF-SAMPLE TEST ===")
    print(f"Train: < {cutoff} ({len(train)} events, {len(rules)} rules)")
    print(f"Test window: {cutoff} -> {max_dt} | Matched: {len(res)} | Noise filtered: {skipped_noise} | Vetoes: {vetoed_count}")
    if res.empty:
        return
    mae = res["error_pct"].mean()
    baseline = res["actual_1d_pct"].mean()
    print(f"MAE: {mae:.2f}% | Baseline avg 1D: {baseline:+.2f}%")
    print(f"{'Rating':<12} {'Count':>6} {'Hit Rate':>10} {'Avg Pred':>10} {'Avg Actual':>11}")
    for rt in ("STRONG BUY", "BUY", "HOLD", "AVOID"):
        sub = res[res["rating"] == rt]
        if sub.empty:
            continue
        if rt in ("STRONG BUY", "BUY"):
            hit = (sub["actual_1d_pct"] > 0).mean() * 100.0
        elif rt == "AVOID":
            hit = (sub["actual_1d_pct"] < 0).mean() * 100.0
        else:
            hit = (sub["actual_1d_pct"] > 0).mean() * 100.0
        print(f"{rt:<12} {len(sub):>6} {hit:>9.1f}% {sub['pred_1d_pct'].mean():>+9.2f}% {sub['actual_1d_pct'].mean():>+10.2f}%")
    print(f"Saved -> {out_path}")


def main() -> None:
    run_market("INDIA (NSE)", Path("data/historical_events.csv"), Path("data/realtime_30d_test.csv"))
    run_market("US (NYSE/NASDAQ)", Path("data_us/historical_events.csv"), Path("data_us/realtime_30d_test.csv"))


if __name__ == "__main__":
    main()
