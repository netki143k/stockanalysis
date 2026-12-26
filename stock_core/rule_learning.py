"""Shared historical rule calculations and headline utilities."""

from typing import Dict, List, Optional
import datetime as dt
import re

import numpy as np
import pandas as pd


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


def normalize_headline(title: str) -> str:
    title = re.sub(r"\s+-\s+[^-]+$", "", title).strip().lower()
    return re.sub(r"[^a-z0-9\s]", "", title)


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


def derive_rule_rows(events_df: pd.DataFrame, min_samples: int = 5) -> Dict:
    rules = []
    grouped = events_df.groupby(["category", "sentiment_bucket"])
    for (cat, bucket), grp in grouped:
        date_col = next((c for c in ("day0_date", "event_date", "date") if c in grp.columns), None)
        if "symbol" not in grp.columns or date_col is None:
            continue
        grp = grp.dropna(subset=["symbol", date_col]).drop_duplicates(["symbol", date_col])
        n = len(grp)
        if n < max(5, min_samples):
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
    return rules
