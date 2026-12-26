"""
Daily Performance Tracker (Closed-Loop Scorecard)
-------------------------------------------------
Grades past premarket_report_YYYY-MM-DD.csv files (STRONG BUY / BUY / HOLD / AVOID)
against actual 1D and 3D close returns from yfinance, and writes docs/performance.json.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yfinance as yf


def evaluate_market(data_dir: Path, price_col: str, market_label: str, lookback_reports: int = 15) -> Dict:
    reports = sorted(data_dir.glob("premarket_report_*.csv"))[-lookback_reports:]
    if not reports:
        return {"market": market_label, "evaluated_signals": 0, "buckets": {}}

    today = dt.date.today()
    past_reports = []
    symbols = set()
    for rp in reports:
        try:
            rdate = dt.date.fromisoformat(rp.stem.replace("premarket_report_", ""))
        except ValueError:
            continue
        if rdate >= today:
            continue
        df = pd.read_csv(rp)
        # Grade top 15 by score per day to stay fast
        df = df.sort_values("score", ascending=False).head(15)
        past_reports.append((rdate, df))
        symbols.update(df["symbol"].astype(str).str.strip().tolist())

    if not past_reports or not symbols:
        return {"market": market_label, "evaluated_signals": 0, "buckets": {}}

    sym_list = sorted(symbols)
    try:
        raw = yf.download(sym_list, period="2mo", auto_adjust=True, progress=False, group_by="ticker", threads=True)
    except Exception:
        return {"market": market_label, "evaluated_signals": 0, "buckets": {}}

    single = len(sym_list) == 1
    records: List[Dict] = []

    for rdate, df in past_reports:
        for _, row in df.iterrows():
            sym = str(row["symbol"]).strip()
            rating = str(row.get("rating", "HOLD")).upper()
            try:
                sdf = raw if single else raw[sym]
                if sdf is None or sdf.empty:
                    continue
                close = sdf["Close"].dropna()
                dates = [idx.date() for idx in close.index]
                # Find first trading day >= report date
                entry_idx = next((i for i, d in enumerate(dates) if d >= rdate), None)
                if entry_idx is None or entry_idx == 0:
                    continue
                prev_close = float(close.iloc[entry_idx - 1])
                if prev_close <= 0:
                    continue
                d1_ret = (float(close.iloc[entry_idx]) - prev_close) / prev_close * 100.0
                d3_ret = None
                if entry_idx + 2 < len(close):
                    d3_ret = (float(close.iloc[entry_idx + 2]) - prev_close) / prev_close * 100.0
                records.append({
                    "date": rdate.isoformat(),
                    "symbol": sym,
                    "rating": rating,
                    "ret_1d_pct": round(d1_ret, 2),
                    "ret_3d_pct": round(d3_ret, 2) if d3_ret is not None else None,
                    "hit_1d": (d1_ret > 0) if "BUY" in rating else ((d1_ret < 0) if rating == "AVOID" else None),
                })
            except Exception:
                continue

    buckets: Dict[str, Dict] = {}
    for rating in ("STRONG BUY", "BUY", "HOLD", "AVOID"):
        sub = [r for r in records if r["rating"] == rating]
        if not sub:
            continue
        avg_1d = round(sum(r["ret_1d_pct"] for r in sub) / len(sub), 2)
        d3_vals = [r["ret_3d_pct"] for r in sub if r["ret_3d_pct"] is not None]
        avg_3d = round(sum(d3_vals) / len(d3_vals), 2) if d3_vals else None
        hits = [r["hit_1d"] for r in sub if r["hit_1d"] is not None]
        hit_rate = round(sum(1 for h in hits if h) / len(hits) * 100.0, 1) if hits else None
        buckets[rating] = {
            "count": len(sub),
            "avg_1d_pct": avg_1d,
            "avg_3d_pct": avg_3d,
            "hit_rate_pct": hit_rate,
        }

    return {
        "market": market_label,
        "evaluated_signals": len(records),
        "buckets": buckets,
        "recent": sorted(records, key=lambda x: x["date"], reverse=True)[:10],
    }


def main() -> None:
    payload = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "india": evaluate_market(Path("data"), "last_close_inr", "India (NSE)"),
        "us": evaluate_market(Path("data_us"), "last_close_usd", "US"),
    }
    docs = Path("docs")
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "performance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Updated docs/performance.json — India signals: {payload['india']['evaluated_signals']}, "
        f"US signals: {payload['us']['evaluated_signals']}"
    )


if __name__ == "__main__":
    main()
