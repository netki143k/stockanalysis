"""
Last 30 Days Local Backtest Evaluator & Dashboard Exporter (India + US)

Reads:
  - data/realtime_30d_test.csv      (India 30-day replay from backtest_30d_both.py)
  - data_us/realtime_30d_test.csv   (US 30-day replay from backtest_30d_both.py)

Outputs:
  - docs/backtest_30d.json          (clean summary KPIs, daily curve, trade log)
  - docs/backtest_30d_preview.html  (standalone local preview you can open right away)

Run locally in D:\\stockanalysis\\stockanalysis\\:
  .\\.python312\\python.exe test_30d_and_export.py
  start docs\\backtest_30d_preview.html
"""

from __future__ import annotations

from stock_core.display_time import format_ist

import datetime as dt
import html
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from signal_dedup import unique_stock_days

try:
    import yfinance as yf
except Exception:
    yf = None


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _normalize_verdict(val: str) -> str:
    s = str(val or "").strip().upper()
    if "BUY" in s or "BULL" in s or "STRONG" in s:
        return "BUY"
    if "AVOID" in s or "SELL" in s or "BEAR" in s:
        return "AVOID"
    return "WAIT"


def _fetch_benchmark_returns(ticker: str, start_date: str, end_date: str) -> Dict[str, float]:
    """Return {YYYY-MM-DD: daily_pct_return} for benchmark over the window."""
    if yf is None:
        return {}
    try:
        s_dt = dt.date.fromisoformat(start_date) - dt.timedelta(days=5)
        e_dt = dt.date.fromisoformat(end_date) + dt.timedelta(days=5)
        raw = yf.download(ticker, start=s_dt.isoformat(), end=e_dt.isoformat(), auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return {}
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        pct = close.pct_change() * 100.0
        return {idx.strftime("%Y-%m-%d"): round(float(v), 3) for idx, v in pct.dropna().items()}
    except Exception:
        return {}



# Realistic round-trip transaction + slippage costs (%)
ROUND_TRIP_COST_PCT = {
    "India (NSE)": 0.20,       # STT + brokerage + GST + slippage
    "US (NYSE/NASDAQ)": 0.05,  # Spread + SEC/FINRA fee + slippage
}


def _load_market_df(csv_path: Path, market_label: str) -> Tuple[pd.DataFrame, str]:
    if not csv_path.exists():
        return pd.DataFrame(), f"Missing {csv_path}"
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(), f"Empty {csv_path}"
    if df.empty:
        return pd.DataFrame(), f"Empty {csv_path}"

    date_col = _pick_col(df, ["date", "signal_date", "news_date", "pub_date", "published"])
    sym_col = _pick_col(df, ["symbol", "ticker", "stock"])
    verdict_col = _pick_col(df, ["rating", "verdict", "signal", "action", "decision", "label"])
    actual_col = _pick_col(df, ["actual_1d", "actual_1d_pct", "actual_ret_1d", "actual", "ret_1d_pct", "ret_1d"])
    pred_col = _pick_col(df, ["pred_1d", "pred_1d_pct", "predicted_1d", "predicted", "pred"])
    headline_col = _pick_col(df, ["headline", "title", "news"])
    score_col = _pick_col(df, ["score"])

    if not actual_col or not verdict_col or not date_col or not sym_col:
        return pd.DataFrame(), f"Required columns not found in {csv_path}: cols={list(df.columns)}"

    out = pd.DataFrame()
    out["market"] = [market_label] * len(df)
    out["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d") if date_col else ""
    out["symbol"] = df[sym_col].fillna("").astype(str)
    if score_col:
        out["score"] = pd.to_numeric(df[score_col], errors="coerce")
    out["verdict"] = df[verdict_col].map(_normalize_verdict)
    out["actual_1d_pct"] = pd.to_numeric(df[actual_col], errors="coerce")
    out["pred_1d_pct"] = pd.to_numeric(df[pred_col], errors="coerce") if pred_col else np.nan
    out["headline"] = df[headline_col].astype(str).str.slice(0, 120) if headline_col else ""

    out = out.dropna(subset=["actual_1d_pct"]).copy()
    # Keep values in % (if CSV stored decimals like 0.012 instead of 1.2, auto-scale)
    if not actual_col.lower().endswith("_pct") and not out.empty and out["actual_1d_pct"].abs().median() < 0.15 and out["actual_1d_pct"].abs().max() < 1.0:
        out["actual_1d_pct"] = out["actual_1d_pct"] * 100.0
    if pred_col and not pred_col.lower().endswith("_pct") and not out["pred_1d_pct"].dropna().empty:
        if out["pred_1d_pct"].abs().median() < 0.15 and out["pred_1d_pct"].abs().max() < 1.0:
            out["pred_1d_pct"] = out["pred_1d_pct"] * 100.0

    # Restrict to last 30 calendar days if dates exist
    if date_col and out["date"].str.len().gt(0).any():
        valid_dates = sorted([d for d in out["date"].unique() if isinstance(d, str) and len(d) == 10])
        if valid_dates:
            end_d = dt.date.fromisoformat(valid_dates[-1])
            cutoff = (end_d - dt.timedelta(days=90)).isoformat()
            out = out[out["date"] >= cutoff].copy()

    return unique_stock_days(out), ""


def _summarize_market(df: pd.DataFrame, market_label: str, bench_ticker: str) -> Dict:
    df = unique_stock_days(df)
    if df.empty:
        return {"market": market_label, "status": "NO_DATA", "total": 0}

    valid_dates = sorted([d for d in df["date"].unique() if isinstance(d, str) and len(d) == 10])
    start_date = valid_dates[0] if valid_dates else ""
    end_date = valid_dates[-1] if valid_dates else ""
    bench_map = _fetch_benchmark_returns(bench_ticker, start_date, end_date) if start_date and end_date else {}

    stats: Dict[str, Dict] = {}
    for v in ("BUY", "WAIT", "AVOID"):
        sub = df[df["verdict"] == v]
        n = int(len(sub))
        if n == 0:
            stats[v] = {"count": 0, "hit_rate_pct": None, "avg_actual_1d_pct": None, "avg_pred_1d_pct": None}
            continue
        if v == "BUY":
            hit = float((sub["actual_1d_pct"] > 0).mean() * 100.0)
        elif v == "AVOID":
            hit = float((sub["actual_1d_pct"] <= 0).mean() * 100.0)
        else:
            hit = float((sub["actual_1d_pct"].abs() <= 1.0).mean() * 100.0)
        avg_pred = round(float(sub["pred_1d_pct"].mean()), 2) if sub["pred_1d_pct"].notna().any() else None
        stats[v] = {
            "count": n,
            "hit_rate_pct": round(hit, 1),
            "avg_actual_1d_pct": round(float(sub["actual_1d_pct"].mean()), 2),
            "avg_pred_1d_pct": avg_pred,
        }

    mae = None
    both = df.dropna(subset=["pred_1d_pct", "actual_1d_pct"])
    if not both.empty:
        mae = round(float((both["actual_1d_pct"] - both["pred_1d_pct"]).abs().mean()), 2)

    rt_cost = ROUND_TRIP_COST_PCT.get(market_label, 0.15)
    df = df.copy()
    df["net_1d_pct"] = df["actual_1d_pct"] - rt_cost
    buys = df[df["verdict"] == "BUY"].copy()
    buy_net_win = round(float((buys["net_1d_pct"] > 0).mean() * 100.0), 1) if not buys.empty else None
    buy_net_avg = round(float(buys["net_1d_pct"].mean()), 2) if not buys.empty else None
    best_pick = None
    worst_pick = None
    if not buys.empty:
        bi = buys["actual_1d_pct"].idxmax()
        wi = buys["actual_1d_pct"].idxmin()
        best_pick = {
            "date": str(buys.loc[bi, "date"]),
            "symbol": str(buys.loc[bi, "symbol"]),
            "ret_1d_pct": round(float(buys.loc[bi, "actual_1d_pct"]), 2),
        }
        worst_pick = {
            "date": str(buys.loc[wi, "date"]),
            "symbol": str(buys.loc[wi, "symbol"]),
            "ret_1d_pct": round(float(buys.loc[wi, "actual_1d_pct"]), 2),
        }

    # Build equal-weight daily cumulative curve for BUY picks vs benchmark
    curve: List[Dict] = []
    cum_buy = 100.0
    cum_bench = 100.0
    bench_rets = []
    for d in valid_dates:
        day_buys = buys[buys["date"] == d]
        day_ret = float(day_buys["net_1d_pct"].mean()) if not day_buys.empty else 0.0
        b_ret = bench_map.get(d, 0.0)
        bench_rets.append(b_ret)
        cum_buy *= (1.0 + day_ret / 100.0)
        cum_bench *= (1.0 + b_ret / 100.0)
        curve.append(
            {
                "date": d,
                "buy_day_pct": round(day_ret, 2),
                "bench_day_pct": round(b_ret, 2),
                "buy_equity": round(cum_buy, 2),
                "bench_equity": round(cum_bench, 2),
                "buy_count": int(len(day_buys)),
            }
        )

    baseline_avg_1d = round(float(df["actual_1d_pct"].mean()), 2)
    bench_avg_1d = round(float(np.mean(bench_rets)), 2) if bench_rets else None

    trades = []
    recent = df.sort_values(["date", "verdict"], ascending=[False, True]).head(80)
    for _, r in recent.iterrows():
        act = round(float(r["actual_1d_pct"]), 2)
        verdict = str(r["verdict"])
        outcome = "WIN" if (verdict == "BUY" and act > 0) or (verdict == "AVOID" and act <= 0) else ("OK" if verdict == "WAIT" else "LOSS")
        trades.append(
            {
                "date": str(r["date"]),
                "symbol": str(r["symbol"]),
                "verdict": verdict,
                "actual_1d_pct": act,
                "pred_1d_pct": round(float(r["pred_1d_pct"]), 2) if pd.notna(r["pred_1d_pct"]) else None,
                "outcome": outcome,
                "headline": str(r["headline"]),
            }
        )

    return {
        "market": market_label,
        "status": "OK",
        "benchmark": bench_ticker,
        "start_date": start_date,
        "end_date": end_date,
        "total": int(len(df)),
        "mae_pct": mae,
        "baseline_avg_1d_pct": baseline_avg_1d,
        "benchmark_avg_1d_pct": bench_avg_1d,
        "round_trip_cost_pct": rt_cost,
        "buy_net_win_rate_pct": buy_net_win,
        "buy_net_avg_1d_pct": buy_net_avg,
        "buy_cum_return_pct": round(cum_buy - 100.0, 2),
        "bench_cum_return_pct": round(cum_bench - 100.0, 2),
        "verdicts": stats,
        "best_buy": best_pick,
        "worst_buy": worst_pick,
        "daily_curve": curve,
        "trades": trades,
    }


def _svg_equity_curve(curve: List[Dict], label: str) -> str:
    if len(curve) < 2:
        return '<div style="font-size:12px;color:#6b7280;">Not enough daily points for chart.</div>'
    w, h, pad = 520, 150, 24
    buy_vals = [c["buy_equity"] for c in curve]
    bench_vals = [c["bench_equity"] for c in curve]
    lo = min(min(buy_vals), min(bench_vals)) - 0.5
    hi = max(max(buy_vals), max(bench_vals)) + 0.5
    span = max(hi - lo, 1.0)

    def _pts(vals: List[float]) -> str:
        out = []
        for i, v in enumerate(vals):
            x = pad + (w - 2 * pad) * (i / (len(vals) - 1))
            y = h - pad - (h - 2 * pad) * ((v - lo) / span)
            out.append(f"{x:.1f},{y:.1f}")
        return " ".join(out)

    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;background:#f9fafb;border-radius:8px;border:1px solid #e5e7eb;">'
        f'<polyline fill="none" stroke="#9ca3af" stroke-width="2" stroke-dasharray="4 3" points="{_pts(bench_vals)}" />'
        f'<polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{_pts(buy_vals)}" />'
        f'<text x="{pad}" y="16" font-size="11" fill="#374151">{html.escape(label)} — Green: BUY picks | Dashed: Benchmark (Start = 100)</text>'
        f'<text x="{pad}" y="{h-6}" font-size="10" fill="#6b7280">{html.escape(curve[0]["date"])}</text>'
        f'<text x="{w-pad-60}" y="{h-6}" font-size="10" fill="#6b7280">{html.escape(curve[-1]["date"])}</text>'
        f'</svg>'
    )


def _render_market_section(m: Dict) -> str:
    name = html.escape(str(m.get("market", "")))
    if m.get("status") != "OK":
        return f'<div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:16px;margin-top:14px;"><strong>{name}:</strong> No 30-day test data found.</div>'

    bv = m["verdicts"]["BUY"]
    av = m["verdicts"]["AVOID"]
    buy_win = f"{bv['hit_rate_pct']}%" if bv["hit_rate_pct"] is not None else "—"
    buy_avg = f"{bv['avg_actual_1d_pct']:+.2f}%" if bv["avg_actual_1d_pct"] is not None else "—"
    avoid_win = f"{av['hit_rate_pct']}%" if av["hit_rate_pct"] is not None else "—"
    cum_buy = f"{m['buy_cum_return_pct']:+.2f}%"
    cum_bench = f"{m['bench_cum_return_pct']:+.2f}%"
    best = m.get("best_buy")
    worst = m.get("worst_buy")
    best_str = f"{best['symbol']} ({best['ret_1d_pct']:+.1f}%)" if best else "—"
    worst_str = f"{worst['symbol']} ({worst['ret_1d_pct']:+.1f}%)" if worst else "—"

    rows = []
    for t in m.get("trades", [])[:40]:
        badge_bg = "#dcfce7" if t["outcome"] == "WIN" else ("#fee2e2" if t["outcome"] == "LOSS" else "#f3f4f6")
        badge_fg = "#166534" if t["outcome"] == "WIN" else ("#991b1b" if t["outcome"] == "LOSS" else "#4b5563")
        rows.append(
            f'<tr style="border-bottom:1px solid #f3f4f6;">'
            f'<td>{html.escape(t["date"])}</td>'
            f'<td><strong>{html.escape(t["symbol"])}</strong></td>'
            f'<td>{html.escape(t["verdict"])}</td>'
            f'<td>{t["actual_1d_pct"]:+.2f}%</td>'
            f'<td><span style="background:{badge_bg};color:{badge_fg};padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;">{t["outcome"]}</span></td>'
            f'</tr>'
        )

    return (
        f'<div style="background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:16px;margin-top:16px;">'
        f'<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:12px;">'
        f'<h2 style="margin:0;font-size:18px;">{name} — Last 30 Days ({m["start_date"]} → {m["end_date"]})</h2>'
        f'<span style="font-size:12px;color:#6b7280;">{m["total"]} graded signals · MAE {m["mae_pct"]}%</span>'
        f'</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:12px;">'
        f'<div style="background:#f0fdf4;border-radius:10px;padding:10px 12px;"><div style="font-size:12px;color:#166534;">BUY Win Rate (n={bv["count"]})</div><div style="font-size:22px;font-weight:700;color:#166534;">{buy_win}</div></div>'
        f'<div style="background:#f9fafb;border-radius:10px;padding:10px 12px;"><div style="font-size:12px;color:#374151;">Avg 1D BUY Return</div><div style="font-size:22px;font-weight:700;color:#111827;">{buy_avg}</div><div style="font-size:11px;color:#6b7280;">30D cum: {cum_buy} vs {cum_bench}</div></div>'
        f'<div style="background:#fef2f2;border-radius:10px;padding:10px 12px;"><div style="font-size:12px;color:#991b1b;">AVOID Accuracy (n={av["count"]})</div><div style="font-size:22px;font-weight:700;color:#991b1b;">{avoid_win}</div></div>'
        f'<div style="background:#f9fafb;border-radius:10px;padding:10px 12px;"><div style="font-size:12px;color:#374151;">Best / Worst BUY</div><div style="font-size:13px;font-weight:600;color:#166534;">{html.escape(best_str)}</div><div style="font-size:13px;font-weight:600;color:#991b1b;">{html.escape(worst_str)}</div></div>'
        f'</div>'
        f'{_svg_equity_curve(m.get("daily_curve", []), name + " vs " + str(m.get("benchmark", "")))}'
        f'<details style="margin-top:12px;">'
        f'<summary style="cursor:pointer;color:#2563eb;font-size:13px;font-weight:600;">Show recent 30-day trades</summary>'
        f'<div style="overflow-x:auto;margin-top:8px;">'
        f'<table style="width:100%;border-collapse:collapse;font-size:12.5px;">'
        f'<thead><tr style="border-bottom:1px solid #e5e7eb;text-align:left;"><th>Date</th><th>Stock</th><th>Verdict</th><th>Actual 1D</th><th>Result</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div></details></div>'
    )


def build_backtest_scorecard_html(data: Dict) -> str:
    return (
        '<section style="margin:20px auto;max-width:1040px;font-family:system-ui,-apple-system,sans-serif;padding:0 12px;">'
        '<h1 style="margin:0 0 4px;font-size:22px;">Local Test Results (India + US)</h1>'
        f'<p style="margin:0;font-size:12.5px;color:#6b7280;">Updated {html.escape(format_ist(data.get("updated_utc","")))} · Equal-weight 1-day simulation after estimated trading costs.</p>'
        + _render_market_section(data.get("india") or {})
        + _render_market_section(data.get("us") or {})
        + '<p style="margin-top:16px;font-size:11px;color:#6b7280;">This is for informational purposes only. For financial advice, consult a professional.</p>'
        '</section>'
    )


def main() -> None:
    ind_df, ind_err = _load_market_df(Path("data/realtime_30d_test.csv"), "India (NSE)")
    us_df, us_err = _load_market_df(Path("data_us/realtime_30d_test.csv"), "US (NYSE/NASDAQ)")
    if ind_err:
        print(f"[India] {ind_err}")
    if us_err:
        print(f"[US] {us_err}")

    india = _summarize_market(ind_df, "India (NSE)", "^NSEI")
    us = _summarize_market(us_df, "US (NYSE/NASDAQ)", "^GSPC")
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    payload = {"updated_utc": now_utc, "india": india, "us": us}
    docs = Path("docs")
    docs.mkdir(parents=True, exist_ok=True)

    (docs / "backtest_30d.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Last 30 Days — Local Test Results</title></head>"
        "<body style='margin:0;background:#f3f4f6;color:#111827;'>"
        + build_backtest_scorecard_html(payload)
        + "</body></html>"
    )
    (docs / "backtest_30d_preview.html").write_text(page, encoding="utf-8")

    for label, m in (("India", india), ("US", us)):
        if m.get("status") == "OK":
            bv = m["verdicts"]["BUY"]
            av = m["verdicts"]["AVOID"]
            buy_avg = bv["avg_actual_1d_pct"]
            buy_avg_text = f"{buy_avg:+.2f}%" if buy_avg is not None else "N/A"
            print(
                f"[{label}] {m['start_date']} -> {m['end_date']} | n={m['total']} | MAE={m['mae_pct']}% | "
                f"BUY: n={bv['count']}, win={bv['hit_rate_pct']}%, avg1D={buy_avg_text} | "
                f"AVOID: n={av['count']}, acc={av['hit_rate_pct']}% | "
                f"30D Cum BUY={m['buy_cum_return_pct']:+.2f}% vs Bench={m['bench_cum_return_pct']:+.2f}%"
            )
    print("Saved docs/backtest_30d.json and docs/backtest_30d_preview.html")


if __name__ == "__main__":
    main()
