"""
Build the complete daily HTML dashboard for India (NSE) & US (NYSE/NASDAQ) stocks.

Includes:
  - Market Regime banners (India ^NSEI / ^INDIAVIX & US ^GSPC / ^VIX)
  - My Holdings Alert Strip (from my_holdings.csv)
  - Live Performance Scorecard (from docs/performance.json)
  - Date Picker / Past-Reports Archive (docs/history/YYYY-MM-DD.json + manifest.json)
  - Sector-diversified Top 10 per market (max 3 stocks/sector in Top 10 view)
  - ATR Stop-Loss, Target (1:2 R:R), RSI(14), 50-DMA Trend, Filter/Veto & Data-Quality badges
  - Expandable "Show all 100" table per market
  - Mobile-responsive stacked card layout (< 768px)
"""

from __future__ import annotations

from stock_core.display_time import format_ist

import datetime as dt
import html
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from enrichment_helpers import (
    load_enrichment_bundle,
    render_enrichment_inline_html,
    render_sector_heatmaps_html,
    render_watchlist_alert_chips_html,
)


def find_latest_report(folder: Path) -> Optional[Path]:
    if not folder.exists():
        return None
    reports = sorted(folder.glob("premarket_report_*.csv"))
    return reports[-1] if reports else None


def load_json_safe(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_market_rows(report_path: Optional[Path], market: str, currency: str, price_col: str) -> List[Dict]:
    if not report_path or not report_path.exists():
        return []
    df = pd.read_csv(report_path)
    report_date = report_path.stem.replace("premarket_report_", "")
    rows: List[Dict] = []

    def _num(r, col: str, default: Optional[float] = 0.0) -> Optional[float]:
        val = r.get(col, default)
        if val is None or pd.isna(val):
            return default
        return round(float(val), 2)

    for _, r in df.iterrows():
        rows.append({
            "market": market,
            "currency": currency,
            "report_date": report_date,
            "symbol": str(r.get("symbol", "")).strip(),
            "company_name": str(r.get("company_name", "")),
            "sector": str(r.get("sector", "Unknown")),
            "last_close": _num(r, price_col, None),
            "stop_loss": _num(r, "stop_loss", None),
            "target_price": _num(r, "target_price", None),
            "rsi14": _num(r, "rsi14", None),
            "trend_status": str(r.get("trend_status", "N/A")) if not pd.isna(r.get("trend_status", "N/A")) else "N/A",
            "news_count": int(r.get("news_count", 0)) if not pd.isna(r.get("news_count", 0)) else 0,
            "avg_sentiment": round(float(r.get("avg_sentiment", 0.0)), 3) if not pd.isna(r.get("avg_sentiment", 0.0)) else 0.0,
            "expected_move_pct": _num(r, "expected_move_pct", 0.0) or 0.0,
            "upside_p75_pct": _num(r, "upside_p75_pct", 0.0) or 0.0,
            "hist_win_rate_pct": round(float(r.get("hist_win_rate_pct", 50.0)), 1) if not pd.isna(r.get("hist_win_rate_pct", 50.0)) else 50.0,
            "score": round(float(r.get("score", 0.0)), 1) if not pd.isna(r.get("score", 0.0)) else 0.0,
            "rating": str(r.get("rating", "HOLD")),
            "filter_note": "" if pd.isna(r.get("filter_note", "")) else str(r.get("filter_note", "")),
            "data_quality": "OK" if pd.isna(r.get("data_quality", "OK")) else str(r.get("data_quality", "OK")),
            "top_category": str(r.get("top_category", "General")),
            "top_headline": "" if pd.isna(r.get("top_headline", "")) else str(r.get("top_headline", "")),
        })
    return sorted(rows, key=lambda x: (x["score"], x["expected_move_pct"]), reverse=True)


def diversify_top10_order(rows: List[Dict], max_per_sector: int = 3) -> List[Dict]:
    """Place up to max_per_sector highest-scoring stocks per sector in the Top 10."""
    picked, overflow = [], []
    sec_counts: Dict[str, int] = {}
    for r in rows:
        sec = r.get("sector", "Unknown") or "Unknown"
        if len(picked) < 10 and sec_counts.get(sec, 0) < max_per_sector:
            picked.append(r)
            sec_counts[sec] = sec_counts.get(sec, 0) + 1
        else:
            overflow.append(r)
    return picked + overflow


def rating_badge(rating: str) -> str:
    r = rating.upper()
    if "STRONG BUY" in r:
        cls = "badge-strong-buy"
    elif r == "BUY":
        cls = "badge-buy"
    elif r == "HOLD":
        cls = "badge-hold"
    else:
        cls = "badge-avoid"
    return f'<span class="badge {cls}">{html.escape(r)}</span>'


def fmt_price(val: Optional[float], currency: str) -> str:
    return "—" if val is None else f"{currency}{val:,.2f}"


def fmt_pct(val: float) -> str:
    sign = "+" if val > 0 else ""
    cls = "pos" if val > 0 else ("neg" if val < 0 else "flat")
    return f'<span class="{cls}">{sign}{val:.2f}%</span>'


def render_regime_banner(label: str, regime: Dict) -> str:
    status = regime.get("status", "NEUTRAL")
    cls = "regime-on" if status == "RISK-ON" else ("regime-off" if status == "RISK-OFF" else "regime-neutral")
    vix = regime.get("vix")
    idx_c = regime.get("index_close")
    dma = regime.get("index_dma20")
    details = []
    if idx_c is not None and dma is not None:
        details.append(f"{regime.get('index_symbol', '')}: {idx_c:,.1f} vs 20-DMA {dma:,.1f}")
    if vix is not None:
        details.append(f"VIX: {vix:.2f}")
    details.append(regime.get("note", ""))
    return (
        f'<div class="regime-card {cls}">'
        f'<div class="regime-top"><strong>{html.escape(label)}</strong>'
        f'<span class="regime-pill">{html.escape(status)}</span></div>'
        f'<div class="regime-sub">{html.escape(" · ".join([d for d in details if d]))}</div>'
        f'</div>'
    )


def render_perf_panel(perf: Dict) -> str:
    def _block(title: str, data: Dict) -> str:
        n = data.get("evaluated_signals", 0)
        if not n:
            return f'<div class="perf-box"><strong>{html.escape(title)}</strong><div class="sub">Tracking begins after the first trading day closes.</div></div>'
        items = []
        for rt in ("STRONG BUY", "BUY", "AVOID"):
            b = data.get("buckets", {}).get(rt)
            if not b:
                continue
            hr = f"{b['hit_rate_pct']:.1f}%" if b.get("hit_rate_pct") is not None else "—"
            items.append(f"<span><b>{rt}</b>: {b['count']} picks · Hit {hr} · Avg 1D {b['avg_1d_pct']:+.2f}%</span>")
        body = " &nbsp;|&nbsp; ".join(items) if items else f"{n} signals logged"
        return f'<div class="perf-box"><strong>{html.escape(title)} ({n} graded)</strong><div class="sub">{body}</div></div>'

    return f'<div class="perf-grid">{_block("India Accuracy", perf.get("india", {}))}{_block("US Accuracy", perf.get("us", {}))}</div>'


def render_holdings_strip(all_rows: List[Dict]) -> str:
    hp = Path("my_holdings.csv")
    if not hp.exists():
        return ""
    try:
        hdf = pd.read_csv(hp)
        syms = {str(s).strip().upper() for s in hdf["symbol"].dropna().tolist()}
    except Exception:
        return ""
    matches = [r for r in all_rows if r["symbol"].upper() in syms]
    if not matches:
        return ""
    chips = []
    for r in matches:
        alert = " ⚠️" if r["rating"].upper() == "AVOID" or abs(r["avg_sentiment"]) >= 0.4 else ""
        chips.append(
            f'<div class="holding-chip">'
            f'<b>{html.escape(r["symbol"])}</b>{alert} '
            f'{rating_badge(r["rating"])} '
            f'<span class="sub">Score {r["score"]:.1f} · {fmt_price(r["last_close"], r["currency"])}</span>'
            f'</div>'
        )
    return f'<div class="holdings-bar"><div class="holdings-title">My Holdings Alerts</div><div class="holdings-list">{"".join(chips)}</div></div>'


def render_rows(rows: List[Dict], market_key: str, en_stocks: Optional[Dict] = None) -> str:
    if not rows:
        return (
            '<tr><td colspan="9" style="text-align:center;color:var(--muted);padding:24px;">'
            'No pre-market report found yet for this market.'
            '</td></tr>'
        )
    out = []
    for idx, r in enumerate(rows, start=1):
        sym_esc = html.escape(r["symbol"])
        name_esc = html.escape(r["company_name"])
        sec_esc = html.escape(r["sector"])
        mkt = html.escape(r["market"])
        cat_esc = html.escape(r["top_category"])
        headline_esc = html.escape(r["top_headline"])
        extra_cls = " extra-row" if idx > 10 else ""
        trend = r.get("trend_status", "N/A")
        trend_cls = "pos" if trend == "UP" else ("neg" if trend == "DOWN" else "flat")
        rsi_txt = f"RSI {r['rsi14']:.0f}" if r.get("rsi14") is not None else "RSI —"
        plan = f"SL {fmt_price(r['stop_loss'], r['currency'])} · T {fmt_price(r['target_price'], r['currency'])}"
        badges_extra = ""
        if r.get("filter_note"):
            badges_extra += f'<div class="note-tag">{html.escape(r["filter_note"])}</div>'
        if r.get("data_quality") and r["data_quality"] != "OK":
            badges_extra += f'<div class="warn-tag">⚠ {html.escape(r["data_quality"])}</div>'

        en_html = render_enrichment_inline_html(r["symbol"], en_stocks or {})

        out.append(
            f'<tr class="stock-row{extra_cls}" data-group="{market_key}" data-market="{mkt}" '
            f'data-rating="{html.escape(r["rating"].upper())}" '
            f'data-search="{sym_esc.lower()} {name_esc.lower()} {sec_esc.lower()} {cat_esc.lower()}">'
            f'<td class="num" data-label="#">{idx}</td>'
            f'<td data-label="Stock"><div class="sym">{sym_esc}</div><div class="sub">{name_esc} · {sec_esc}</div>{badges_extra}{en_html}</td>'
            f'<td data-label="Rating">{rating_badge(r["rating"])}<div class="sub"><span class="{trend_cls}">Trend {trend}</span> · {rsi_txt}</div></td>'
            f'<td class="num score-cell" data-label="Score">{r["score"]:.1f}</td>'
            f'<td class="num" data-label="Price / Plan"><div>{fmt_price(r["last_close"], r["currency"])}</div><div class="sub">{plan}</div></td>'
            f'<td class="num" data-label="Exp 1D">{fmt_pct(r["expected_move_pct"])}</td>'
            f'<td class="num" data-label="P75 Upside">{fmt_pct(r["upside_p75_pct"])}</td>'
            f'<td class="num" data-label="Win Rate">{r["hist_win_rate_pct"]:.1f}%</td>'
            f'<td data-label="Catalyst"><span class="cat">{cat_esc}</span><div class="headline">{headline_esc}</div></td>'
            f"</tr>"
        )
    return "\n".join(out)


def save_history_snapshot(docs_dir: Path, payload: Dict) -> List[str]:
    hist_dir = docs_dir / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    snap_date = payload.get("nse_report_date") or payload.get("us_report_date") or dt.date.today().isoformat()
    compact = {
        "date": snap_date,
        "updated_utc": payload["updated_utc"],
        "india_top10": payload["india_rows"][:10],
        "us_top10": payload["us_rows"][:10],
    }
    (hist_dir / f"{snap_date}.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")
    dates = sorted([p.stem for p in hist_dir.glob("*.json") if p.stem != "manifest"], reverse=True)[:30]
    (hist_dir / "manifest.json").write_text(json.dumps({"dates": dates}, indent=2), encoding="utf-8")
    return dates


def render_llm_news_section(llm_news: Dict) -> str:
    items = llm_news.get("top10", []) if isinstance(llm_news, dict) else []
    if not items:
        return ""
    dt_lbl = html.escape(str(llm_news.get("date", "")))
    model_lbl = html.escape(str(llm_news.get("model", "LLM")))
    rows_html = []
    for it in items:
        impact = str(it.get("impact", "NEUTRAL")).upper()
        imp_cls = "badge-strong-buy" if impact == "BULLISH" else ("badge-avoid" if impact == "BEARISH" else "badge-hold")
        url = str(it.get("url", "")).strip()
        hl_esc = html.escape(str(it.get("headline", "")))
        hl_html = f'<a href="{html.escape(url)}" target="_blank" rel="noopener" style="color:var(--text);text-decoration:none;">{hl_esc}</a>' if url else hl_esc
        mkt_cls = "pill-india" if str(it.get("market", "")).lower() == "india" else "pill-us"
        rows_html.append(
            f'<div style="padding:10px 12px;border-bottom:1px solid #1c2742;">'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:3px;">'
            f'<strong>#{html.escape(str(it.get("rank", "")))}</strong> '
            f'<span class="pill {mkt_cls}">{html.escape(str(it.get("market", "")))}</span> '
            f'<b>{html.escape(str(it.get("symbol", "MARKET")))}</b> '
            f'<span class="badge {imp_cls}">{html.escape(impact)} · {html.escape(str(it.get("score", "")))}</span> '
            f'<span class="cat">{html.escape(str(it.get("catalyst", "")))}</span>'
            f'</div>'
            f'<div style="font-weight:600;font-size:0.9rem;">{hl_html}</div>'
            f'<div class="sub" style="margin-top:2px;">{html.escape(str(it.get("why_it_matters", "")))}</div>'
            f'</div>'
        )
    return (
        f'<section id="llm-news-section" class="section" style="border-top:3px solid var(--accent);">'
        f'<div class="section-head"><h2>LLM Top 10 Daily News <span class="pill" style="background:rgba(56,189,248,0.2);color:#7dd3fc;">{model_lbl}</span></h2>'
        f'<span class="subtitle">Date: {dt_lbl} · Scanned {html.escape(str(llm_news.get("scanned_headlines", 0)))} headlines</span></div>'
        f'{chr(10).join(rows_html)}</section>'
    )


def build_html(
    payload: Dict,
    india_regime: Dict,
    us_regime: Dict,
    perf: Dict,
    history_dates: List[str],
    llm_news: Dict,
    enrichment: Optional[Dict] = None,
) -> str:
    en_bundle = enrichment or {}
    en_stocks = en_bundle.get("stock_enrichment", {}).get("stocks", {})
    sector_hm_html = render_sector_heatmaps_html(en_bundle.get("sector_heatmap", {}))
    alert_chips_html = render_watchlist_alert_chips_html(en_bundle.get("watchlist_alerts", {}))
    india_rows: List[Dict] = payload["india_rows"]
    us_rows: List[Dict] = payload["us_rows"]
    updated_at: str = format_ist(payload["updated_utc"])
    nse_date: str = payload["nse_report_date"] or "Not yet run"
    us_date: str = payload["us_report_date"] or "Not yet run"

    india_sb = sum(1 for r in india_rows if r["rating"].upper() == "STRONG BUY")
    india_buy = sum(1 for r in india_rows if r["rating"].upper() == "BUY")
    us_sb = sum(1 for r in us_rows if r["rating"].upper() == "STRONG BUY")
    us_buy = sum(1 for r in us_rows if r["rating"].upper() == "BUY")

    table_head = """
          <thead>
            <tr>
              <th class="num">#</th>
              <th>Stock &amp; Sector</th>
              <th>Rating &amp; Trend</th>
              <th class="num">Score</th>
              <th class="num">Price &amp; 1:2 Plan</th>
              <th class="num">Exp 1D</th>
              <th class="num">P75 Upside</th>
              <th class="num">Win Rate</th>
              <th>Top Catalyst</th>
            </tr>
          </thead>"""

    date_opts = "".join(f'<option value="{html.escape(d)}">{html.escape(d)}</option>' for d in history_dates)
    india_toggle = (
        f'<button class="toggle-btn" data-toggle="india" data-total="{len(india_rows)}">'
        f'Show all {len(india_rows)} India stocks</button>' if len(india_rows) > 10 else ""
    )
    us_toggle = (
        f'<button class="toggle-btn" data-toggle="us" data-total="{len(us_rows)}">'
        f'Show all {len(us_rows)} US stocks</button>' if len(us_rows) > 10 else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Top 10 Daily Stock Dashboard — India &amp; US</title>
  <style>
    :root {{
      --bg: #0b1020; --card: #121a30; --card-border: #223052;
      --text: #eef2ff; --muted: #94a3b8; --accent: #38bdf8;
      --india: #818cf8; --us: #34d399; --pos: #22c55e; --neg: #f43f5e; --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.45;
    }}
    .wrap {{ max-width: 1260px; margin: 0 auto; padding: 20px 14px 48px; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px; margin-bottom: 14px; }}
    h1 {{ margin: 0; font-size: 1.7rem; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); font-size: 0.88rem; margin-top: 3px; }}
    .regime-grid, .perf-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; margin-bottom: 14px; }}
    .regime-card, .perf-box {{ background: var(--card); border: 1px solid var(--card-border); border-radius: 12px; padding: 12px 14px; }}
    .regime-on {{ border-left: 4px solid var(--pos); }}
    .regime-off {{ border-left: 4px solid var(--neg); }}
    .regime-neutral {{ border-left: 4px solid var(--warn); }}
    .regime-top {{ display: flex; justify-content: space-between; align-items: center; }}
    .regime-pill {{ font-size: 0.7rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; background: #1e293b; }}
    .regime-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 4px; }}
    .holdings-bar {{
      background: linear-gradient(90deg, rgba(56,189,248,0.12), rgba(129,140,248,0.08));
      border: 1px solid var(--card-border); border-radius: 12px; padding: 12px 14px; margin-bottom: 14px;
    }}
    .holdings-title {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); font-weight: 700; margin-bottom: 8px; }}
    .holdings-list {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .holding-chip {{ background: #0d1426; border: 1px solid var(--card-border); border-radius: 8px; padding: 6px 10px; display: flex; align-items: center; gap: 8px; font-size: 0.84rem; }}
    .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 14px; }}
    .stat {{ background: var(--card); border: 1px solid var(--card-border); border-radius: 12px; padding: 13px 15px; }}
    .stat-label {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .stat-val {{ font-size: 1.25rem; font-weight: 700; margin-top: 4px; }}
    .toolbar {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 16px; padding: 10px 14px;
      background: var(--card); border: 1px solid var(--card-border); border-radius: 12px;
    }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }}
    button, input, select {{
      background: #0d1426; color: var(--text); border: 1px solid var(--card-border);
      border-radius: 8px; padding: 6px 11px; font-size: 0.84rem;
    }}
    button {{ cursor: pointer; }}
    button.active {{ background: var(--accent); color: #08101f; border-color: var(--accent); font-weight: 600; }}
    .section {{ background: var(--card); border: 1px solid var(--card-border); border-radius: 14px; padding: 16px; margin-bottom: 18px; }}
    .section-india {{ border-top: 3px solid var(--india); }}
    .section-us {{ border-top: 3px solid var(--us); }}
    .section-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
    h2 {{ margin: 0; font-size: 1.18rem; display: flex; align-items: center; gap: 8px; }}
    .pill {{ font-size: 0.7rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
    .pill-india {{ background: rgba(129,140,248,0.2); color: #c7d2fe; }}
    .pill-us {{ background: rgba(52,211,153,0.2); color: #bbf7d0; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 900px; }}
    th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #1c2742; vertical-align: top; font-size: 0.86rem; }}
    th {{ color: var(--muted); font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .num {{ text-align: right; white-space: nowrap; }}
    .sym {{ font-weight: 700; }}
    .sub {{ color: var(--muted); font-size: 0.76rem; }}
    .score-cell {{ font-weight: 700; color: var(--accent); }}
    .pos {{ color: var(--pos); font-weight: 600; }}
    .neg {{ color: var(--neg); font-weight: 600; }}
    .flat {{ color: var(--muted); }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; white-space: nowrap; }}
    .badge-strong-buy {{ background: rgba(34,197,94,0.22); color: #4ade80; border: 1px solid rgba(34,197,94,0.45); }}
    .badge-buy {{ background: rgba(56,189,248,0.18); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }}
    .badge-hold {{ background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.35); }}
    .badge-avoid {{ background: rgba(244,63,94,0.18); color: #fda4af; border: 1px solid rgba(244,63,94,0.4); }}
    .cat {{ display: inline-block; font-size: 0.68rem; color: var(--accent); background: rgba(56,189,248,0.12); padding: 1px 6px; border-radius: 4px; margin-bottom: 3px; }}
    .note-tag {{ font-size: 0.68rem; color: #fcd34d; margin-top: 2px; }}
    .warn-tag {{ font-size: 0.68rem; color: #fda4af; margin-top: 2px; }}
    .headline {{ color: #cbd5e1; font-size: 0.78rem; max-width: 300px; }}
    .toggle-wrap {{ text-align: center; margin-top: 10px; }}
    .toggle-btn {{ background: transparent; color: var(--accent); border: 1px solid var(--card-border); padding: 7px 16px; border-radius: 8px; font-weight: 600; }}
    .extra-row {{ display: none; }}
    .jump-links a {{ color: var(--accent); text-decoration: none; font-size: 0.84rem; margin-right: 10px; font-weight: 600; }}
    #historyModal {{ display: none; background: #0d1426; border: 1px solid var(--accent); border-radius: 12px; padding: 14px; margin-bottom: 16px; }}
    .hm-wrap {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 10px; margin-bottom: 14px; }}
    .hm-card {{ background: var(--card); border: 1px solid var(--card-border); border-radius: 12px; padding: 12px 14px; }}
    .hm-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
    .hm-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(115px, 1fr)); gap: 6px; }}
    .hm-cell {{ border-radius: 8px; padding: 6px 8px; border: 1px solid var(--card-border); font-size: 0.78rem; }}
    .hm-pos {{ background: rgba(34,197,94,0.12); border-color: rgba(34,197,94,0.35); }}
    .hm-neg {{ background: rgba(244,63,94,0.12); border-color: rgba(244,63,94,0.35); }}
    .hm-neu {{ background: #0d1426; }}
    .hm-name {{ font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .hm-val {{ font-weight: 700; margin-top: 2px; }}
    .en-row {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }}
    .en-pill {{ font-size: 0.66rem; padding: 1px 5px; border-radius: 4px; background: #1e293b; color: #cbd5e1; white-space: nowrap; }}
    .en-comp {{ background: rgba(56,189,248,0.18); color: #7dd3fc; font-weight: 600; }}
    .en-earn {{ background: rgba(245,158,11,0.22); color: #fcd34d; font-weight: 600; }}
    .en-tag {{ font-size: 0.64rem; padding: 1px 5px; border-radius: 999px; background: rgba(129,140,248,0.16); color: #c7d2fe; }}
    .alert-chip {{ flex-wrap: wrap; }}
    .alert-flag {{ font-size: 0.66rem; padding: 1px 6px; border-radius: 4px; background: rgba(245,158,11,0.18); color: #fcd34d; }}
    footer {{ color: var(--muted); font-size: 0.78rem; text-align: center; margin-top: 24px; }}

    /* Mobile stacked card view */
    @media (max-width: 768px) {{
      table {{ min-width: 0; }}
      thead {{ display: none; }}
      tbody tr {{
        display: block; background: #0d1426; border: 1px solid var(--card-border);
        border-radius: 10px; padding: 10px 12px; margin-bottom: 10px;
      }}
      td {{
        display: flex; justify-content: space-between; align-items: flex-start;
        gap: 10px; border-bottom: 1px dashed #1e293b; padding: 5px 0; text-align: right;
      }}
      td:last-child {{ border-bottom: none; display: block; text-align: left; }}
      td::before {{
        content: attr(data-label); color: var(--muted); font-size: 0.72rem;
        text-transform: uppercase; font-weight: 600; text-align: left;
      }}
      .headline {{ max-width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Top 10 Daily Stock Dashboard</h1>
        <div class="subtitle">Top 100 India (Nifty 100) &amp; Top 100 US (S&amp;P 500) · Trend, ATR 1:2 Plan, Regime Gate &amp; Sector Cap</div>
      </div>
      <div class="subtitle">Last built: {html.escape(updated_at)}</div>
    </header>

    <div class="regime-grid">
      {render_regime_banner("India Market Regime", india_regime)}
      {render_regime_banner("US Market Regime", us_regime)}
    </div>

    {render_holdings_strip(india_rows + us_rows)}
    {alert_chips_html}
    {sector_hm_html}
    {render_perf_panel(perf)}
    {render_llm_news_section(llm_news)}

    <div class="stats">
      <div class="stat">
        <div class="stat-label">India (NSE) Signals</div>
        <div class="stat-val" style="color: var(--india);">{india_sb} Strong Buy · {india_buy} Buy</div>
        <div class="sub">Scanned {len(india_rows)} stocks · {html.escape(nse_date)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">US (S&amp;P 500) Signals</div>
        <div class="stat-val" style="color: var(--us);">{us_sb} Strong Buy · {us_buy} Buy</div>
        <div class="sub">Scanned {len(us_rows)} stocks · {html.escape(us_date)}</div>
      </div>
    </div>

    <div class="toolbar">
      <div class="controls">
        <button class="active" data-filter="ALL">Top 10 / All</button>
        <button data-filter="STRONG BUY">Strong Buy</button>
        <button data-filter="BUY">Buy</button>
        <button data-filter="HOLD">Hold</button>
        <button data-filter="AVOID">Avoid</button>
      </div>
      <div class="controls">
        <span class="jump-links">
          <a href="#india-section">↓ India</a>
          <a href="#us-section">↓ US</a>
        </span>
        <select id="historySelect" title="View past report snapshot">
          <option value="">History archive...</option>
          {date_opts}
        </select>
        <input type="search" id="searchBox" placeholder="Search symbol or sector..." />
      </div>
    </div>

    <div id="historyModal"></div>

    <section id="india-section" class="section section-india">
      <div class="section-head">
        <h2>India Top 10 <span class="pill pill-india">NSE · INR ₹</span></h2>
        <span class="subtitle">Max 3/sector in Top 10 · From {len(india_rows)} stocks · {html.escape(nse_date)}</span>
      </div>
      <div class="table-wrap">
        <table>
          {table_head}
          <tbody>{render_rows(india_rows, "india", en_stocks)}</tbody>
        </table>
      </div>
      <div class="toggle-wrap">{india_toggle}</div>
    </section>

    <section id="us-section" class="section section-us">
      <div class="section-head">
        <h2>US Top 10 <span class="pill pill-us">NYSE / NASDAQ · USD $</span></h2>
        <span class="subtitle">Max 3/sector in Top 10 · From {len(us_rows)} stocks · {html.escape(us_date)}</span>
      </div>
      <div class="table-wrap">
        <table>
          {table_head}
          <tbody>{render_rows(us_rows, "us", en_stocks)}</tbody>
        </table>
      </div>
      <div class="toggle-wrap">{us_toggle}</div>
    </section>

    <footer>
      <em>This is for informational purposes only. For financial advice, consult a professional.</em>
    </footer>
  </div>

  <script>
    const buttons = document.querySelectorAll('.controls button[data-filter]');
    const toggles = document.querySelectorAll('.toggle-btn');
    const searchBox = document.getElementById('searchBox');
    const histSel = document.getElementById('historySelect');
    const histModal = document.getElementById('historyModal');
    const rows = document.querySelectorAll('tr.stock-row');
    const expanded = {{ india: false, us: false }};
    let activeFilter = 'ALL';

    function applyFilters() {{
      const q = (searchBox.value || '').trim().toLowerCase();
      const filtering = activeFilter !== 'ALL' || q.length > 0;
      rows.forEach((tr) => {{
        const grp = tr.getAttribute('data-group');
        const rating = tr.getAttribute('data-rating') || '';
        const search = tr.getAttribute('data-search') || '';
        const isExtra = tr.classList.contains('extra-row');
        let ok = activeFilter === 'ALL' ? true : rating === activeFilter;
        if (ok && q) ok = search.includes(q);
        if (ok && isExtra && !filtering && !expanded[grp]) ok = false;
        tr.style.display = ok ? '' : 'none';
      }});
    }}

    toggles.forEach((btn) => {{
      btn.addEventListener('click', () => {{
        const grp = btn.getAttribute('data-toggle');
        const total = btn.getAttribute('data-total');
        expanded[grp] = !expanded[grp];
        btn.textContent = expanded[grp]
          ? 'Collapse back to Top 10'
          : `Show all ${{total}} ${{grp === 'india' ? 'India' : 'US'}} stocks`;
        applyFilters();
      }});
    }});

    buttons.forEach((btn) => {{
      btn.addEventListener('click', () => {{
        buttons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.getAttribute('data-filter');
        applyFilters();
      }});
    }});
    searchBox.addEventListener('input', applyFilters);

    histSel.addEventListener('change', async () => {{
      const d = histSel.value;
      if (!d) {{ histModal.style.display = 'none'; return; }}
      try {{
        const res = await fetch(`history/${{d}}.json`);
        const snap = await res.json();
        const fmt = (arr) => (arr || []).slice(0, 5).map(r =>
          `<div><b>${{r.symbol}}</b> (${{r.rating}}, ${{r.score}}) — ${{r.currency}}${{r.last_close ?? '—'}}</div>`
        ).join('') || '<div>No rows</div>';
        histModal.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong>Snapshot: ${{snap.date}}</strong>
          <button onclick="document.getElementById('historyModal').style.display='none'">Close</button>
        </div>
        <div class="regime-grid">
          <div><div class="sub">India Top 5</div>${{fmt(snap.india_top10)}}</div>
          <div><div class="sub">US Top 5</div>${{fmt(snap.us_top10)}}</div>
        </div>`;
        histModal.style.display = 'block';
      }} catch (e) {{
        histModal.innerHTML = '<div class="sub">Could not load snapshot.</div>';
        histModal.style.display = 'block';
      }}
    }});

    applyFilters();
  </script>
</body>
</html>
"""


def main() -> None:
    nse_path = find_latest_report(Path("data"))
    us_path = find_latest_report(Path("data_us"))

    india_rows = diversify_top10_order(load_market_rows(nse_path, "NSE", "₹", "last_close_inr"), max_per_sector=3)
    us_rows = diversify_top10_order(load_market_rows(us_path, "US", "$", "last_close_usd"), max_per_sector=3)
    india_regime = load_json_safe(Path("data/market_regime.json"), {"status": "NEUTRAL", "note": "Run Phase 2 to populate."})
    us_regime = load_json_safe(Path("data_us/market_regime.json"), {"status": "NEUTRAL", "note": "Run Phase 2 to populate."})
    perf = load_json_safe(Path("docs/performance.json"), {})
    llm_news = load_json_safe(Path("docs/llm_top10_news.json"), {})
    enrichment = load_enrichment_bundle(Path("docs"))

    payload = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "nse_report_date": nse_path.stem.replace("premarket_report_", "") if nse_path else None,
        "us_report_date": us_path.stem.replace("premarket_report_", "") if us_path else None,
        "india_rows": india_rows,
        "us_rows": us_rows,
    }

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    hist_dates = save_history_snapshot(docs_dir, payload)
    (docs_dir / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (docs_dir / "index.html").write_text(
        build_html(payload, india_regime, us_regime, perf, hist_dates, llm_news, enrichment),
        encoding="utf-8",
    )
    print(f"Built docs/index.html — India Top 10/{len(india_rows)}, US Top 10/{len(us_rows)}, History snapshots: {len(hist_dates)}")


if __name__ == "__main__":
    main()
