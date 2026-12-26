"""
Shared helpers wiring docs/sector_heatmap.json, docs/stock_enrichment.json,
and docs/watchlist_alerts.json into llm_top10_news.py and build_dashboard.py.
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests


def load_json_safe(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_enrichment_bundle(docs_dir: Path = Path("docs")) -> Dict:
    return {
        "sector_heatmap": load_json_safe(docs_dir / "sector_heatmap.json", {}),
        "stock_enrichment": load_json_safe(docs_dir / "stock_enrichment.json", {}),
        "watchlist_alerts": load_json_safe(docs_dir / "watchlist_alerts.json", {}),
    }


def post_gemini_with_retry(
    endpoint: str,
    body: Dict,
    max_retries: int = 3,
    timeout: int = 90,
) -> requests.Response:
    """POST to Gemini API with exponential backoff on 429 / 500 / 503."""
    resp: Optional[requests.Response] = None
    for attempt in range(max_retries):
        resp = requests.post(endpoint, json=body, timeout=timeout)
        if resp.status_code not in (429, 500, 503):
            return resp
        wait = 5 * (2 ** attempt)
        print(f"Gemini temporary error ({resp.status_code}); retrying in {wait}s...")
        time.sleep(wait)
    assert resp is not None
    return resp


def format_sector_heatmap_text(heatmap: Dict) -> str:
    if not heatmap:
        return "Sector heatmap not available."
    lines: List[str] = []
    for label, key in [("India (NSE Sectors)", "india"), ("US (SPDR Sector ETFs)", "us")]:
        grp = heatmap.get(key, {})
        secs = grp.get("sectors", [])
        if not secs:
            continue
        lines.append(
            f"{label} (benchmark {grp.get('benchmark', '')}: 1W={grp.get('bench_1w_pct')}%, 1M={grp.get('bench_1m_pct')}%):"
        )
        for s in secs:
            r1w = f"{s['ret_1w_pct']:+.2f}%" if s.get("ret_1w_pct") is not None else "N/A"
            r1m = f"{s['ret_1m_pct']:+.2f}%" if s.get("ret_1m_pct") is not None else "N/A"
            lines.append(f"  - {s['sector']}: 1W={r1w}, 1M={r1m} [{s.get('signal', 'NEUTRAL')}]")
    return "\n".join(lines) if lines else "Sector heatmap not available."


def format_watchlist_alerts_text(alerts_payload: Dict) -> str:
    alerts = alerts_payload.get("alerts", []) if isinstance(alerts_payload, dict) else []
    if not alerts:
        return "No holdings alerts."
    lines = []
    for a in alerts:
        flags = ", ".join(a.get("flags", [])) or "No active flags"
        lines.append(
            f"- {a.get('symbol')} ({a.get('market')}): rating={a.get('rating')}, "
            f"comp_score={a.get('composite_score_0_100')} | {flags}"
        )
    return "\n".join(lines)


def format_stock_enrichment_suffix(symbol: str, stocks_map: Dict) -> str:
    en = stocks_map.get(symbol.upper())
    if not en:
        return ""
    parts: List[str] = []
    if en.get("composite_score_0_100") is not None:
        parts.append(f"comp={en['composite_score_0_100']}")
    if en.get("pe") is not None:
        pe_txt = f"PE={en['pe']}"
        if en.get("pe_vs_sector_pct") is not None:
            pe_txt += f" ({en['pe_vs_sector_pct']:+.0f}% vs sec)"
        parts.append(pe_txt)
    if en.get("rev_yoy_pct") is not None:
        parts.append(f"revYoY={en['rev_yoy_pct']:+.1f}%")
    if en.get("profit_yoy_pct") is not None:
        parts.append(f"profYoY={en['profit_yoy_pct']:+.1f}%")
    if en.get("earnings_within_14d"):
        parts.append(f"EARNINGS_SOON({en.get('next_earnings')})")
    if en.get("dividend_yield_pct") is not None:
        parts.append(f"div={en['dividend_yield_pct']:.2f}%")
    tags = en.get("screener_tags") or []
    if tags:
        parts.append("tags=" + ",".join(tags[:4]))
    return (" | " + " ".join(parts)) if parts else ""


def render_sector_heatmaps_html(heatmap: Dict) -> str:
    if not heatmap or (not heatmap.get("india") and not heatmap.get("us")):
        return ""

    def _grid(title: str, grp: Dict) -> str:
        secs = grp.get("sectors", [])
        if not secs:
            return ""
        cells = []
        for s in secs:
            r1m = s.get("ret_1m_pct")
            r1w = s.get("ret_1w_pct")
            sig = s.get("signal", "NEUTRAL")
            if sig == "RISK-ON":
                cls = "hm-pos"
            elif sig == "RISK-OFF":
                cls = "hm-neg"
            else:
                cls = "hm-neu"
            r1m_txt = f"{r1m:+.1f}%" if r1m is not None else "—"
            r1w_txt = f"{r1w:+.1f}%" if r1w is not None else "—"
            cells.append(
                f'<div class="hm-cell {cls}">'
                f'<div class="hm-name">{html.escape(s["sector"])}</div>'
                f'<div class="hm-val">{r1m_txt} <span class="sub">1M</span></div>'
                f'<div class="sub">1W {r1w_txt} · {html.escape(sig)}</div>'
                f'</div>'
            )
        bench_note = f"{grp.get('benchmark', '')} 1M {grp.get('bench_1m_pct', 0):+.1f}%"
        return (
            f'<div class="hm-card">'
            f'<div class="hm-head"><strong>{html.escape(title)}</strong><span class="sub">{html.escape(bench_note)}</span></div>'
            f'<div class="hm-grid">{"".join(cells)}</div>'
            f'</div>'
        )

    return (
        '<div class="hm-wrap">'
        + _grid("India Sector Heatmap (NSE)", heatmap.get("india", {}))
        + _grid("US Sector Heatmap (SPDR)", heatmap.get("us", {}))
        + '</div>'
    )


def render_watchlist_alert_chips_html(alerts_payload: Dict) -> str:
    alerts = alerts_payload.get("alerts", []) if isinstance(alerts_payload, dict) else []
    if not alerts:
        return ""
    chips = []
    for a in alerts:
        flags = a.get("flags") or []
        flag_html = "".join(f'<span class="alert-flag">{html.escape(f)}</span>' for f in flags[:3])
        comp = f"Comp {a['composite_score_0_100']:.1f}" if a.get("composite_score_0_100") is not None else ""
        chips.append(
            f'<div class="holding-chip alert-chip">'
            f'<b>{html.escape(a.get("symbol", ""))}</b>'
            f'<span class="sub">{html.escape(a.get("rating", ""))} {comp}</span>'
            f'{flag_html}'
            f'</div>'
        )
    return (
        '<div class="holdings-bar" style="margin-top:-6px;">'
        '<div class="holdings-title">Watchlist Alerts (Earnings, Comps &amp; Actions)</div>'
        f'<div class="holdings-list">{"".join(chips)}</div>'
        '</div>'
    )


def render_enrichment_inline_html(symbol: str, stocks_map: Dict) -> str:
    en = stocks_map.get(symbol.upper())
    if not en:
        return ""
    bits: List[str] = []
    if en.get("composite_score_0_100") is not None:
        bits.append(f'<span class="en-pill en-comp">Comp {en["composite_score_0_100"]:.0f}</span>')
    if en.get("pe") is not None:
        pe_s = f"P/E {en['pe']:.1f}"
        if en.get("pe_vs_sector_pct") is not None:
            pe_s += f" ({en['pe_vs_sector_pct']:+.0f}%)"
        bits.append(f'<span class="en-pill">{html.escape(pe_s)}</span>')
    if en.get("rev_yoy_pct") is not None or en.get("profit_yoy_pct") is not None:
        ry = f"R {en['rev_yoy_pct']:+.0f}%" if en.get("rev_yoy_pct") is not None else ""
        py = f"P {en['profit_yoy_pct']:+.0f}%" if en.get("profit_yoy_pct") is not None else ""
        bits.append(f'<span class="en-pill">YoY {html.escape(" ".join([x for x in (ry, py) if x]))}</span>')
    if en.get("dividend_yield_pct") is not None and en["dividend_yield_pct"] > 0:
        bits.append(f'<span class="en-pill">Div {en["dividend_yield_pct"]:.1f}%</span>')
    if en.get("earnings_within_14d"):
        bits.append(f'<span class="en-pill en-earn">⏰ Earn {html.escape(str(en.get("next_earnings", "")))}</span>')
    for tg in (en.get("screener_tags") or [])[:3]:
        bits.append(f'<span class="en-tag">{html.escape(tg)}</span>')
    return f'<div class="en-row">{"".join(bits)}</div>' if bits else ""
