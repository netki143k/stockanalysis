"""
Tabbed Dashboard Builder -> docs/index.html (India + US)

Four clean, mobile-friendly tabs with zero external dependencies:
  1. Stock Recommendations (Main) — Market traffic light, Holdings alerts, simple Buy/Wait/Avoid cards
  2. LLM News Feed                — Ranked Gemini daily picks + catalyst headlines & reasons
  3. Phase 1 Dashboard            — Stocks in universe, learned rules count, newly verified LLM rules,
                                    blocked noise phrases, and top rule table (India + US)

Reads whatever exists cleanly (never crashes if a JSON file is missing):
  - docs/sector_heatmap.json
  - docs/enriched_candidates.json
  - docs/watchlist_alerts.json
  - docs/llm_top10_news.json
  - docs/performance.json
  - docs/backtest_30d.json
  - data/ & data_us/: nse_universe_1000plus.csv, us_universe_1000plus.csv,
                      learned_rules.json, suggested_rules_review.json, noise_phrases.json

Run directly in D:\\stockanalysis\\stockanalysis\\:
  .\\.python312\\python.exe tabbed_dashboard_builder.py
  start docs\\index.html
"""

from __future__ import annotations

from stock_core.display_time import format_ist

import datetime as dt
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urlencode, urlsplit

import pandas as pd

from enrichment_helpers import (
    _human_alert,
    _read_json,
    _render_market_mood_card,
    _render_simple_cards,
)
from stock_core.forward_validation import read_jsonl
from stock_core.intelligence_view import render_intelligence
from stock_core.model_intelligence import instant, write_intelligence
from stock_core.price_report import previous_session_with_references


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return int(len(pd.read_csv(path)))
    except Exception:
        return 0


def _load_rules_list(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict):
        if isinstance(raw.get("rules"), list):
            return [r for r in raw["rules"] if isinstance(r, dict)]
        out = []
        for k, v in raw.items():
            if isinstance(v, dict):
                e = dict(v)
                e.setdefault("pattern", k)
                out.append(e)
        return out
    return []


def _extract_llm_items(raw: Any) -> List[Dict]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        for key in ("top10", "picks", "suggestions", "items", "recommendations", "results"):
            if isinstance(raw.get(key), list):
                return [x for x in raw[key] if isinstance(x, dict)]
    return []


def _build_tab_recommendations(docs: Path) -> str:
    hm = _read_json(docs / "sector_heatmap.json")
    enr = _read_json(docs / "enriched_candidates.json")
    if not enr:
        raw_se = _read_json(docs / "stock_enrichment.json")
        if raw_se:
            if isinstance(raw_se, dict) and ("india" in raw_se or "us" in raw_se):
                enr = raw_se
            else:
                items = list(raw_se.values()) if isinstance(raw_se, dict) else (raw_se if isinstance(raw_se, list) else [])
                items = [x for x in items if isinstance(x, dict)]
                ind, us = [], []
                for x in items:
                    sym = str(x.get("symbol") or x.get("ticker") or "")
                    mkt = str(x.get("market") or "").lower()
                    if "india" in mkt or sym.upper().endswith((".NS", ".BO")):
                        ind.append(x)
                    else:
                        us.append(x)
                enr = {"india": ind, "us": us}
    wl = _read_json(docs / "watchlist_alerts.json")
    bt = _read_json(docs / "backtest_30d.json")

    parts: List[str] = [
        '<div class="subtitle">Simple daily action plan — <strong>BUY</strong> = strong score, no near-term earnings &nbsp;·&nbsp; '
        '<strong>HOLD</strong> = mixed or earnings ≤14d &nbsp;·&nbsp; <strong>AVOID</strong> = weak score.</div>'
    ]

    if hm:
        parts.append('<div class="mood-row">')
        parts.append(_render_market_mood_card("India Market (NSE)", hm.get("india") or {}))
        parts.append(_render_market_mood_card("US Market (S&P Sectors)", hm.get("us") or {}))
        parts.append("</div>")

    # Compact 30-day proof strip if backtest_30d.json exists
    if bt and (bt.get("india", {}).get("status") == "OK" or bt.get("us", {}).get("status") == "OK"):
        tiles = []
        for label, key in (("India 30D BUY Win", "india"), ("US 30D BUY Win", "us")):
            m = bt.get(key) or {}
            bv = (m.get("verdicts") or {}).get("BUY") or {}
            if m.get("status") == "OK" and bv.get("hit_rate_pct") is not None:
                tiles.append(
                    f'<div class="kpi"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-val green">{bv["hit_rate_pct"]}%</div>'
                    f'<div class="kpi-sub">avg 1D {bv.get("avg_actual_1d_pct", 0):+.2f}% · n={bv.get("count", 0)}</div></div>'
                )
        if tiles:
            parts.append('<div class="kpi-grid" style="margin-top:14px;">' + "".join(tiles) + "</div>")

    # Plain-English holdings alerts
    flagged = [h for h in (wl.get("holdings") or []) if h.get("triggers")]
    if flagged:
        chips = "".join(
            f'<div class="alert-chip"><strong>{html.escape(str(h["symbol"]))}:</strong> '
            f'{html.escape(" · ".join(_human_alert(t) for t in h["triggers"]))}</div>'
            for h in flagged
        )
        parts.append(
            f'<div style="margin-top:14px;"><div class="sec-mini">Your Holdings to Check</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;">{chips}</div></div>'
        )

    if enr:
        dates = enr.get("source_report_dates") or {}
        for market, label, currency in (("india", "India", "INR"), ("us", "US", "USD")):
            date = html.escape(str(dates.get(market) or "Unavailable"))
            parts.append(f'<div class="meta">{label} scoring report date · {date}</div>')
            parts.append(_render_simple_cards(f"{label} Picks — Strong Buy / Buy / Hold / Avoid", enr.get(market) or [], currency))
    else:
        parts.append(
            '<div class="empty-box">No enriched recommendations found yet. Run '
            '<code>enrich_fundamentals_and_sectors.py</code> first.</div>'
        )
    return "\n".join(parts)


def _badge_style(label: str) -> Tuple[str, str]:
    s = label.upper()
    if any(k in s for k in ("BUY", "BULL")):
        return "#dcfce7", "#166534"
    if any(k in s for k in ("AVOID", "BEAR", "SELL")):
        return "#fee2e2", "#991b1b"
    return "#fef3c7", "#92400e"


def _news_source_link(url, headline):
    """Render a saved article URL, or a clearly labeled search for legacy picks."""
    url = str(url or "").strip()
    try:
        parsed = urlsplit(url)
        valid = parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)
    except ValueError:
        valid = False
    if valid:
        label = "Read original article"
    elif headline:
        url = "https://news.google.com/search?" + urlencode({"q": str(headline)})
        label = "Search for article · source URL unavailable"
    else:
        return ""
    return (f'<a href="{html.escape(url, quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">{label} ↗</a>')


def _build_tab_llm_feed(docs: Path) -> str:
    raw_path = docs / "llm_top10_news.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else {}
    items = _extract_llm_items(raw)

    if not items:
        return (
            '<div class="empty-box">No LLM news picks found in <code>docs/llm_top10_news.json</code> yet. '
            'Run <code>llm_top10_news.py</code> with <code>GEMINI_API_KEY</code> set.</div>'
        )

    updated = ""
    if isinstance(raw, dict):
        updated = format_ist(raw.get("updated_utc") or raw.get("date") or "")

    cards: List[str] = []
    for idx, x in enumerate(items, 1):
        market = html.escape(str(x.get("market") or ""))
        sym = html.escape(str(x.get("symbol") or x.get("ticker") or ""))
        verdict = str(x.get("impact") or x.get("verdict") or x.get("sentiment") or x.get("rating") or "HOLD").upper()
        bg, fg = _badge_style(verdict)
        conf = x.get("confidence") if x.get("confidence") is not None else x.get("score")
        conf_str = f"{conf}/100" if conf is not None else "—"
        cat = html.escape(str(x.get("catalyst_type") or x.get("category") or "News Catalyst"))
        headline_text = str(x.get("news_headline") or x.get("headline") or x.get("title") or "")
        headline = html.escape(headline_text)
        source_link = _news_source_link(x.get("url"), headline_text)
        published = instant(x.get("published_at"))
        if published:
            age = (dt.datetime.now(dt.timezone.utc) - published).total_seconds() / 3600
            freshness = (f"Published {format_ist(published)}" +
                         (" · Older than 24h" if age > 24 else ""))
        else:
            freshness = "Publication time unavailable"
        reason = html.escape(str(x.get("why_it_matters") or x.get("reason") or x.get("rationale") or x.get("summary") or ""))
        risk = html.escape(str(x.get("key_risk") or ""))

        risk_html = f'<div style="font-size:12px;color:#991b1b;margin-top:2px;"><strong>Risk:</strong> {risk}</div>' if risk else ""
        reason_html = f'<div style="font-size:13px;color:#1f2937;">{reason}</div>' if reason else ""

        cards.append(
            f'<div class="card">'
            f'<div class="card-top">'
            f'<div><span class="rank">#{idx}</span> <strong style="font-size:15px;">{sym}</strong> '
            f'<span class="pill-gray">{market}</span></div>'
            f'<span class="badge" style="background:{bg};color:{fg};">{html.escape(verdict)} ({html.escape(conf_str)})</span>'
            f'</div>'
            f'<div style="font-size:12px;color:#2563eb;font-weight:600;">{cat}</div>'
            f'<div style="font-size:13.5px;font-weight:600;color:#111827;">{headline}</div>'
            f'<div style="font-size:13px;">{source_link}</div>'
            f'<div class="meta">{html.escape(freshness)}</div>'
            f'{reason_html}{risk_html}'
            f'</div>'
        )

    hdr = f'<div class="subtitle">Gemini ranked news catalysts{" · Updated " + html.escape(updated) if updated else ""}.</div>'
    return hdr + '<div class="grid">' + "".join(cards) + "</div>"


def _build_tab_daily_top10(docs: Path) -> str:
    parts = ['<div class="subtitle">Daily full-universe scans. Forecasts are estimates; '
             'these scans do not establish verified pre-market performance.</div>']
    for market, label in (("india", "India"), ("us", "US")):
        payload = _read_json(docs / f"daily_top10_{market}.json")
        parts.append(f'<h3>{label} Daily Top 10</h3>')
        if not payload:
            parts.append('<div class="empty-box">No daily scan published yet.</div>')
            continue
        date = html.escape(str(payload.get("date") or "Unavailable"))
        updated = html.escape(format_ist(payload.get("generated_at") or ""))
        parts.append(f'<div class="meta">Scan date {date} · {updated} · '
                     f'{int(payload.get("scanned_stocks") or 0)} stocks scanned · '
                     f'{int(payload.get("stocks_with_recent_news") or 0)} with recent news</div>')
        if payload.get("scope") == "preview_watchlist":
            parts.append('<div class="meta"><strong>Preliminary watchlist scan.</strong> '
                         'The full-universe scan has not been published yet.</div>')
        reasons = payload.get("rejection_reasons") or {}
        if reasons:
            summary = ", ".join(f"{html.escape(str(k))}: {int(v)}" for k, v in reasons.items())
            parts.append(f'<div class="meta">Filter counts (may overlap) · {summary}</div>')
        parts.append('<div class="meta">Qualified BUYs appear first. Watchlist entries are for research '
                     'and do not qualify for sentiment feedback.</div>')
        cards = []
        for row in payload.get("top10", []):
            symbol = html.escape(str(row.get("symbol") or ""))
            headline = html.escape(str(row.get("headline") or ""))
            explanation = html.escape(str(row.get("explanation") or ""))
            selection = "Qualified BUY" if row.get("selection_type", "qualified_buy") == "qualified_buy" else "Watchlist"
            move = row.get("predicted_pct")
            forecast = f"{html.escape(str(move))}%" if isinstance(move, (int, float)) else "Unavailable"
            cards.append(f'<div class="card"><strong>#{int(row.get("rank") or 0)} {symbol}</strong>'
                         f'<div><strong>{selection}</strong> · {html.escape(str(row.get("rating") or ""))}</div>'
                         f'<div>Score {html.escape(str(row.get("score")))} · '
                         f'Estimated move {forecast}</div>'
                         f'<div class="meta">Sentiment adjustment '
                         f'{html.escape(str(row.get("sentiment_adjustment", 0)))} · '
                         f'{html.escape(str(row.get("category") or ""))} / '
                         f'{html.escape(str(row.get("sentiment") or ""))}</div>'
                         f'<div>{headline}</div>{_news_source_link(row.get("url"), row.get("headline"))}'
                         f'<div class="meta">{explanation}</div></div>')
        parts.append('<div class="grid">' + "".join(cards) + '</div>' if cards else
                     '<div class="empty-box">No candidates met the evidence and forecast filters.</div>')
    feedback = _read_json(docs / "daily_sentiment_rules.json")
    rules = feedback.get("rules", [])
    parts.append(f'<h3>Sentiment feedback</h3><div class="meta">'
                 f'{sum(r.get("status") == "active" for r in rules)} active rules · '
                 f'{len(rules)} patterns tracked</div>')
    return "".join(parts)


def _phase1_market_block(title: str, folder: Path, universe_csv: str) -> str:
    n_universe = _count_csv_rows(folder / universe_csv)
    rules = _load_rules_list(folder / "learned_rules.json")
    n_rules = len(rules)
    n_llm_rules = sum(1 for r in rules if str(r.get("source", "")).startswith("llm_phase1"))

    review = _read_json(folder / "suggested_rules_review.json")
    sugs = review.get("suggestions") or []
    n_proposed = len(sugs)
    n_verified = sum(1 for s in sugs if s.get("passed"))
    n_rejected = max(0, n_proposed - n_verified)
    last_ref = html.escape(format_ist(review.get("updated_utc") or "Not run yet"))

    noise_path = folder / "noise_phrases.json"
    noise_list = []
    if noise_path.exists():
        try:
            noise_list = json.loads(noise_path.read_text(encoding="utf-8"))
        except Exception:
            noise_list = []
    n_noise = len(noise_list) if isinstance(noise_list, list) else 0

    # Sort top rules by win_rate / samples
    def _sort_key(r: Dict) -> Tuple[int, float]:
        samp = int(r.get("samples") or r.get("count") or 0)
        wr = float(r.get("win_rate") or r.get("hit_rate") or 0.0)
        return (samp, wr)

    top_rules = sorted(rules, key=_sort_key, reverse=True)[:12]
    rows = []
    for r in top_rules:
        pat = html.escape(str(r.get("pattern") or r.get("keyword") or r.get("rule") or "—"))
        rating = str(r.get("rating") or r.get("direction") or "—").upper()
        bg, fg = _badge_style(rating)
        samp = r.get("samples") or r.get("count") or "—"
        wr = r.get("win_rate") or r.get("hit_rate")
        wr_str = f"{float(wr):.1f}%" if wr is not None else "—"
        avg_r = r.get("avg_excess_1d") if r.get("avg_excess_1d") is not None else r.get("avg_ret_1d")
        avg_str = f"{float(avg_r):+.2f}%" if avg_r is not None else "—"
        src = "LLM Verified" if str(r.get("source", "")).startswith("llm_phase1") else "Statistical"
        rows.append(
            f"<tr><td><strong>{pat}</strong></td>"
            f'<td><span class="badge" style="background:{bg};color:{fg};font-size:11px;padding:2px 7px;">{html.escape(rating)}</span></td>'
            f"<td>{samp}</td><td>{wr_str}</td><td>{avg_str}</td><td><small>{src}</small></td></tr>"
        )
    table_body = "".join(rows) or '<tr><td colspan="6">No learned rules found yet.</td></tr>'

    # Rejected/unproven rules preview inside <details>
    rej_items = [s for s in sugs if not s.get("passed")]
    rej_html = ""
    if rej_items:
        rej_li = "".join(
            f"<li><strong>{html.escape(str(s.get('pattern','')))}</strong> "
            f"({html.escape(str(s.get('direction','')))}) — {html.escape(str(s.get('reason','')))}</li>"
            for s in rej_items[:15]
        )
        rej_html = (
            f'<details style="margin-top:10px;font-size:12.5px;color:#4b5563;">'
            f'<summary style="cursor:pointer;color:#2563eb;">Show {len(rej_items)} unproven LLM suggestions (not merged)</summary>'
            f'<ul style="margin:6px 0 0 18px;padding:0;">{rej_li}</ul></details>'
        )

    return (
        f'<div class="panel">'
        f'<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:10px;">'
        f'<h3 style="margin:0;">{html.escape(title)}</h3>'
        f'<span style="font-size:12px;color:#6b7280;">Last LLM refinement: {last_ref}</span></div>'
        f'<div class="kpi-grid">'
        f'<div class="kpi"><div class="kpi-label">Stocks in Universe</div><div class="kpi-val">{n_universe:,}</div><div class="kpi-sub">{html.escape(universe_csv)}</div></div>'
        f'<div class="kpi"><div class="kpi-label">Total Learned Rules</div><div class="kpi-val">{n_rules}</div><div class="kpi-sub">{n_llm_rules} from LLM gate</div></div>'
        f'<div class="kpi"><div class="kpi-label">Last Run Rules Added</div><div class="kpi-val green">+{n_verified}</div><div class="kpi-sub">{n_proposed} proposed · {n_rejected} rejected</div></div>'
        f'<div class="kpi"><div class="kpi-label">Noise Phrases Blocked</div><div class="kpi-val">{n_noise}</div><div class="kpi-sub">Fake / blog filter</div></div>'
        f'</div>'
        f'<div style="overflow-x:auto;margin-top:12px;">'
        f'<table class="tbl"><thead><tr>'
        f'<th>Rule Pattern</th><th>Signal</th><th>Samples</th><th>Win Rate</th><th>Avg 1D / Exc</th><th>Source</th>'
        f'</tr></thead><tbody>{table_body}</tbody></table></div>'
        f'{rej_html}'
        f'</div>'
    )


def _build_tab_phase1() -> str:
    hdr = (
        '<div class="subtitle">Cumulative weekly training report — tracks stocks analyzed, total rules, '
        'new LLM-discovered rules passing the backtest gate, and blocked fake/generic noise phrases.</div>'
    )
    return (
        hdr
        + _phase1_market_block("India (NSE) — Phase 1 Report", Path("data"), "nse_universe_1000plus.csv")
        + _phase1_market_block("US (NYSE/NASDAQ) — Phase 1 Report", Path("data_us"), "us_universe_1000plus.csv")
    )


def _build_tab_previous_session(data_dir: Path = Path("data"), now=None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    rows = previous_session_with_references(
        read_jsonl(data_dir / "forward_predictions.jsonl"),
        read_jsonl(data_dir / "forward_outcomes.jsonl"), now, data_dir)
    if not rows:
        return ('<div class="empty-box">No completed captured sessions yet. '
                'Run Forward Prediction Validation before the market opens and grade after close.</div>')

    def text(value):
        return html.escape(str(value)) if value is not None and value != "" else "—"

    def price(value, currency):
        if value is None:
            return "—"
        try:
            return f"{html.escape(str(currency or ''))} {float(value):,.2f}".strip()
        except (TypeError, ValueError):
            return "—"

    parts = ['<div class="subtitle">Latest completed captured session per market. '
             'REPLAY_REFERENCE rows are historical replays with unverified pre-market timing '
             'and are excluded from forward accuracy statistics.</div>']
    for market, label in (("india", "India (NSE)"), ("us", "US (NYSE/NASDAQ)")):
        selected = [r for r in rows if r["market"] == market]
        if not selected:
            parts.append(f'<div class="empty-box">{label} · No completed session captured.</div>')
            continue
        body = []
        for row in selected:
            bg, fg = _badge_style(str(row.get("rating") or ""))
            headline = text(row.get("top_headline"))
            url = str(row.get("top_headline_url") or "")
            if url.startswith(("https://", "http://")):
                headline = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{headline}</a>'
            body.append(
                f'<tr><td><strong>{text(row.get("symbol"))}</strong><br><small>{text(row.get("company_name"))}</small></td>'
                f'<td><span class="badge" style="background:{bg};color:{fg}">{text(row.get("rating"))}</span></td>'
                f'<td>{text(row.get("score"))}</td>'
                f'<td>{price(row.get("reference_close"), row.get("currency"))}</td>'
                f'<td>{price(row.get("predicted_close"), row.get("currency"))}</td>'
                f'<td>{price(row.get("actual_close"), row.get("currency"))}<br><small>{text(row.get("status"))}</small></td>'
                f'<td>{text(row.get("absolute_error_pct"))}{"%" if row.get("absolute_error_pct") is not None else ""}</td>'
                f'<td>{headline}<br><small>{text(row.get("filter_note"))}</small></td></tr>')
        parts.append(
            f'<div class="panel"><h3>{label} · {text(selected[0]["date"])}</h3>'
            f'<div style="overflow-x:auto"><table class="tbl"><thead><tr>'
            f'<th>Stock</th><th>Rating</th><th>Score</th><th>Reference close</th>'
            f'<th>Predicted close</th><th>Actual close</th><th>Abs. error</th><th>Headline / note</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table></div></div>')
    return "".join(parts)


def build_tabbed_index_html(docs: Path = Path("docs")) -> Path:
    now_ist = format_ist()
    tab_rec = _build_tab_recommendations(docs)
    tab_llm = _build_tab_llm_feed(docs)
    tab_daily_top10 = _build_tab_daily_top10(docs)
    tab_p1 = _build_tab_phase1()
    tab_previous = _build_tab_previous_session()
    tab_intelligence = render_intelligence(write_intelligence())

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock Analysis Dashboard — India &amp; US</title>
<style>
  :root {{ --bg:#f3f4f6; --card:#fff; --text:#111827; --muted:#6b7280; --border:#e5e7eb; --accent:#2563eb; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  .wrap {{ max-width:1160px; margin:0 auto; padding:16px 14px 40px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:22px; }}
  .meta {{ font-size:12px; color:var(--muted); }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; border-bottom:2px solid var(--border); margin-bottom:16px; }}
  .tab-btn {{
    appearance:none; border:none; background:transparent; padding:10px 16px;
    font-size:14px; font-weight:600; color:var(--muted); cursor:pointer;
    border-bottom:3px solid transparent; margin-bottom:-2px;
  }}
  .tab-btn.active {{ color:var(--accent); border-bottom-color:var(--accent); }}
  .tab-panel {{ display:none; }}
  .tab-panel.active {{ display:block; }}
  .subtitle {{ font-size:13px; color:var(--muted); margin-bottom:12px; }}
  .mood-row {{ display:flex; flex-wrap:wrap; gap:12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 14px; display:flex; flex-direction:column; gap:6px; }}
  .card-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; }}
  .rank {{ font-size:12px; color:var(--muted); font-weight:700; }}
  .pill-gray {{ background:#f3f4f6; color:#374151; font-size:11px; padding:2px 7px; border-radius:999px; font-weight:600; }}
  .badge {{ font-size:12px; font-weight:700; padding:4px 10px; border-radius:999px; white-space:nowrap; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:14px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; }}
  .kpi {{ background:#f9fafb; border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .kpi-label {{ font-size:12px; color:var(--muted); }}
  .kpi-val {{ font-size:22px; font-weight:700; margin:2px 0; }}
  .kpi-val.green {{ color:#166534; }}
  .kpi-sub {{ font-size:11px; color:var(--muted); }}
  .sec-mini {{ font-size:14px; font-weight:700; margin-bottom:6px; }}
  .alert-chip {{ background:#fff7ed; border:1px solid #fdba74; border-radius:10px; padding:8px 12px; font-size:13px; }}
  .tbl {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  .tbl th, .tbl td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #f3f4f6; }}
  .tbl th {{ color:#374151; border-bottom:1px solid var(--border); }}
  .scroll-table {{ overflow-x:auto; max-width:100%; }}
  .empty-box {{ background:#fff; border:1px dashed #d1d5db; border-radius:12px; padding:18px; color:var(--muted); font-size:13px; }}
  footer {{ margin-top:24px; font-size:11px; color:var(--muted); }}
  @media (max-width: 640px) {{
    .wrap {{ padding:12px 10px 28px; }}
    h1 {{ font-size:20px; }}
    .tabs {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:4px; }}
    .tab-btn {{ min-height:44px; padding:8px 4px; font-size:13px; white-space:normal; }}
    .grid {{ grid-template-columns:minmax(0,1fr); }}
    .card, .panel {{ min-width:0; overflow-wrap:anywhere; }}
    .panel {{ padding:10px; }}
    .kpi-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
    .tbl {{ min-width:600px; }}
    .panel > div, .tab-panel > div {{ max-width:100%; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>India &amp; US Stock Analysis Dashboard</h1>
      <div class="meta">Updated {html.escape(now_ist)}</div>
    </div>
  </header>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="rec" onclick="showTab('rec')">Stock Recommendations</button>
    <button class="tab-btn" data-tab="llm" onclick="showTab('llm')">LLM News Feed</button>
    <button class="tab-btn" data-tab="daily" onclick="showTab('daily')">Daily Top 10</button>
    <button class="tab-btn" data-tab="p1" onclick="showTab('p1')">Phase 1 Dashboard</button>
    <button class="tab-btn" data-tab="previous" onclick="showTab('previous')">Previous Session</button>
    <button class="tab-btn" data-tab="intelligence" onclick="showTab('intelligence')">Model Intelligence</button>
  </nav>

  <section id="tab-rec" class="tab-panel active">{tab_rec}</section>
  <section id="tab-llm" class="tab-panel">{tab_llm}</section>
  <section id="tab-daily" class="tab-panel">{tab_daily_top10}</section>
  <section id="tab-p1" class="tab-panel">{tab_p1}</section>
  <section id="tab-previous" class="tab-panel">{tab_previous}</section>
  <section id="tab-intelligence" class="tab-panel">{tab_intelligence}</section>

  <footer>This is for informational purposes only. For financial advice, consult a professional.</footer>
</div>

<script>
function showTab(name) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + name));
}}
</script>
</body>
</html>
"""
    docs.mkdir(parents=True, exist_ok=True)
    out = docs / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"Built tabbed {out}")
    return out


if __name__ == "__main__":
    build_tabbed_index_html()
