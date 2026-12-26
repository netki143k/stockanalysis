"""
Drop-in helpers to wire India & US enrichment JSONs into:
  - llm_top10_news.py  (enrichment prompt context + Gemini 503/429 retry)
  - build_dashboard.py (Simple Buy/Wait/Avoid Dashboard OR full tables HTML)

Reads:
  - docs/sector_heatmap.json
  - docs/enriched_candidates.json
  - docs/watchlist_alerts.json
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests


def _read_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_llm_enrichment_context(docs_dir: Path = Path("docs"), top_k: int = 25) -> str:
    """Return high-signal India + US enrichment data + strict Buy/Wait/Avoid rubric for Gemini."""
    hm = _read_json(docs_dir / "sector_heatmap.json")
    enr = _read_json(docs_dir / "enriched_candidates.json")
    wl = _read_json(docs_dir / "watchlist_alerts.json")

    lines: List[str] = []

    # 1. Market Rotation & Sector Heatmap (India + US)
    if hm:
        lines.append("=== 1. SECTOR ROTATION & HEATMAP (INDIA + US) ===")
        for label, key in (("India", "india"), ("US", "us")):
            block = hm.get(key) or {}
            rot = block.get("rotation", "NEUTRAL")
            avg1m = block.get("avg_1m_pct", 0.0)
            secs = block.get("sectors") or []
            sec_str = ", ".join(
                f"{s['sector']} (1D {s['day_pct']:+.1f}%, 1M {s['ret_1m_pct']:+.1f}%)"
                for s in secs
            )
            lines.append(f"[{label}] Rotation: {rot} | AvgSector1M: {avg1m:+.1f}% | Sectors: {sec_str}")

    # 2. All 7-Dimension Enriched Metrics (India + US, Top K each)
    if enr:
        lines.append("\n=== 2. FULL QUANT, FUNDAMENTAL, EARNINGS & COMPS DATA (INDIA + US) ===")
        for label, key in (("India", "india"), ("US", "us")):
            items = (enr.get(key) or [])[:top_k]
            if not items:
                continue
            curr = "INR" if label == "India" else "USD"
            lines.append(f"--- {label} ({curr}, n={len(items)}) ---")
            for x in items:
                parts = [
                    f"{x.get('symbol')} ({x.get('sector', 'Unknown')})",
                    f"P2={x.get('phase2_rating')}/{x.get('phase2_score')}",
                    f"Scores[comp={x.get('composite_score_0_100')},fund={x.get('fund_score_0_100')},tech={x.get('tech_score_0_100')},mom={x.get('momentum_score_0_100')}]",
                ]
                # Price & Momentum
                mom_bits = []
                if x.get("price") is not None:
                    mom_bits.append(f"Px={x['price']}")
                if x.get("day_pct") is not None:
                    mom_bits.append(f"1D={x['day_pct']:+.1f}%")
                if x.get("ret_1w_pct") is not None:
                    mom_bits.append(f"1W={x['ret_1w_pct']:+.1f}%")
                if x.get("ret_1m_pct") is not None:
                    mom_bits.append(f"1M={x['ret_1m_pct']:+.1f}%")
                if x.get("ret_3m_pct") is not None:
                    mom_bits.append(f"3M={x['ret_3m_pct']:+.1f}%")
                if mom_bits:
                    parts.append("Mom[" + ",".join(mom_bits) + "]")

                # Technicals
                tech_bits = []
                if x.get("rsi_14") is not None:
                    tech_bits.append(f"RSI={x['rsi_14']}")
                if x.get("macd_hist") is not None:
                    tech_bits.append(f"MACD={x['macd_hist']:+.3f}")
                if x.get("pos_52w_pct") is not None:
                    tech_bits.append(f"52W={x['pos_52w_pct']}%")
                if x.get("vol_ratio_20d") is not None:
                    tech_bits.append(f"VolR={x['vol_ratio_20d']}x")
                if tech_bits:
                    parts.append("Tech[" + ",".join(tech_bits) + "]")

                # Fundamentals & Peer Comps
                fund_bits = []
                if x.get("pe") is not None:
                    vs = x.get("pe_vs_sector_pct")
                    vs_str = f"({vs:+.0f}% vs sec)" if vs is not None else ""
                    fund_bits.append(f"PE={x['pe']}{vs_str}")
                if x.get("pb") is not None:
                    fund_bits.append(f"PB={x['pb']}")
                if x.get("roe_pct") is not None:
                    fund_bits.append(f"ROE={x['roe_pct']}%")
                if x.get("profit_margin_pct") is not None:
                    fund_bits.append(f"PM={x['profit_margin_pct']}%")
                if x.get("debt_to_equity") is not None:
                    fund_bits.append(f"DE={x['debt_to_equity']}")
                if fund_bits:
                    parts.append("Fund[" + ",".join(fund_bits) + "]")

                # Earnings & Corporate Actions
                earn_bits = []
                if x.get("rev_yoy_pct") is not None:
                    earn_bits.append(f"RevYoY={x['rev_yoy_pct']:+.1f}%")
                if x.get("profit_yoy_pct") is not None:
                    earn_bits.append(f"ProfYoY={x['profit_yoy_pct']:+.1f}%")
                if x.get("next_earnings"):
                    flag = "EARNINGS_SOON:" if x.get("earnings_within_14d") else "NextEarn:"
                    earn_bits.append(f"{flag}{x['next_earnings']}")
                if x.get("dividend_yield_pct"):
                    earn_bits.append(f"DivY={x['dividend_yield_pct']}%")
                if x.get("last_split"):
                    earn_bits.append(f"Split={x['last_split']}")
                if earn_bits:
                    parts.append("Earn[" + ",".join(earn_bits) + "]")

                # Analyst view & Screener tags
                if x.get("analyst_target_upside_pct") is not None or x.get("recommendation"):
                    rec = x.get("recommendation") or "n/a"
                    up = f"{x['analyst_target_upside_pct']:+.1f}%" if x.get("analyst_target_upside_pct") is not None else "n/a"
                    parts.append(f"Analyst[{rec},upside={up}]")
                tag = x.get("valuation_tag")
                if tag and tag not in ("N/A", "Neutral"):
                    parts.append(f"Tags[{tag}]")

                lines.append(" | ".join(parts))

    # 3. Holdings Alerts
    if wl and wl.get("holdings"):
        flagged = [h for h in wl["holdings"] if h.get("triggers")]
        if flagged:
            lines.append("\n=== 3. MY HOLDINGS ALERTS ===")
            for h in flagged:
                lines.append(
                    f"{h['symbol']} | Px={h.get('price')} | 1D={h.get('day_pct')}% | "
                    f"RSI={h.get('rsi_14')} | comp={h.get('composite_score_0_100')} | "
                    f"Triggers: {', '.join(h['triggers'])}"
                )

    # 4. Strict Decision & Output Rubric
    lines.append(
        "\n=== 4. INSTRUCTIONS FOR MORE ACCURATE BUY / WAIT / AVOID VERDICTS ===\n"
        "1. Read EVERY stock's complete news headline(s) TOGETHER with its Phase 2 score, "
        "learned rules, sector rotation, fundamentals, peer P/E comps, technicals, and earnings date.\n"
        "2. Reject/penalize generic market-wrap or listicle headlines (e.g., 'Nifty 50 Outlook', "
        "'Top 5 stocks to buy') — only reward stock-specific news catalysts (earnings beat/miss, "
        "order win, guidance change, upgrade/downgrade, regulatory action, major capex).\n"
        "3. Apply these risk guardrails before giving a BUY:\n"
        "   - EARNINGS_SOON (<=14 days): downgrade BUY to WAIT unless it is a post-earnings catalyst.\n"
        "   - RSI >= 72 (overbought) or Analyst upside < 0%: prefer WAIT over chasing.\n"
        "   - PE >= +30% vs sector median WITHOUT RevYoY >= 15%: flag valuation risk.\n"
        "   - During RISK-OFF rotation, favor high-ROE / Low-Debt / Defensive leaders.\n"
        "4. Include a balanced mix of India and US stocks. For each pick, explain in 1 short, "
        "plain-English sentence whether to BUY, WAIT, or AVOID and cite the exact catalyst + key metric.\n"
        "5. Preferred fields per item: market, symbol, verdict (BUY|WAIT|AVOID), confidence (0-100), "
        "catalyst_type, reason (1 plain-English sentence), key_risk, news_headline."
    )
    return "\n".join(lines)

def post_gemini_with_retry(
    url: str,
    payload: Dict,
    timeout: int = 90,
    max_retries: int = 4,
    base_sleep: float = 5.0,
) -> Optional[requests.Response]:
    """POST to Gemini with exponential backoff on 429/500/502/503/504. Returns None if exhausted."""
    retryable = {429, 500, 502, 503, 504}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in retryable and attempt < max_retries:
                wait = base_sleep * (2 ** (attempt - 1))
                print(f"Gemini HTTP {resp.status_code} (attempt {attempt}/{max_retries}). Retrying in {wait:.0f}s...")
                time.sleep(wait)
                continue
            print(f"Gemini HTTP {resp.status_code} — skipping LLM update safely.")
            return None
        except requests.RequestException as exc:
            if attempt < max_retries:
                wait = base_sleep * (2 ** (attempt - 1))
                print(f"Gemini request error: {exc} (attempt {attempt}/{max_retries}). Retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                print(f"Gemini request failed after {max_retries} attempts: {exc}")
                return None
    return None


def _verdict_for_stock(x: Dict) -> Tuple[str, str, str, str]:
    """Return (verdict_label, bg_hex, fg_hex, plain_english_reason)."""
    comp = float(x.get("composite_score_0_100") or 50.0)
    p2_rating = str(x.get("phase2_rating") or "").upper()
    earn_soon = bool(x.get("earnings_within_14d"))
    next_earn = x.get("next_earnings")

    reasons: List[str] = []
    if x.get("rev_yoy_pct") is not None and x["rev_yoy_pct"] >= 12:
        reasons.append(f"Sales +{x['rev_yoy_pct']:.0f}% YoY")
    if x.get("roe_pct") is not None and x["roe_pct"] >= 18:
        reasons.append(f"High quality (ROE {x['roe_pct']:.0f}%)")
    if x.get("pe_vs_sector_pct") is not None:
        if x["pe_vs_sector_pct"] <= -10:
            reasons.append(f"Cheaper than peers ({x['pe_vs_sector_pct']:+.0f}%)")
        elif x["pe_vs_sector_pct"] >= 25:
            reasons.append(f"Pricey vs peers ({x['pe_vs_sector_pct']:+.0f}%)")
    if x.get("analyst_target_upside_pct") is not None:
        if x["analyst_target_upside_pct"] >= 12:
            reasons.append(f"Analysts see +{x['analyst_target_upside_pct']:.0f}% upside")
        elif x["analyst_target_upside_pct"] < 0:
            reasons.append(f"Trading above avg target ({x['analyst_target_upside_pct']:+.0f}%)")
    if x.get("rsi_14") is not None:
        if x["rsi_14"] >= 72:
            reasons.append("Overbought short-term")
        elif x["rsi_14"] <= 32:
            reasons.append("Oversold bounce watch")

    if p2_rating == "AVOID" or comp < 50:
        label, bg, fg = "AVOID", "#fee2e2", "#991b1b"
        if not reasons:
            reasons.append("Weak combined score right now")
    elif earn_soon:
        label, bg, fg = "WAIT", "#fef3c7", "#92400e"
        reasons.insert(0, f"Earnings due {next_earn} — wait for results")
    elif comp >= 62 and p2_rating != "HOLD":
        label, bg, fg = "BUY", "#dcfce7", "#166534"
        if not reasons:
            reasons.append("Strong trend and fundamentals")
    else:
        label, bg, fg = "WAIT", "#fef3c7", "#92400e"
        if not reasons:
            reasons.append("Mixed signals — keep on watchlist")

    return label, bg, fg, " · ".join(reasons[:2])


def _human_alert(trigger: str) -> str:
    if trigger.startswith("RSI_OVERSOLD"):
        return "Oversold — watch for bounce"
    if trigger.startswith("RSI_OVERBOUGHT"):
        return "Overbought — consider trimming/holding"
    if trigger.startswith("NEAR_52W_HIGH"):
        return "Near 52-week high"
    if trigger.startswith("NEAR_52W_LOW"):
        return "Near 52-week low — caution"
    if trigger.startswith("BIG_MOVE_1D"):
        return f"Big daily move {trigger.split(' ', 1)[-1]}"
    if trigger.startswith("EARNINGS_SOON"):
        return f"Earnings coming up {trigger.split(' ', 1)[-1]}"
    return trigger


def _render_market_mood_card(title: str, block: Dict) -> str:
    rot = str(block.get("rotation") or "NEUTRAL")
    secs = block.get("sectors") or []
    leaders = ", ".join(s.get("sector", "") for s in secs[:2]) or "N/A"
    if "RISK-ON" in rot:
        mood, bg, fg, advice = "GREEN · Favor Buying", "#dcfce7", "#166534", f"Growth sectors leading ({leaders})."
    elif "RISK-OFF" in rot:
        mood, bg, fg, advice = "RED · Be Cautious", "#fee2e2", "#991b1b", f"Defensive shift — stick to quality ({leaders})."
    else:
        mood, bg, fg, advice = "YELLOW · Be Selective", "#fef3c7", "#92400e", f"Mixed market — top sectors: {leaders}."
    return (
        f'<div style="flex:1;min-width:260px;background:{bg};border-radius:12px;padding:14px 16px;">'
        f'<div style="font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:{fg};opacity:.85;">{html.escape(title)}</div>'
        f'<div style="font-size:18px;font-weight:700;color:{fg};margin:2px 0;">{html.escape(mood)}</div>'
        f'<div style="font-size:13px;color:{fg};">{html.escape(advice)}</div></div>'
    )


def _render_simple_cards(title: str, items: List[Dict], currency: str) -> str:
    if not items:
        return ""
    enriched = []
    for x in items[:10]:
        label, bg, fg, reason = _verdict_for_stock(x)
        order = {"BUY": 0, "WAIT": 1, "AVOID": 2}[label]
        enriched.append((order, -(x.get("composite_score_0_100") or 0), x, label, bg, fg, reason))
    enriched.sort(key=lambda t: (t[0], t[1]))

    cards: List[str] = []
    for _, _, x, label, bg, fg, reason in enriched:
        sym = html.escape(str(x.get("symbol", "")))
        name = html.escape(str(x.get("company_name") or sym))
        score = x.get("composite_score_0_100", "—")
        price = x.get("price")
        sym_curr = "₹" if currency == "INR" else "$"
        price_str = f"{sym_curr}{price:,.2f}" if price is not None else "—"
        upside = x.get("analyst_target_upside_pct")
        upside_str = f"{upside:+.1f}%" if upside is not None else "—"
        upside_color = "#16a34a" if (upside or 0) > 0 else ("#dc2626" if (upside or 0) < 0 else "#6b7280")
        earn = x.get("next_earnings") or "—"
        earn_html = f"⚠ {html.escape(earn)}" if x.get("earnings_within_14d") else html.escape(earn)
        pe = f"{x['pe']}" if x.get("pe") is not None else "—"
        roe = f"{x['roe_pct']}%" if x.get("roe_pct") is not None else "—"
        rsi = f"{x['rsi_14']}" if x.get("rsi_14") is not None else "—"
        pos52 = f"{x['pos_52w_pct']}%" if x.get("pos_52w_pct") is not None else "—"
        rev = f"{x['rev_yoy_pct']:+.1f}%" if x.get("rev_yoy_pct") is not None else "—"

        cards.append(
            f'<div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px;display:flex;flex-direction:column;gap:6px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">'
            f'<div><strong style="font-size:15px;">{sym}</strong> <span style="color:#6b7280;font-size:12px;">{price_str}</span>'
            f'<div style="font-size:12px;color:#6b7280;">{name}</div></div>'
            f'<span style="background:{bg};color:{fg};font-weight:700;font-size:12px;padding:4px 10px;border-radius:999px;white-space:nowrap;">{label}</span>'
            f'</div>'
            f'<div style="font-size:13px;color:#1f2937;">{html.escape(reason)}</div>'
            f'<div style="display:flex;gap:14px;font-size:12px;color:#4b5563;">'
            f'<span>Score: <strong>{score}/100</strong></span>'
            f'<span>Upside: <strong style="color:{upside_color}">{upside_str}</strong></span>'
            f'<span>Earnings: <strong>{earn_html}</strong></span>'
            f'</div>'
            f'<details style="font-size:12px;color:#4b5563;margin-top:2px;">'
            f'<summary style="cursor:pointer;color:#2563eb;">Show details</summary>'
            f'<div style="display:flex;flex-wrap:wrap;gap:10px;padding-top:6px;">'
            f'<span>P/E: {pe}</span><span>ROE: {roe}</span><span>Rev YoY: {rev}</span>'
            f'<span>RSI: {rsi}</span><span>52W Pos: {pos52}</span>'
            f'</div></details></div>'
        )

    return (
        f'<div style="margin-top:18px;">'
        f'<h3 style="margin:0 0 10px;font-size:17px;">{html.escape(title)}</h3>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:10px;">'
        f'{"".join(cards)}</div></div>'
    )


def build_simple_verdict_dashboard_html(docs_dir: Path = Path("docs")) -> str:
    """Clean, plain-English Buy / Wait / Avoid dashboard section for India & US."""
    hm = _read_json(docs_dir / "sector_heatmap.json")
    enr = _read_json(docs_dir / "enriched_candidates.json")
    wl = _read_json(docs_dir / "watchlist_alerts.json")
    if not hm and not enr and not wl:
        return ""

    parts: List[str] = [
        '<section style="margin:20px 0;font-family:system-ui,-apple-system,sans-serif;max-width:1160px;">',
        '<h2 style="margin:0 0 4px;">Today\'s Simple Action Plan</h2>',
        '<p style="margin:0 0 12px;font-size:13px;color:#6b7280;">'
        '<strong>BUY</strong> = strong score, no near-term earnings &nbsp;·&nbsp; '
        '<strong>WAIT</strong> = mixed signals or earnings within 14 days &nbsp;·&nbsp; '
        '<strong>AVOID</strong> = weak score right now.</p>',
    ]

    if hm:
        parts.append('<div style="display:flex;flex-wrap:wrap;gap:12px;">')
        parts.append(_render_market_mood_card("India Market (NSE)", hm.get("india") or {}))
        parts.append(_render_market_mood_card("US Market (S&P Sectors)", hm.get("us") or {}))
        parts.append("</div>")

    flagged = [h for h in (wl.get("holdings") or []) if h.get("triggers")]
    if flagged:
        chips = "".join(
            f'<div style="background:#fff7ed;border:1px solid #fdba74;border-radius:10px;padding:8px 12px;font-size:13px;">'
            f'<strong>{html.escape(str(h["symbol"]))}:</strong> '
            f'{html.escape(" · ".join(_human_alert(t) for t in h["triggers"]))}</div>'
            for h in flagged
        )
        parts.append(
            f'<div style="margin-top:14px;"><strong style="display:block;margin-bottom:6px;">Your Holdings to Check</strong>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;">{chips}</div></div>'
        )

    if enr:
        parts.append(_render_simple_cards("India Picks — Buy / Wait / Avoid", enr.get("india") or [], "INR"))
        parts.append(_render_simple_cards("US Picks — Buy / Wait / Avoid", enr.get("us") or [], "USD"))

    parts.append(
        '<p style="margin-top:16px;font-size:11px;color:#6b7280;">'
        'This is for informational purposes only. For financial advice, consult a professional.</p>'
        '</section>'
    )
    return "\n".join(parts)


# Backwards-compatible alias for the earlier detailed table helper
def build_enrichment_panels_html(docs_dir: Path = Path("docs")) -> str:
    return build_simple_verdict_dashboard_html(docs_dir)
