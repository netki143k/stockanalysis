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


def load_enrichment_bundle(docs_dir: Path = Path("docs")) -> Dict:
    """Load the JSON blocks used by the dashboard and news analyst."""
    docs_dir = Path(docs_dir)
    bundle = {
        name: _read_json(docs_dir / f"{name}.json")
        for name in ("stock_enrichment", "sector_heatmap", "watchlist_alerts")
    }
    stocks = bundle["stock_enrichment"].get("stocks")
    if not isinstance(stocks, dict) or not stocks:
        candidates = _read_json(docs_dir / "enriched_candidates.json")
        stocks = {}
        for market in ("india", "us"):
            for row in candidates.get(market, []) or []:
                if isinstance(row, dict) and row.get("symbol"):
                    stocks[str(row["symbol"]).strip().upper()] = row
    bundle["stock_enrichment"] = {**bundle["stock_enrichment"], "stocks": stocks}
    return bundle


def format_stock_enrichment_suffix(symbol: str, stocks: Dict) -> str:
    row = (stocks or {}).get(str(symbol).strip().upper()) or {}
    parts = []
    for key, label, suffix in (
        ("composite_score_0_100", "comp", ""),
        ("pe", "PE", ""), ("roe_pct", "ROE", "%"),
        ("ret_1m_pct", "1M", "%"), ("next_earnings", "earnings", ""),
    ):
        if row.get(key) is not None:
            parts.append(f"{label}={row[key]}{suffix}")
    return " | " + " ".join(parts) if parts else ""


def render_enrichment_inline_html(symbol: str, stocks: Dict) -> str:
    suffix = format_stock_enrichment_suffix(symbol, stocks)
    return f'<small>{html.escape(suffix.strip(" |"))}</small>' if suffix else ""


def render_sector_heatmaps_html(heatmap: Dict) -> str:
    sections = []
    for market in ("india", "us"):
        block = (heatmap or {}).get(market) or {}
        sectors = block.get("sectors") or []
        if not sectors:
            continue
        items = []
        for sector in sectors:
            if not isinstance(sector, dict):
                continue
            name = html.escape(str(sector.get("sector", sector.get("ticker", ""))))
            value = sector.get("ret_1m_pct")
            try:
                change = f"{float(value):+.1f}%"
            except (TypeError, ValueError):
                change = "N/A"
            items.append(f"<li>{name} · 1M {change}</li>")
        sections.append(f"<div><strong>{market.upper()} sectors</strong><ul>{''.join(items)}</ul></div>")
    return "".join(sections)


def render_watchlist_alert_chips_html(alerts: Dict) -> str:
    rows = (alerts or {}).get("alerts") or (alerts or {}).get("holdings") or []
    chips = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        flags = row.get("flags") or row.get("triggers") or []
        symbol = html.escape(str(row.get("symbol", "")))
        detail = html.escape(", ".join(map(str, flags)))
        if symbol and detail:
            chips.append(f"<span>{symbol} · {detail}</span>")
    return "<div>" + " ".join(chips) + "</div>" if chips else ""


def build_llm_enrichment_context(docs_dir: Path = Path("docs"), top_k: int = 25) -> str:
    """Return high-signal India + US enrichment data + strict Buy/Wait/Avoid rubric for Gemini."""
    hm = _read_json(docs_dir / "sector_heatmap.json")
    enr = _read_json(docs_dir / "enriched_candidates.json")
    wl = _read_json(docs_dir / "watchlist_alerts.json")
    oe_all = _read_json(docs_dir / "official_earnings.json")
    bt = _read_json(docs_dir / "backtest_30d.json")

    lines: List[str] = []

    # 1. Market Rotation & Sector Heatmap (India + US)
    if hm:
        lines.append("=== 1. SECTOR ROTATION & HEATMAP (INDIA + US) ===")
        for label, key in (("India", "india"), ("US", "us")):
            block = hm.get(key) or {}
            rot = block.get("rotation", "NEUTRAL")
            avg1m = block.get("avg_1m_pct", 0.0)
            secs = block.get("sectors") or []
            sec_bits = []
            for s in secs:
                if not isinstance(s, dict):
                    continue
                sname = s.get("sector") or s.get("name") or s.get("ticker") or "Unknown"
                d1 = s.get("day_pct") if s.get("day_pct") is not None else s.get("ret_1d_pct", s.get("1d_pct", s.get("chg_1d_pct")))
                m1 = s.get("ret_1m_pct") if s.get("ret_1m_pct") is not None else s.get("1m_pct", s.get("chg_1m_pct"))
                d1_s = f"{float(d1):+.1f}%" if d1 is not None else "n/a"
                m1_s = f"{float(m1):+.1f}%" if m1 is not None else "n/a"
                sec_bits.append(f"{sname} (1D {d1_s}, 1M {m1_s})")
            sec_str = ", ".join(sec_bits)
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
                oe_map = (oe_all.get(key) or {}) if isinstance(oe_all, dict) else {}
                oe_rec = oe_map.get(str(x.get("symbol", ""))) or {}
                if oe_rec.get("verified_recent"):
                    parts.append(f"OFFICIAL_FILING[{oe_rec.get('source')}:{oe_rec.get('form')}:{oe_rec.get('filing_date')}]")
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
        "\n=== 3.5 RECENT NET-OF-COST MODEL ACCURACY (CALIBRATE CONFIDENCE) ===\n"
        + "\n".join(
            f"[{lbl}] Net BUY win: {((bt.get(k) or {}).get('buy_net_win_rate_pct'))}% | "
            f"Net avg 1D: {((bt.get(k) or {}).get('buy_net_avg_1d_pct'))}% | "
            f"RT cost: {((bt.get(k) or {}).get('round_trip_cost_pct'))}% | "
            f"Period: {(bt.get(k) or {}).get('start_date')}->{(bt.get(k) or {}).get('end_date')}"
            for lbl, k in (("India", "india"), ("US", "us"))
            if (bt.get(k) or {}).get("status") == "OK"
        )
        + "\n\n=== 4. INSTRUCTIONS FOR MORE ACCURATE STRONG BUY / BUY / HOLD / AVOID VERDICTS ===\n"
        "1. Read EVERY stock's complete news headline(s) TOGETHER with its Phase 2 score, "
        "learned rules, sector rotation, fundamentals, peer P/E comps, technicals, and earnings date.\n"
        "2. Reject/penalize generic market-wrap or listicle headlines (e.g., 'Nifty 50 Outlook', "
        "'Top 5 stocks to buy') — only reward stock-specific news catalysts (earnings beat/miss, "
        "order win, guidance change, upgrade/downgrade, regulatory action, major capex).\n"
        "3. Apply these risk guardrails before giving a BUY:\n"
        "   - EARNINGS_SOON (<=14 days): downgrade BUY to HOLD BEFORE results are out.\n   - POST-EARNINGS + GOOD PRE-MARKET: if an earnings report was just published AND pre-market/early move is positive (>= +0.5% pre-market or >= +1.0% 1D) with no hard red flags, label it BUY (or STRONG BUY if score >= 72).\n"
        "   - RSI >= 72 (overbought) or Analyst upside < 0%: prefer WAIT over chasing.\n"
        "   - PE >= +30% vs sector median WITHOUT RevYoY >= 15%: flag valuation risk.\n"
        "   - During RISK-OFF rotation, favor high-ROE / Low-Debt / Defensive leaders.\n"
        "4. Include a balanced mix of India and US stocks. For each pick, explain in 1 short, "
        "plain-English sentence whether to BUY, WAIT, or AVOID and cite the exact catalyst + key metric.\n"
        "5. Prioritize OFFICIAL_FILING (SEC EDGAR / NSE) over secondary blogs; ignore rumors/listicles.\n"
        "6. Keep risk discipline: suggest <=1% account risk per pick (cap 20% single stock) and avoid putting >25% of BUY picks in one sector.\n"
        "7. Preferred fields per item: market, symbol, verdict (STRONG BUY|BUY|HOLD|AVOID), confidence (0-100), "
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


def _post_earnings_premarket_ok(x: Dict) -> Tuple[bool, Optional[float]]:
    """Return (True, move_pct) if earnings were just published AND pre-market/early reaction is strong."""
    import datetime as _dt

    just_pub = bool(x.get("earnings_just_published") or x.get("post_earnings"))
    if not just_pub:
        for dkey in ("last_earnings", "next_earnings"):
            ds = str(x.get(dkey) or "")[:10]
            if len(ds) == 10:
                try:
                    days_ago = (_dt.date.today() - _dt.date.fromisoformat(ds)).days
                    if 0 <= days_ago <= 3:
                        just_pub = True
                        break
                except Exception:
                    pass
    if not just_pub:
        txt = f"{x.get('news_headline','')} {x.get('headline','')} {x.get('catalyst_type','')}".lower()
        if any(k in txt for k in ("earnings beat", "results beat", "q1 profit", "q2 profit", "q3 profit", "q4 profit", "quarterly results", "earnings report")):
            just_pub = True

    if not just_pub:
        return False, None

    pm = x.get("premarket_pct") if x.get("premarket_pct") is not None else x.get("pre_market_pct")
    if pm is not None:
        try:
            pm_f = float(pm)
            return (pm_f >= 0.5), round(pm_f, 2)
        except Exception:
            pass
    d1 = x.get("day_pct")
    if d1 is not None:
        try:
            d1_f = float(d1)
            return (d1_f >= 1.0), round(d1_f, 2)
        except Exception:
            pass
    return False, None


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

    post_earn_ok, pm_move = _post_earnings_premarket_ok(x)
    if post_earn_ok and p2_rating != "AVOID" and comp >= 45:
        move_txt = f" ({pm_move:+.1f}%)" if pm_move is not None else ""
        reasons.insert(0, f"Earnings out + strong pre-market{move_txt}")
        if comp >= 72:
            label, bg, fg = "STRONG BUY", "#15803d", "#ffffff"
        else:
            label, bg, fg = "BUY", "#dcfce7", "#166534"
        return label, bg, fg, " · ".join(reasons[:2])

    if p2_rating == "AVOID" or comp < 50:
        label, bg, fg = "AVOID", "#fee2e2", "#991b1b"
        if not reasons:
            reasons.append("Weak combined score right now")
    elif earn_soon:
        label, bg, fg = "HOLD", "#fef3c7", "#92400e"
        reasons.insert(0, f"Earnings due {next_earn} — wait for results")
    elif comp >= 72 and p2_rating not in ("HOLD", "AVOID"):
        label, bg, fg = "STRONG BUY", "#15803d", "#ffffff"
        if not reasons:
            reasons.append("Top score across trend & fundamentals")
    elif comp >= 62 and p2_rating != "HOLD":
        label, bg, fg = "BUY", "#dcfce7", "#166534"
        if not reasons:
            reasons.append("Strong trend and fundamentals")
    else:
        label, bg, fg = "HOLD", "#fef3c7", "#92400e"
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


def _est_1d_move(x: Dict, verdict: str) -> Optional[float]:
    """Return predicted 1D % move from Phase 2 if available, else score-calibrated model estimate."""
    for key in ("pred_1d_pct", "pred_1d", "expected_return_pct", "exp_1d_pct"):
        val = x.get(key)
        if val is not None:
            try:
                v = float(val)
                return round(v * 100.0 if abs(v) < 0.08 else v, 2)
            except Exception:
                pass
    comp = x.get("composite_score_0_100")
    if comp is None:
        return None
    # Smooth, conservative 1D estimate centered around score=50 (~ ±1.5% range)
    est = (float(comp) - 50.0) * 0.045
    if verdict == "HOLD":
        est = max(-0.3, min(0.3, est))
    return round(max(-2.5, min(2.5, est)), 2)


def _calc_max_alloc_label(x: Dict, verdict: str) -> str:
    """Return suggested max position size for <=1% account risk (capped at 20% single stock)."""
    if verdict in ("AVOID", "HOLD"):
        return "—"
    price = x.get("price")
    sl = x.get("stop_loss") or x.get("sl")
    stop_pct = None
    if price and sl:
        try:
            p_f, s_f = float(price), float(sl)
            if p_f > 0 and s_f < p_f:
                stop_pct = (p_f - s_f) / p_f * 100.0
        except Exception:
            pass
    if stop_pct is None or stop_pct <= 0.5:
        stop_pct = 3.0 if verdict == "BUY" else 2.5
    alloc = min(20.0, max(3.0, 1.0 / (stop_pct / 100.0)))
    return f"≤1% risk (max {alloc:.0f}%)"


def _sector_concentration_banner(enriched: List[tuple]) -> str:
    """Warn if >25% of STRONG BUY / BUY picks sit in the same sector."""
    buys = [t[2] for t in enriched if t[3] in ("STRONG BUY", "BUY")]
    if len(buys) < 3:
        return ""
    counts: Dict[str, int] = {}
    for x in buys:
        sec = str(x.get("sector") or "Unknown").strip()
        if sec and sec.lower() != "unknown":
            counts[sec] = counts.get(sec, 0) + 1
    warnings = []
    for sec, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
        pct = cnt / len(buys) * 100.0
        if pct > 25.0:
            warnings.append(f"{html.escape(sec)}: {cnt}/{len(buys)} ({pct:.0f}%)")
    if not warnings:
        return ""
    return (
        f'<div style="background:#fef3c7;border:1px solid #f59e0b;border-radius:8px;'
        f'padding:7px 11px;font-size:12px;color:#92400e;margin-bottom:10px;">'
        f'<strong>Sector Concentration Warning (&gt;25%):</strong> {" · ".join(warnings)}</div>'
    )


def _render_simple_cards(title: str, items: List[Dict], currency: str) -> str:
    """Render India or US Buy / Wait / Avoid picks as a clean, sortable-by-verdict table."""
    if not items:
        return ""
    enriched = []
    for x in items[:25]:
        label, bg, fg, reason = _verdict_for_stock(x)
        order = {"STRONG BUY": 0, "BUY": 1, "HOLD": 2, "AVOID": 3}[label]
        enriched.append((order, -(x.get("composite_score_0_100") or 0), x, label, bg, fg, reason))
    enriched.sort(key=lambda t: (t[0], t[1]))

    sym_curr = "₹" if currency == "INR" else "$"
    off_earn_all = _read_json(Path("docs/official_earnings.json"))
    off_earn_map = (off_earn_all.get("india" if currency == "INR" else "us") or {}) if isinstance(off_earn_all, dict) else {}
    rows: List[str] = []
    for _, _, x, label, bg, fg, reason in enriched:
        sym = html.escape(str(x.get("symbol", "")))
        name = html.escape(str(x.get("company_name") or sym))
        score = x.get("composite_score_0_100")
        score_str = f"{score}/100" if score is not None else "—"
        price = x.get("price")
        price_str = f"{sym_curr}{price:,.2f}" if price is not None else "—"
        upside = x.get("analyst_target_upside_pct")
        upside_str = f"{upside:+.1f}%" if upside is not None else "—"
        upside_color = "#16a34a" if (upside or 0) > 0 else ("#dc2626" if (upside or 0) < 0 else "#6b7280")
        earn = x.get("next_earnings") or "—"
        earn_html = f'<span style="color:#b45309;font-weight:600;">⚠ {html.escape(earn)}</span>' if x.get("earnings_within_14d") else html.escape(earn)
        oe = off_earn_map.get(str(x.get("symbol", ""))) or {}
        if oe.get("verified_recent"):
            src_tag = "NSE" if oe.get("source") == "NSE_FILINGS" else "SEC"
            earn_html += f' <span style="background:#dcfce7;color:#166534;font-size:10px;padding:1px 5px;border-radius:999px;font-weight:700;">✓ {src_tag}</span>'
        risk_lbl = _calc_max_alloc_label(x, label)
        pe = f"{x['pe']}" if x.get("pe") is not None else "—"
        roe = f"{x['roe_pct']}%" if x.get("roe_pct") is not None else "—"
        rsi = f"{x['rsi_14']}" if x.get("rsi_14") is not None else "—"
        est_1d = _est_1d_move(x, label)
        est_str = f"{est_1d:+.2f}%" if est_1d is not None else "—"
        est_color = "#16a34a" if (est_1d or 0) > 0 else ("#dc2626" if (est_1d or 0) < 0 else "#6b7280")

        rows.append(
            f'<tr style="border-bottom:1px solid #f3f4f6;">'
            f'<td style="padding:9px 8px;white-space:nowrap;">'
            f'<span style="background:{bg};color:{fg};font-weight:700;font-size:11.5px;padding:3px 9px;border-radius:999px;">{label}</span></td>'
            f'<td style="padding:9px 8px;"><strong>{sym}</strong>'
            f'<div style="font-size:11px;color:#6b7280;">{name}</div></td>'
            f'<td style="padding:9px 8px;white-space:nowrap;">{price_str}</td>'
            f'<td style="padding:9px 8px;white-space:nowrap;"><strong>{score_str}</strong></td>'
            f'<td style="padding:9px 8px;white-space:nowrap;color:{est_color};font-weight:600;">{est_str}</td>'
            f'<td style="padding:9px 8px;white-space:nowrap;color:{upside_color};font-weight:600;">{upside_str}</td>'
            f'<td style="padding:9px 8px;white-space:nowrap;">{pe} / {roe}</td>'
            f'<td style="padding:9px 8px;white-space:nowrap;">{rsi}</td>'
            f'<td style="padding:9px 8px;white-space:nowrap;">{earn_html}</td>'
            f'<td style="padding:9px 8px;white-space:nowrap;font-size:11.5px;color:#374151;">{html.escape(risk_lbl)}</td>'
            f'<td style="padding:9px 8px;font-size:12.5px;color:#374151;min-width:200px;">{html.escape(reason)}</td>'
            f'</tr>'
        )

    return (
        f'<div style="margin-top:18px;background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:14px;overflow-x:auto;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">'
        f'<h3 style="margin:0;font-size:17px;">{html.escape(title)}</h3>'
        f'<div style="display:flex;gap:6px;flex-wrap:wrap;font-size:11.5px;font-weight:700;">'
        f'<span style="background:#15803d;color:#fff;padding:2px 8px;border-radius:999px;">STRONG BUY: {sum(1 for t in enriched if t[3]=="STRONG BUY")}</span>'
        f'<span style="background:#dcfce7;color:#166534;padding:2px 8px;border-radius:999px;">BUY: {sum(1 for t in enriched if t[3]=="BUY")}</span>'
        f'<span style="background:#fef3c7;color:#92400e;padding:2px 8px;border-radius:999px;">HOLD: {sum(1 for t in enriched if t[3]=="HOLD")}</span>'
        f'<span style="background:#fee2e2;color:#991b1b;padding:2px 8px;border-radius:999px;">AVOID: {sum(1 for t in enriched if t[3]=="AVOID")}</span>'
        f'</div></div>'
        f'{_sector_concentration_banner(enriched)}'
        f'<table style="width:100%;border-collapse:collapse;font-size:13px;">'
        f'<thead><tr style="border-bottom:2px solid #e5e7eb;text-align:left;color:#374151;font-size:12px;">'
        f'<th style="padding:8px;">Verdict</th>'
        f'<th style="padding:8px;">Stock</th>'
        f'<th style="padding:8px;">Price</th>'
        f'<th style="padding:8px;">Score</th>'
        f'<th style="padding:8px;">Est. 1D*</th>'
        f'<th style="padding:8px;">Upside</th>'
        f'<th style="padding:8px;">P/E / ROE</th>'
        f'<th style="padding:8px;">RSI</th>'
        f'<th style="padding:8px;">Earnings</th>'
        f'<th style="padding:8px;">Max Risk</th><th style="padding:8px;">Why?</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table>'
        f'<div style="margin-top:8px;font-size:11px;color:#6b7280;">*Est. 1D = historical model / score-based guess (not guaranteed profit). Verify stop-loss &amp; position size before trading.</div>'
        f'</div>'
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
        '<strong>HOLD</strong> = mixed signals or earnings within 14 days &nbsp;·&nbsp; '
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


# ── Backwards-compatible text formatters imported by llm_top10_news.py ──
def format_sector_heatmap_text(docs_dir: Path = Path("docs")) -> str:
    hm = _read_json(Path(docs_dir) / "sector_heatmap.json")
    if not hm:
        return ""
    lines = ["=== SECTOR ROTATION & HEATMAP ==="]
    for label, key in (("India", "india"), ("US", "us")):
        block = hm.get(key) or {}
        rot = block.get("rotation", "NEUTRAL")
        secs = block.get("sectors") or []
        sec_bits = []
        for s in secs:
            if not isinstance(s, dict):
                continue
            sname = s.get("sector") or s.get("name") or s.get("ticker") or ""
            d1 = s.get("day_pct") if s.get("day_pct") is not None else s.get("ret_1d_pct", s.get("1d_pct", s.get("chg_1d_pct")))
            m1 = s.get("ret_1m_pct") if s.get("ret_1m_pct") is not None else s.get("1m_pct", s.get("chg_1m_pct"))
            d1_s = f"{float(d1):+.1f}%" if d1 is not None else "n/a"
            m1_s = f"{float(m1):+.1f}%" if m1 is not None else "n/a"
            sec_bits.append(f"{sname} (1D {d1_s}, 1M {m1_s})")
        sec_str = ", ".join(sec_bits)
        lines.append(f"[{label}] Rotation: {rot} | {sec_str}")
    return "\n".join(lines)


def format_enrichment_text(docs_dir: Path = Path("docs"), top_k: int = 25) -> str:
    return build_llm_enrichment_context(Path(docs_dir), top_k=top_k)


def format_watchlist_alerts_text(docs_dir: Path = Path("docs")) -> str:
    wl = _read_json(Path(docs_dir) / "watchlist_alerts.json")
    flagged = [h for h in (wl.get("alerts") or wl.get("holdings") or []) if isinstance(h, dict)]
    if not flagged:
        return ""
    return "\n".join(
        f"{h.get('symbol', '')}: {', '.join(map(str, h.get('flags') or h.get('triggers') or []))}"
        for h in flagged
    )


def load_enrichment_context(docs_dir: Path = Path("docs"), top_k: int = 25) -> str:
    return build_llm_enrichment_context(Path(docs_dir), top_k=top_k)
