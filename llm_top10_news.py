"""
LLM Full-Universe Analyst — Reads ALL 100 India (NSE) + ALL 100 US stocks' latest news
ALONGSIDE your learned rulebooks (data/learned_rules.json & data_us/learned_rules.json)
and Market Regime, then asks Gemini (via GEMINI_API_KEY) to suggest the Top 10 picks.

Usage:
  set GEMINI_API_KEY=your_key_here
  python llm_top10_news.py
  python llm_top10_news.py --date 2026-12-26
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

from enrichment_helpers import (
    format_sector_heatmap_text,
    format_stock_enrichment_suffix,
    format_watchlist_alerts_text,
    load_enrichment_bundle,
    post_gemini_with_retry,
)
from stock_core.forward_validation import parse_news_evidence

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


def find_report(folder: Path, target_date: dt.date) -> Optional[Path]:
    exact = folder / f"premarket_report_{target_date.isoformat()}.csv"
    if exact.exists():
        return exact
    reports = sorted(folder.glob("premarket_report_*.csv"))
    return reports[-1] if reports else None


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def summarize_rules(rulebook: Dict, max_rules: int = 25) -> str:
    rules = rulebook.get("rules", [])
    if not rules:
        return "No rules loaded."
    lines = []
    for r in rules:
        if r.get("pattern"):
            lines.append(f"- Verified phrase {r['pattern']} | {r.get('direction')} | "
                         f"n={r.get('samples')} | holdout={r.get('holdout_samples', 'legacy')}")
            continue
        if not all(isinstance(r.get(k), (int, float)) for k in ("avg_1d_pct", "p75_1d_pct")):
            continue
        lines.append(
            f"- {r.get('category')} | {r.get('sentiment_bucket')}: "
            f"avg_1d={r.get('avg_1d_pct'):+.2f}%, win={r.get('win_rate_pct')}%, "
            f"p75={r.get('p75_1d_pct'):+.2f}%, n={r.get('samples')}"
        )
    return "\n".join(lines)


def format_all_stocks(
    report_path: Optional[Path],
    market: str,
    currency: str,
    price_col: str,
    enrichment_stocks: Optional[Dict] = None,
) -> List[str]:
    if not report_path or not report_path.exists():
        return []
    en_map = enrichment_stocks or {}
    df = pd.read_csv(report_path).sort_values("score", ascending=False)
    lines = []
    for _, r in df.iterrows():
        sym = str(r.get("symbol", "")).strip()
        sec = str(r.get("sector", ""))
        score = r.get("score", "")
        rating = r.get("rating", "")
        price = r.get(price_col, "")
        trend = r.get("trend_status", "N/A")
        rsi = r.get("rsi14", "")
        sent = r.get("avg_sentiment", "")
        cat = str(r.get("top_category", "General"))
        hl = str(r.get("top_headline", "")).strip()
        if hl.lower() == "nan":
            hl = "(no fresh headline)"
        note = str(r.get("filter_note", "")).strip()
        if note.lower() == "nan":
            note = ""
        en_suffix = format_stock_enrichment_suffix(sym, en_map)
        evidence = report_evidence(r.get("news_evidence_json"))
        evidence_text = json.dumps(evidence, ensure_ascii=False) if evidence else "[]"
        lines.append(
            f"[{market}] {sym} ({sec}) | {rating} score={score}{en_suffix} | "
            f"close={currency}{price} trend={trend} rsi={rsi} sent={sent} | "
            f"cat={cat} {('note=' + note) if note else ''} | headline: {hl} | evidence={evidence_text}"
        )
    return lines


def report_evidence(raw):
    items = [x for x in parse_news_evidence(raw)
             if x.get("url") and x.get("title") and x.get("used_for_scoring")]
    return sorted(items, key=lambda x: abs(float(x.get("context_sentiment") or 0)), reverse=True)[:3]


def allowed_evidence(report_path):
    if not report_path or not report_path.exists():
        return {}
    frame = pd.read_csv(report_path)
    return {str(r.get("symbol", "")).strip().upper():
            {x["url"]: x for x in report_evidence(r.get("news_evidence_json"))}
            for _, r in frame.iterrows()}


def validate_picks(picks, allowed):
    """Keep only unique picks grounded in an article supplied for that stock."""
    accepted, seen = [], set()
    if not isinstance(picks, list):
        return []
    for pick in picks:
        if not isinstance(pick, dict):
            continue
        market = str(pick.get("market", "")).strip().upper()
        symbol = str(pick.get("symbol", "")).strip().upper()
        url = str(pick.get("url", "")).strip()
        article = allowed.get(market, {}).get(symbol, {}).get(url)
        impact = str(pick.get("impact", "")).upper()
        try:
            score = float(pick.get("score"))
        except (TypeError, ValueError):
            continue
        if not article or (market, symbol) in seen or impact not in ("BULLISH", "BEARISH", "NEUTRAL") or not math.isfinite(score):
            continue
        seen.add((market, symbol))
        accepted.append({**pick, "market": "India" if market == "INDIA" else "US",
                         "symbol": symbol, "score": max(0, min(100, round(score))),
                         "impact": impact, "url": url, "headline": article["title"],
                         "published_at": article.get("published_at"),
                         "sentiment": article.get("sentiment_label", "UNKNOWN")})
    accepted.sort(key=lambda x: x["score"], reverse=True)
    return [{**row, "rank": i} for i, row in enumerate(accepted[:10], 1)]


def call_gemini(
    api_key: str,
    target_date: dt.date,
    india_lines: List[str],
    us_lines: List[str],
    india_rules_txt: str,
    us_rules_txt: str,
    india_regime: Dict,
    us_regime: Dict,
    sector_heatmap_txt: str = "",
    watchlist_alerts_txt: str = "",
) -> List[Dict]:
    prompt = f"""You are a senior equity portfolio manager.
Date: {target_date.isoformat()}

Below are:
1) Market Regimes for India (NSE) and US (NYSE/NASDAQ)
2) Sector Heatmap & Rotation (NSE indices & US SPDR ETFs) and Holdings Watchlist Alerts
3) Our historical Phase 1 learned rules (category + sentiment -> actual historical 1D move & win rate)
4) ALL {len(india_lines)} India (NSE) stocks and ALL {len(us_lines)} US stocks with today's score, composite fundamentals/comps/earnings/dividend/tags (where available), trend, RSI, rating, and top news headline.

Your job:
- Go through the COMPLETE news list for ALL India (NSE) and ALL US stocks below—do NOT skip stocks further down the list—and evaluate every stock against ALL of our learned rules provided above.
- Ignore noisy listicles, generic "Nifty 50 Outlook" / "Share Market News" blogs, "X vs Y" comparisons, and no-news stocks.
- Use the supplied evidence URLs and publication times. Distinguish reported facts from interpretation.
- Treat mixed or negated headlines cautiously. Consider both positive and negative evidence.
- Do not invent earnings surprises, sources, price targets or rule matches. Lower conviction when evidence is weak.
- Penalize stocks with regulatory/legal/fraud risks, earnings misses, guidance cuts, downtrends (trend=DOWN), or expensive P/E vs sector peers without growth.
- Factor in sector rotation (prefer RISK-ON sectors) and flag upcoming earnings (EARNINGS_SOON) as event risk in why_it_matters.
- After evaluating every stock's complete news and matching rules, assign a final rating (STRONG BUY / BUY / HOLD / AVOID) and conviction score (0-100), then return the **Top 10 highest-conviction suggestions** across India and US (ideally ~5 India + ~5 US when strong candidates exist).

Return ONLY a valid JSON array of up to 10 objects with these exact keys:
- "rank": integer 1 to 10
- "market": "India" or "US"
- "symbol": exact ticker symbol
- "impact": "BULLISH", "BEARISH", or "NEUTRAL" (use BULLISH for Strong Buy/Buy picks, BEARISH for top Avoid warning)
- "score": integer 0-100 (your final conviction score)
- "catalyst": short label (e.g. "Earnings Beat", "Order Win", "Rule Match + Uptrend", "Regulatory Risk")
- "headline": concise summary of the stock's key news
- "why_it_matters": 1-2 sentences citing the matching learned rule, trend/RSI alignment, fundamentals/sector/earnings context, and why it makes the Top 10
- "url": exact URL from that stock's supplied evidence

=== INDIA MARKET REGIME ===
Status: {india_regime.get('status', 'N/A')} | VIX: {india_regime.get('vix')} | Note: {india_regime.get('note', '')}

=== US MARKET REGIME ===
Status: {us_regime.get('status', 'N/A')} | VIX: {us_regime.get('vix')} | Note: {us_regime.get('note', '')}

=== SECTOR HEATMAP & ROTATION ===
{sector_heatmap_txt or 'Not available.'}

=== HOLDINGS WATCHLIST ALERTS ===
{watchlist_alerts_txt or 'None.'}

=== INDIA LEARNED RULES ===
{india_rules_txt}

=== US LEARNED RULES ===
{us_rules_txt}

=== ALL INDIA STOCKS ({len(india_lines)}) ===
{chr(10).join(india_lines)}

=== ALL US STOCKS ({len(us_lines)}) ===
{chr(10).join(us_lines)}
"""
    # Dynamically pick an available generateContent model so retired names never 404
    model_name = GEMINI_MODEL
    try:
        mresp = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=20)
        if mresp.ok:
            avail = [
                m["name"].replace("models/", "")
                for m in mresp.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])
                and "gemini" in m.get("name", "").lower()
            ]
            if model_name not in avail and avail:
                preferred = [
                    "gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.5-flash-lite-lite",
                    "gemini-2.0-flash", "gemini-1.5-flash", "gemini-pro-latest",
                ]
                chosen = next((p for p in preferred if p in avail), None)
                if not chosen:
                    flash_models = sorted([a for a in avail if "flash" in a], reverse=True)
                    chosen = flash_models[0] if flash_models else avail[0]
                print(f"Model '{model_name}' not available; auto-selected '{chosen}'")
                model_name = chosen
    except Exception as exc:
        print(f"Model discovery warning: {exc}")

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    resp = post_gemini_with_retry(endpoint, body, max_retries=3, timeout=90)
    if resp is None or not resp.ok:
        print('Skipping LLM Top 10 for this run so the dashboard build still succeeds.')
        return []
    try:
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (ValueError, KeyError, IndexError, TypeError):
        print("Gemini returned no usable candidate; skipping picks.")
        return []
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else parsed.get("top_10", [])
    except (ValueError, AttributeError):
        print("Gemini returned an invalid JSON response; skipping picks.")
        return []


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM reads ALL 100 NSE + 100 US news + learned rules -> Top 10 suggestions")
    parser.add_argument("--date", default="", help="Date in YYYY-MM-DD format (default: today IST)")
    args = parser.parse_args()

    target_date = dt.date.fromisoformat(args.date) if args.date else dt.datetime.now(IST).date()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set — skipping LLM Top 10 analysis.")
        print("Add GEMINI_API_KEY in GitHub Repo Settings -> Secrets -> Actions to enable it.")
        return

    enrichment = load_enrichment_bundle(Path("docs"))
    en_stocks = enrichment.get("stock_enrichment", {}).get("stocks", {})
    heatmap_txt = format_sector_heatmap_text(Path("docs"))
    alerts_txt = format_watchlist_alerts_text(Path("docs"))

    india_report = find_report(Path("data"), target_date)
    us_report = find_report(Path("data_us"), target_date)
    india_lines = format_all_stocks(india_report, "India", "₹", "last_close_inr", en_stocks)
    us_lines = format_all_stocks(us_report, "US", "$", "last_close_usd", en_stocks)
    total_stocks = len(india_lines) + len(us_lines)

    if total_stocks == 0:
        print("No pre-market CSV reports found. Run Phase 2 first.")
        return

    india_rules = load_json(Path("data/learned_rules.json"), {})
    us_rules = load_json(Path("data_us/learned_rules.json"), {})
    india_regime = load_json(Path("data/market_regime.json"), {})
    us_regime = load_json(Path("data_us/market_regime.json"), {})

    print(f"Sending {len(india_lines)} India + {len(us_lines)} US stocks + enrichment + learned rules to {GEMINI_MODEL}...")
    top10 = call_gemini(
        api_key,
        target_date,
        india_lines,
        us_lines,
        summarize_rules(india_rules),
        summarize_rules(us_rules),
        india_regime,
        us_regime,
        sector_heatmap_txt=heatmap_txt,
        watchlist_alerts_txt=alerts_txt,
    )
    top10 = validate_picks(top10, {
        "INDIA": allowed_evidence(india_report), "US": allowed_evidence(us_report),
    })
    if not top10:
        print("No evidence-grounded picks returned; keeping the previous report.")
        return

    payload = {
        "date": target_date.isoformat(),
        "model": GEMINI_MODEL,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "scanned_headlines": total_stocks,
        "india_rules_count": len(india_rules.get("rules", [])),
        "us_rules_count": len(us_rules.get("rules", [])),
        "top10": top10[:10],
    }

    Path("data").mkdir(parents=True, exist_ok=True)
    Path("docs").mkdir(parents=True, exist_ok=True)
    out_daily = Path(f"data/llm_top10_news_{target_date.isoformat()}.json")
    out_docs = Path("docs/llm_top10_news.json")
    out_daily.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_docs.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== LLM TOP 10 SUGGESTIONS ({target_date.isoformat()}) ===")
    for item in payload["top10"]:
        print(
            f"#{item.get('rank')} [{item.get('market')}] {item.get('symbol')} "
            f"| {item.get('impact')} ({item.get('score')}) | {item.get('catalyst')}: {item.get('headline')}"
        )
    print(f"\nSaved -> {out_daily} and {out_docs}")


if __name__ == "__main__":
    main()
