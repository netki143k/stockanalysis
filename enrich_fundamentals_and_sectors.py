"""
Enrich Top India (NSE) & US stocks with 7 fundamental/sector modules using yfinance (free):
  1. 7-dimension composite score (composite_score_0_100):
       fundamentals 0.25, technical 0.20, momentum 0.15,
       analyst 0.10, sector 0.10, market 0.10, sentiment 0.10
  2. Sector heatmap & rotation (docs/sector_heatmap.json):
       10 NSE sector indices + 8 US SPDR sector ETFs -> RISK-ON / RISK-OFF / NEUTRAL
  3. Earnings & quarterly YoY results (rev_yoy_pct, profit_yoy_pct, next_earnings, earnings_within_14d)
  4. Corporate actions (dividend_yield_pct, last_dividend, last_split)
  5. Screener tags (Value, Quality, Dividend, Low-Debt, Growth, Momentum, Near-52W-High, Oversold)
  6. Sector-relative P/E comps (pe_vs_sector_pct, sector_peer_count)
  7. Holdings watchlist & alerts (my_holdings.csv -> docs/watchlist_alerts.json)

Usage:
  python enrich_fundamentals_and_sectors.py
  python enrich_fundamentals_and_sectors.py --top 30 --workers 6
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf
from stock_core.candidate_snapshot import write_candidate_snapshot

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

INDIA_SECTORS: Dict[str, List[str]] = {
    "IT": ["^CNXIT"],
    "Bank": ["^NSEBANK"],
    "Pharma": ["^CNXPHARMA"],
    "Auto": ["^CNXAUTO"],
    "FMCG": ["^CNXFMCG"],
    "Metal": ["^CNXMETAL"],
    "Realty": ["^CNXREALTY"],
    "Energy": ["^CNXENERGY"],
    "Infra": ["^CNXINFRA"],
    "Fin Service": ["NIFTY_FIN_SERVICE.NS", "^CNXFIN"],
}

US_SECTORS: Dict[str, List[str]] = {
    "Technology": ["XLK"],
    "Financials": ["XLF"],
    "Health Care": ["XLV"],
    "Energy": ["XLE"],
    "Industrials": ["XLI"],
    "Consumer Disc.": ["XLY"],
    "Consumer Staples": ["XLP"],
    "Materials": ["XLB"],
}

# Map free-form CSV sector labels onto the sector heatmap keys above
INDIA_SECTOR_MAP = {
    "information technology": "IT",
    "it": "IT",
    "financial services": "Fin Service",
    "banking": "Bank",
    "bank": "Bank",
    "healthcare": "Pharma",
    "pharma": "Pharma",
    "automobile and auto components": "Auto",
    "auto": "Auto",
    "fast moving consumer goods": "FMCG",
    "fmcg": "FMCG",
    "metals & mining": "Metal",
    "metal": "Metal",
    "realty": "Realty",
    "oil, gas & consumable fuels": "Energy",
    "power": "Energy",
    "energy": "Energy",
    "capital goods": "Infra",
    "construction": "Infra",
    "services": "Infra",
    "infrastructure": "Infra",
}

US_SECTOR_MAP = {
    "information technology": "Technology",
    "technology": "Technology",
    "communication services": "Technology",
    "financials": "Financials",
    "health care": "Health Care",
    "healthcare": "Health Care",
    "energy": "Energy",
    "utilities": "Energy",
    "industrials": "Industrials",
    "consumer discretionary": "Consumer Disc.",
    "consumer staples": "Consumer Staples",
    "materials": "Materials",
}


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


def clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _safe_float(val) -> Optional[float]:
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        return None if (f != f) else f
    except Exception:
        return None


def _pct_change(closes: pd.Series, days: int) -> Optional[float]:
    if closes is None or len(closes) <= days:
        return None
    c_now = _safe_float(closes.iloc[-1])
    c_prev = _safe_float(closes.iloc[-1 - days])
    if c_now is None or c_prev is None or c_prev == 0:
        return None
    return round((c_now / c_prev - 1.0) * 100.0, 2)


def fetch_sector_group(
    sectors: Dict[str, List[str]], benchmark_ticker: str
) -> Dict:
    bench_1w, bench_1m = 0.0, 0.0
    try:
        bh = yf.Ticker(benchmark_ticker).history(period="3mo", auto_adjust=True)
        if not bh.empty and "Close" in bh:
            bench_1w = _pct_change(bh["Close"].dropna(), 5) or 0.0
            bench_1m = _pct_change(bh["Close"].dropna(), 21) or 0.0
    except Exception:
        pass

    items: List[Dict] = []
    for name, candidates in sectors.items():
        hist = pd.DataFrame()
        used_ticker = candidates[0]
        for tk in candidates:
            try:
                h = yf.Ticker(tk).history(period="3mo", auto_adjust=True)
                if not h.empty and len(h) >= 6:
                    hist = h
                    used_ticker = tk
                    break
            except Exception:
                continue

        if hist.empty or "Close" not in hist:
            items.append({
                "sector": name,
                "ticker": used_ticker,
                "ret_1w_pct": None,
                "ret_1m_pct": None,
                "rs_1m_pct": None,
                "signal": "NEUTRAL",
            })
            continue

        closes = hist["Close"].dropna()
        r1w = _pct_change(closes, 5)
        r1m = _pct_change(closes, 21)
        rs_1m = round(r1m - bench_1m, 2) if r1m is not None else None

        if r1w is not None and r1m is not None:
            if r1m >= 1.5 and r1w >= 0:
                sig = "RISK-ON"
            elif r1m <= -1.5 and r1w <= 0:
                sig = "RISK-OFF"
            else:
                sig = "NEUTRAL"
        else:
            sig = "NEUTRAL"

        items.append({
            "sector": name,
            "ticker": used_ticker,
            "ret_1w_pct": r1w,
            "ret_1m_pct": r1m,
            "rs_1m_pct": rs_1m,
            "signal": sig,
        })

    items.sort(key=lambda x: (x["ret_1m_pct"] if x["ret_1m_pct"] is not None else -999.0), reverse=True)
    return {
        "benchmark": benchmark_ticker,
        "bench_1w_pct": round(bench_1w, 2),
        "bench_1m_pct": round(bench_1m, 2),
        "sectors": items,
    }


def _map_sector_key(raw_sector: str, market: str) -> Optional[str]:
    key = (raw_sector or "").strip().lower()
    mapping = INDIA_SECTOR_MAP if market == "India" else US_SECTOR_MAP
    if key in mapping:
        return mapping[key]
    for k, v in mapping.items():
        if k in key:
            return v
    return None


def _extract_earnings_yoy(ticker_obj: yf.Ticker, info: Dict, today: dt.date) -> Dict:
    rev_yoy = _safe_float(info.get("revenueGrowth"))
    profit_yoy = _safe_float(info.get("earningsGrowth"))
    rev_yoy_pct = round(rev_yoy * 100.0, 1) if rev_yoy is not None else None
    profit_yoy_pct = round(profit_yoy * 100.0, 1) if profit_yoy is not None else None

    next_earnings_str: Optional[str] = None
    within_14d = False
    try:
        cal = ticker_obj.calendar
        ed_candidates = []
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, list):
                ed_candidates.extend(ed)
            elif ed is not None:
                ed_candidates.append(ed)
        elif isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            ed_candidates.extend(cal.loc["Earnings Date"].tolist())

        for c in ed_candidates:
            if hasattr(c, "date"):
                d = c.date()
            elif isinstance(c, dt.date):
                d = c
            else:
                try:
                    d = dt.date.fromisoformat(str(c)[:10])
                except Exception:
                    continue
            if d >= today:
                next_earnings_str = d.isoformat()
                within_14d = (d - today).days <= 14
                break
    except Exception:
        pass

    return {
        "rev_yoy_pct": rev_yoy_pct,
        "profit_yoy_pct": profit_yoy_pct,
        "next_earnings": next_earnings_str,
        "earnings_within_14d": within_14d,
    }


def _extract_corp_actions(ticker_obj: yf.Ticker, info: Dict) -> Dict:
    dy_raw = _safe_float(info.get("dividendYield"))
    div_yield_pct: Optional[float] = None
    if dy_raw is not None:
        # yfinance returns dividendYield as decimal (0.025) or percentage (2.5) depending on version
        div_yield_pct = round(dy_raw * 100.0, 2) if dy_raw < 0.25 else round(dy_raw, 2)

    last_div: Optional[str] = None
    last_split: Optional[str] = None
    try:
        divs = ticker_obj.dividends
        if divs is not None and len(divs) > 0:
            last_dt = divs.index[-1]
            last_val = _safe_float(divs.iloc[-1])
            if last_val is not None:
                last_div = f"{last_val:.2f} ({str(last_dt)[:10]})"
    except Exception:
        pass
    try:
        splits = ticker_obj.splits
        if splits is not None and len(splits) > 0:
            last_dt = splits.index[-1]
            last_val = _safe_float(splits.iloc[-1])
            if last_val is not None:
                last_split = f"{last_val:g}:1 ({str(last_dt)[:10]})"
    except Exception:
        pass

    return {
        "dividend_yield_pct": div_yield_pct,
        "last_dividend": last_div,
        "last_split": last_split,
    }


def _compute_screener_tags(rec: Dict, rsi14: Optional[float]) -> List[str]:
    tags: List[str] = []
    pe = rec.get("pe")
    pb = rec.get("pb")
    roe = rec.get("roe_pct")
    de = rec.get("debt_to_equity")
    dy = rec.get("dividend_yield_pct")
    rev_g = rec.get("rev_yoy_pct")
    prof_g = rec.get("profit_yoy_pct")
    r1m = rec.get("ret_1m_pct")
    r3m = rec.get("ret_3m_pct")
    pct_52w = rec.get("pct_from_52w_high")

    if (pe is not None and 0 < pe <= 18) or (pb is not None and 0 < pb <= 2.5):
        tags.append("Value")
    if roe is not None and roe >= 15:
        tags.append("Quality")
    if dy is not None and dy >= 1.5:
        tags.append("Dividend")
    if de is not None and de <= 50:
        tags.append("Low-Debt")
    if (rev_g is not None and rev_g >= 12) or (prof_g is not None and prof_g >= 15):
        tags.append("Growth")
    if (r1m is not None and r1m >= 5) or (r3m is not None and r3m >= 10):
        tags.append("Momentum")
    if pct_52w is not None and pct_52w >= -5.0:
        tags.append("Near-52W-High")
    if rsi14 is not None and rsi14 <= 35:
        tags.append("Oversold")
    return tags


def _compute_composite_score(
    rec: Dict,
    row: Dict,
    sector_sig: str,
    regime_status: str,
) -> float:
    # 1. Fundamentals (0.25)
    f_score = 50.0
    pe = rec.get("pe")
    roe = rec.get("roe_pct")
    de = rec.get("debt_to_equity")
    rev_g = rec.get("rev_yoy_pct")
    prof_g = rec.get("profit_yoy_pct")
    if pe is not None and pe > 0:
        f_score += 12 if pe <= 18 else (5 if pe <= 28 else (-8 if pe > 45 else 0))
    if roe is not None:
        f_score += 12 if roe >= 18 else (6 if roe >= 12 else (-8 if roe < 5 else 0))
    if de is not None:
        f_score += 8 if de <= 50 else (-10 if de >= 150 else 0)
    if rev_g is not None:
        f_score += 10 if rev_g >= 15 else (5 if rev_g >= 5 else (-6 if rev_g < 0 else 0))
    if prof_g is not None:
        f_score += 8 if prof_g >= 15 else (-6 if prof_g < 0 else 0)
    f_score = clamp(f_score)

    # 2. Technical (0.20)
    t_score = 50.0
    trend = str(row.get("trend_status", "N/A")).upper()
    rsi = _safe_float(row.get("rsi14"))
    if trend == "UP":
        t_score += 22
    elif trend == "DOWN":
        t_score -= 22
    if rsi is not None:
        if 45 <= rsi <= 68:
            t_score += 15
        elif rsi < 35:
            t_score += 8  # oversold bounce potential
        elif rsi > 78:
            t_score -= 12
    t_score = clamp(t_score)

    # 3. Momentum (0.15)
    m_score = 50.0
    r1m = rec.get("ret_1m_pct")
    r3m = rec.get("ret_3m_pct")
    pct_52w = rec.get("pct_from_52w_high")
    if r1m is not None:
        m_score += clamp(r1m * 2.0, -20, 20)
    if r3m is not None:
        m_score += clamp(r3m * 0.8, -15, 15)
    if pct_52w is not None and pct_52w >= -5:
        m_score += 10
    m_score = clamp(m_score)

    # 4. Analyst (0.10)
    a_score = 50.0
    upside = rec.get("analyst_upside_pct")
    if upside is not None:
        a_score = clamp(50.0 + upside * 1.5, 10, 95)

    # 5. Sector (0.10)
    s_map = {"RISK-ON": 78.0, "NEUTRAL": 50.0, "RISK-OFF": 25.0}
    s_score = s_map.get(sector_sig, 50.0)

    # 6. Market Regime (0.10)
    r_map = {"RISK-ON": 78.0, "NEUTRAL": 50.0, "RISK-OFF": 28.0}
    mkt_score = r_map.get(regime_status, 50.0)

    # 7. Sentiment (0.10)
    sent = _safe_float(row.get("avg_sentiment")) or 0.0
    sent_score = clamp(50.0 + sent * 50.0, 5, 95)

    comp = (
        0.25 * f_score
        + 0.20 * t_score
        + 0.15 * m_score
        + 0.10 * a_score
        + 0.10 * s_score
        + 0.10 * mkt_score
        + 0.10 * sent_score
    )
    return round(comp, 1)


def enrich_single_stock(
    symbol: str,
    market: str,
    row: Dict,
    sector_sig_lookup: Dict[str, str],
    regime_status: str,
    today: dt.date,
) -> Tuple[str, Dict]:
    rec: Dict = {
        "symbol": symbol,
        "market": market,
        "sector": str(row.get("sector", "Unknown")),
        "pe": None,
        "pb": None,
        "roe_pct": None,
        "debt_to_equity": None,
        "market_cap": None,
        "analyst_upside_pct": None,
        "ret_1m_pct": None,
        "ret_3m_pct": None,
        "pct_from_52w_high": None,
        "rev_yoy_pct": None,
        "profit_yoy_pct": None,
        "next_earnings": None,
        "earnings_within_14d": False,
        "dividend_yield_pct": None,
        "last_dividend": None,
        "last_split": None,
        "pe_vs_sector_pct": None,
        "sector_peer_count": 0,
        "screener_tags": [],
        "composite_score_0_100": None,
    }
    try:
        t = yf.Ticker(symbol)
        info = t.info or {}

        pe = _safe_float(info.get("trailingPE")) or _safe_float(info.get("forwardPE"))
        pb = _safe_float(info.get("priceToBook"))
        roe = _safe_float(info.get("returnOnEquity"))
        de = _safe_float(info.get("debtToEquity"))
        mcap = _safe_float(info.get("marketCap"))
        target_mean = _safe_float(info.get("targetMeanPrice"))
        cur_price = _safe_float(info.get("currentPrice")) or _safe_float(info.get("regularMarketPrice"))

        rec["pe"] = round(pe, 2) if pe is not None and pe > 0 else None
        rec["pb"] = round(pb, 2) if pb is not None and pb > 0 else None
        rec["roe_pct"] = round(roe * 100.0, 1) if roe is not None else None
        rec["debt_to_equity"] = round(de, 1) if de is not None else None
        rec["market_cap"] = round(mcap, 0) if mcap is not None else None
        if target_mean is not None and cur_price is not None and cur_price > 0:
            rec["analyst_upside_pct"] = round((target_mean / cur_price - 1.0) * 100.0, 1)

        hist = t.history(period="1y", auto_adjust=True)
        if not hist.empty and "Close" in hist:
            closes = hist["Close"].dropna()
            rec["ret_1m_pct"] = _pct_change(closes, 21)
            rec["ret_3m_pct"] = _pct_change(closes, 63)
            hi52 = _safe_float(closes.max())
            cnow = _safe_float(closes.iloc[-1])
            if hi52 and cnow and hi52 > 0:
                rec["pct_from_52w_high"] = round((cnow / hi52 - 1.0) * 100.0, 1)

        rec.update(_extract_earnings_yoy(t, info, today))
        rec.update(_extract_corp_actions(t, info))
    except Exception as exc:
        rec["error"] = str(exc)[:120]

    rec["screener_tags"] = _compute_screener_tags(rec, _safe_float(row.get("rsi14")))
    sec_key = _map_sector_key(rec["sector"], market)
    sec_sig = sector_sig_lookup.get(sec_key or "", "NEUTRAL")
    rec["composite_score_0_100"] = _compute_composite_score(rec, row, sec_sig, regime_status)
    return symbol, rec


def apply_sector_relative_pe(enriched: Dict[str, Dict], market: str) -> None:
    by_sector: Dict[str, List[float]] = {}
    for rec in enriched.values():
        if rec.get("market") != market:
            continue
        pe = rec.get("pe")
        if pe is not None and 0 < pe < 200:
            sec = rec.get("sector") or "Unknown"
            by_sector.setdefault(sec, []).append(pe)

    for rec in enriched.values():
        if rec.get("market") != market:
            continue
        sec = rec.get("sector") or "Unknown"
        peers = by_sector.get(sec, [])
        rec["sector_peer_count"] = len(peers)
        pe = rec.get("pe")
        if pe is not None and len(peers) >= 2:
            med = statistics.median(peers)
            if med > 0:
                rec["pe_vs_sector_pct"] = round((pe / med - 1.0) * 100.0, 1)


def load_holdings_symbols() -> Dict[str, Dict]:
    hp = Path("my_holdings.csv")
    if not hp.exists():
        return {}
    try:
        df = pd.read_csv(hp)
    except Exception:
        return {}
    out: Dict[str, Dict] = {}
    for _, r in df.iterrows():
        sym = str(r.get("symbol", "")).strip().upper()
        if not sym or sym == "NAN":
            continue
        out[sym] = {
            "symbol": sym,
            "market": str(r.get("market", "NSE")).strip(),
            "avg_buy_price": _safe_float(r.get("avg_buy_price")),
            "qty": _safe_float(r.get("qty")),
        }
    return out


def build_watchlist_alerts(
    holdings: Dict[str, Dict],
    report_rows: Dict[str, Dict],
    enriched: Dict[str, Dict],
) -> Dict:
    alerts: List[Dict] = []
    for sym, h in holdings.items():
        row = report_rows.get(sym, {})
        en = enriched.get(sym, {})
        flags: List[str] = []
        rating = str(row.get("rating", "N/A")).upper()
        sent = _safe_float(row.get("avg_sentiment")) or 0.0
        if rating == "AVOID":
            flags.append("Rating AVOID")
        if abs(sent) >= 0.4:
            flags.append("High news sentiment move")
        if en.get("earnings_within_14d"):
            flags.append(f"Earnings soon ({en.get('next_earnings')})")
        if en.get("pe_vs_sector_pct") is not None and en["pe_vs_sector_pct"] <= -20:
            flags.append(f"Discount P/E ({en['pe_vs_sector_pct']:+.1f}% vs sector)")
        if en.get("last_dividend"):
            flags.append(f"Div: {en['last_dividend']}")

        alerts.append({
            "symbol": sym,
            "market": h["market"],
            "rating": rating,
            "composite_score_0_100": en.get("composite_score_0_100"),
            "next_earnings": en.get("next_earnings"),
            "earnings_within_14d": en.get("earnings_within_14d", False),
            "dividend_yield_pct": en.get("dividend_yield_pct"),
            "screener_tags": en.get("screener_tags", []),
            "flags": flags,
        })
    return {
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "alerts": alerts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich Top India & US stocks with fundamentals, sectors & alerts")
    parser.add_argument("--top", type=int, default=30, help="Top N stocks per market to enrich (default: 30)")
    parser.add_argument("--workers", type=int, default=6, help="Thread workers (default: 6)")
    args = parser.parse_args()

    today = dt.datetime.now(IST).date()
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    print("Fetching India (10 NSE indices) & US (8 SPDR ETFs) sector heatmaps...")
    india_heatmap = fetch_sector_group(INDIA_SECTORS, "^NSEI")
    us_heatmap = fetch_sector_group(US_SECTORS, "^GSPC")
    heatmap_payload = {
        "date": today.isoformat(),
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "india": india_heatmap,
        "us": us_heatmap,
    }
    (docs_dir / "sector_heatmap.json").write_text(json.dumps(heatmap_payload, indent=2), encoding="utf-8")

    india_sec_sigs = {s["sector"]: s["signal"] for s in india_heatmap["sectors"]}
    us_sec_sigs = {s["sector"]: s["signal"] for s in us_heatmap["sectors"]}

    india_regime = load_json_safe(Path("data/market_regime.json"), {}).get("status", "NEUTRAL")
    us_regime = load_json_safe(Path("data_us/market_regime.json"), {}).get("status", "NEUTRAL")

    holdings = load_holdings_symbols()
    tasks: List[Tuple[str, str, Dict, Dict[str, str], str]] = []
    report_rows_by_sym: Dict[str, Dict] = {}
    report_dates = {}

    for mkt, folder, sigs, reg in [
        ("India", Path("data"), india_sec_sigs, india_regime),
        ("US", Path("data_us"), us_sec_sigs, us_regime),
    ]:
        rpt = find_latest_report(folder)
        if not rpt or not rpt.exists():
            continue
        report_dates[mkt.lower()] = rpt.stem.removeprefix("premarket_report_")
        df = pd.read_csv(rpt)
        if "score" in df.columns:
            df = df.sort_values("score", ascending=False)
        selected = set(df.head(args.top)["symbol"].astype(str).str.strip().str.upper().tolist())
        selected.update(holdings.keys())
        for _, r in df.iterrows():
            sym = str(r.get("symbol", "")).strip()
            if not sym:
                continue
            rdict = r.to_dict()
            report_rows_by_sym[sym.upper()] = rdict
            if sym.upper() in selected:
                tasks.append((sym, mkt, rdict, sigs, reg))

    if not tasks:
        raise RuntimeError("No scoring reports available for candidate enrichment.")
    print(f"Enriching {len(tasks)} stocks across India & US (top {args.top}/market + holdings)...")
    enriched: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(enrich_single_stock, sym, mkt, rdict, sigs, reg, today)
            for sym, mkt, rdict, sigs, reg in tasks
        ]
        for fut in as_completed(futs):
            sym, rec = fut.result()
            enriched[sym.upper()] = rec

    apply_sector_relative_pe(enriched, "India")
    apply_sector_relative_pe(enriched, "US")

    enrichment_payload = {
        "date": today.isoformat(),
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "count": len(enriched),
        "stocks": enriched,
    }
    (docs_dir / "stock_enrichment.json").write_text(json.dumps(enrichment_payload, indent=2), encoding="utf-8")
    write_candidate_snapshot(docs_dir, enrichment_payload, report_dates)

    alerts_payload = build_watchlist_alerts(holdings, report_rows_by_sym, enriched)
    (docs_dir / "watchlist_alerts.json").write_text(json.dumps(alerts_payload, indent=2), encoding="utf-8")

    print(
        f"Saved docs/sector_heatmap.json, docs/stock_enrichment.json ({len(enriched)} stocks), "
        f"docs/watchlist_alerts.json ({len(alerts_payload['alerts'])} holdings)"
    )


if __name__ == "__main__":
    main()
