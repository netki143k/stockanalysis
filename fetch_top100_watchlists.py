"""
Fetch live Top 100 India (Nifty 100 / NSE) and Top 100 US (S&P 500) watchlists daily
from free public internet sources, with safe fallbacks.

Outputs:
  - data/watchlist_top100.csv
  - data_us/watchlist_top100.csv
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import List, Dict

import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def fetch_india_top100(limit: int = 100) -> List[Dict[str, str]]:
    """Primary: NSE official Nifty 100 CSV. Fallback: local watchlist_sample.csv."""
    url = "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        rows = []
        for _, r in df.head(limit).iterrows():
            sym = str(r.get("Symbol", "")).strip()
            name = str(r.get("Company Name", sym)).strip()
            sector = str(r.get("Industry", "Unknown")).strip()
            if sym:
                rows.append({
                    "symbol": sym if sym.endswith(".NS") else f"{sym}.NS",
                    "company_name": name,
                    "sector": sector,
                })
        if len(rows) >= 50:
            print(f"[India] Fetched {len(rows)} Nifty 100 stocks from NSE Archives.")
            return rows[:limit]
    except Exception as exc:
        print(f"[India] NSE Nifty 100 fetch warning: {exc}")

    # Fallback: Wikipedia Nifty 50/100 or local sample
    try:
        wiki_url = "https://en.wikipedia.org/wiki/NIFTY_50"
        resp = requests.get(wiki_url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).lower() for c in tbl.columns]
            if any("symbol" in c for c in cols) and any("company" in c for c in cols):
                sym_col = next(c for c in tbl.columns if "symbol" in str(c).lower())
                name_col = next(c for c in tbl.columns if "company" in str(c).lower())
                sec_col = next((c for c in tbl.columns if "sector" in str(c).lower()), None)
                rows = []
                for _, r in tbl.head(limit).iterrows():
                    sym = str(r[sym_col]).strip()
                    if sym and sym != "nan":
                        rows.append({
                            "symbol": sym if sym.endswith(".NS") else f"{sym}.NS",
                            "company_name": str(r[name_col]).strip(),
                            "sector": str(r[sec_col]).strip() if sec_col else "Unknown",
                        })
                if rows:
                    print(f"[India] Fetched {len(rows)} stocks from Wikipedia Nifty 50 fallback.")
                    return rows[:limit]
    except Exception as exc:
        print(f"[India] Wikipedia fallback warning: {exc}")

    fallback = Path("watchlist_sample.csv")
    if fallback.exists():
        df = pd.read_csv(fallback)
        print(f"[India] Using local fallback ({len(df)} stocks).")
        return df[["symbol", "company_name", "sector"]].to_dict(orient="records")
    return []


def fetch_us_top100(limit: int = 100) -> List[Dict[str, str]]:
    """
    Primary: Slickcharts S&P 500 (ordered by market-cap weight) + Wikipedia names/sectors.
    Fallback: Wikipedia S&P 500 table, then local us_watchlist_sample.csv.
    """
    sector_map: Dict[str, str] = {}
    name_map: Dict[str, str] = {}
    wiki_rows: List[Dict[str, str]] = []

    try:
        wiki_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        resp = requests.get(wiki_url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        sp = tables[0]
        for _, r in sp.iterrows():
            sym = str(r.get("Symbol", "")).strip().replace(".", "-")
            name = str(r.get("Security", sym)).strip()
            sector = str(r.get("GICS Sector", "Unknown")).strip()
            if sym:
                sector_map[sym] = sector
                name_map[sym] = name
                wiki_rows.append({"symbol": sym, "company_name": name, "sector": sector})
    except Exception as exc:
        print(f"[US] Wikipedia S&P 500 fetch warning: {exc}")

    # Prefer Slickcharts order so we truly pick the top 100 by index weight / market cap
    try:
        sc_url = "https://www.slickcharts.com/sp500"
        resp = requests.get(sc_url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        if tables:
            sc = tables[0]
            rows = []
            for _, r in sc.head(limit).iterrows():
                sym = re.sub(r"\s+", "", str(r.get("Symbol", ""))).replace(".", "-")
                raw_name = str(r.get("Company", name_map.get(sym, sym))).strip()
                if sym and sym != "nan":
                    rows.append({
                        "symbol": sym,
                        "company_name": name_map.get(sym, raw_name),
                        "sector": sector_map.get(sym, "S&P 500"),
                    })
            if len(rows) >= 50:
                print(f"[US] Fetched Top {len(rows)} S&P 500 stocks by weight from Slickcharts.")
                return rows[:limit]
    except Exception as exc:
        print(f"[US] Slickcharts weight order warning: {exc}")

    if wiki_rows:
        print(f"[US] Using Wikipedia S&P 500 list (first {min(limit, len(wiki_rows))} stocks).")
        return wiki_rows[:limit]

    fallback = Path("us_watchlist_sample.csv")
    if fallback.exists():
        df = pd.read_csv(fallback)
        print(f"[US] Using local fallback ({len(df)} stocks).")
        return df[["symbol", "company_name", "sector"]].to_dict(orient="records")
    return []


def main() -> None:
    india_rows = fetch_india_top100(100)
    us_rows = fetch_us_top100(100)

    Path("data").mkdir(parents=True, exist_ok=True)
    Path("data_us").mkdir(parents=True, exist_ok=True)

    if india_rows:
        pd.DataFrame(india_rows).to_csv("data/watchlist_top100.csv", index=False)
        print(f"Saved data/watchlist_top100.csv ({len(india_rows)} stocks)")
    if us_rows:
        pd.DataFrame(us_rows).to_csv("data_us/watchlist_top100.csv", index=False)
        print(f"Saved data_us/watchlist_top100.csv ({len(us_rows)} stocks)")


if __name__ == "__main__":
    main()
