"""
Build 1,000+ stock Phase 1 training universes for both India (NSE) and US (NYSE/NASDAQ).

Outputs:
  - data/nse_universe_1000plus.csv   (from local data/EQUITY_L.csv or NSE Archives)
  - data_us/us_universe_1000plus.csv (S&P 500 + S&P MidCap 400 + S&P SmallCap 600 via Wikipedia)
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def build_india_1000plus(target: int = 1100) -> List[Dict[str, str]]:
    eq_path = Path("data/EQUITY_L.csv")
    df = None
    if eq_path.exists():
        df = pd.read_csv(eq_path)
    else:
        url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            eq_path.parent.mkdir(parents=True, exist_ok=True)
            eq_path.write_text(resp.text, encoding="utf-8")
        except Exception as exc:
            print(f"[India] EQUITY_L download warning: {exc}")

    if df is not None:
        df.columns = [c.strip() for c in df.columns]
        if "SERIES" in df.columns:
            df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
        rows = []
        for _, r in df.head(target).iterrows():
            sym = str(r.get("SYMBOL", "")).strip()
            name = str(r.get("NAME OF COMPANY", sym)).strip()
            if sym and sym != "nan":
                rows.append({
                    "symbol": sym if sym.endswith(".NS") else f"{sym}.NS",
                    "company_name": name,
                    "sector": "NSE EQ",
                })
        print(f"[India] Prepared {len(rows)} NSE stocks for Phase 1 training.")
        return rows

    fallback = Path("nse_top_1000.csv")
    if fallback.exists():
        fdf = pd.read_csv(fallback)
        print(f"[India] Using existing nse_top_1000.csv ({len(fdf)} stocks).")
        return fdf[["symbol", "company_name", "sector"]].to_dict(orient="records")
    return []


def _parse_wiki_sp_table(url: str, default_sector: str) -> List[Dict[str, str]]:
    rows = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        if not tables:
            return rows
        tbl = tables[0]
        sym_col = next((c for c in tbl.columns if "symbol" in str(c).lower() or "ticker" in str(c).lower()), None)
        name_col = next((c for c in tbl.columns if "security" in str(c).lower() or "company" in str(c).lower()), None)
        sec_col = next((c for c in tbl.columns if "gics sector" in str(c).lower() or "sector" in str(c).lower()), None)
        if not sym_col:
            return rows
        for _, r in tbl.iterrows():
            sym = str(r[sym_col]).strip().replace(".", "-")
            if not sym or sym.lower() == "nan":
                continue
            name = str(r[name_col]).strip() if name_col else sym
            sec = str(r[sec_col]).strip() if sec_col else default_sector
            rows.append({"symbol": sym, "company_name": name, "sector": sec})
    except Exception as exc:
        print(f"[US] Warning fetching {url}: {exc}")
    return rows


def build_us_1000plus() -> List[Dict[str, str]]:
    sources = [
        ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "S&P 500"),
        ("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", "S&P 400"),
        ("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", "S&P 600"),
    ]
    seen = set()
    combined: List[Dict[str, str]] = []
    for url, label in sources:
        batch = _parse_wiki_sp_table(url, label)
        print(f"[US] {label}: fetched {len(batch)} tickers")
        for r in batch:
            if r["symbol"] not in seen:
                seen.add(r["symbol"])
                combined.append(r)
    print(f"[US] Prepared {len(combined)} unique US stocks for Phase 1 training.")
    return combined


def main() -> None:
    Path("data").mkdir(parents=True, exist_ok=True)
    Path("data_us").mkdir(parents=True, exist_ok=True)

    india = build_india_1000plus(1100)
    if india:
        pd.DataFrame(india).to_csv("data/nse_universe_1000plus.csv", index=False)
        print(f"Saved data/nse_universe_1000plus.csv ({len(india)} rows)")

    us = build_us_1000plus()
    if us:
        pd.DataFrame(us).to_csv("data_us/us_universe_1000plus.csv", index=False)
        print(f"Saved data_us/us_universe_1000plus.csv ({len(us)} rows)")


if __name__ == "__main__":
    main()
