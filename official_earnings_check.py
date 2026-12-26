"""
Official Earnings Filings Cross-Check (Zero API Keys Required)

Verifies recent official earnings/results filings beyond RSS blogs:
  - US:    SEC EDGAR (company_tickers.json + data.sec.gov/submissions/CIK*.json)
           Checks latest 10-Q / 10-K / 8-K (Item 2.02 results) filing date.
  - India: NSE Corporate Announcements API (best-effort with safe fallback).

Outputs:
  - docs/official_earnings.json

Usage:
  python official_earnings_check.py
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

SEC_UA = os.getenv("SEC_USER_AGENT", "StockAnalysisPersonal/1.0 (personal-research@example.com)")
RECENT_DAYS = 14


def _read_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_candidate_symbols(docs: Path) -> Dict[str, List[str]]:
    """Read India & US candidate symbols from canonical enriched_candidates.json (or stock_enrichment.json)."""
    data = _read_json(docs / "enriched_candidates.json")
    if not data:
        data = _read_json(docs / "stock_enrichment.json")
    ind: List[str] = []
    us: List[str] = []
    if isinstance(data, dict) and ("india" in data or "us" in data):
        ind = [str(x.get("symbol", "")).strip() for x in (data.get("india") or []) if isinstance(x, dict) and x.get("symbol")]
        us = [str(x.get("symbol", "")).strip() for x in (data.get("us") or []) if isinstance(x, dict) and x.get("symbol")]
    elif isinstance(data, dict):
        for k, v in data.items():
            sym = str(v.get("symbol", k) if isinstance(v, dict) else k).strip()
            if sym.upper().endswith((".NS", ".BO")):
                ind.append(sym)
            elif sym and sym != "updated_utc":
                us.append(sym)
    # Cap to top 25 per market so workflow stays fast & polite
    return {"india": list(dict.fromkeys(ind))[:25], "us": list(dict.fromkeys(us))[:25]}


def _fetch_sec_cik_map() -> Dict[str, str]:
    try:
        r = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers={"User-Agent": SEC_UA},
            timeout=15,
        )
        if r.status_code != 200:
            return {}
        raw = r.json()
        out = {}
        for item in raw.values():
            tk = str(item.get("ticker", "")).upper().strip()
            cik = str(item.get("cik_str", "")).zfill(10)
            if tk and cik:
                out[tk] = cik
        return out
    except Exception:
        return {}


def _check_us_sec(symbols: List[str]) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    if not symbols:
        return results
    cik_map = _fetch_sec_cik_map()
    today = dt.date.today()

    for sym in symbols:
        clean = sym.upper().replace(".", "-")
        cik = cik_map.get(clean) or cik_map.get(sym.upper())
        if not cik:
            continue
        try:
            url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            r = requests.get(url, headers={"User-Agent": SEC_UA}, timeout=12)
            time.sleep(0.15)  # Polite SEC rate limit (<10 req/sec)
            if r.status_code != 200:
                continue
            recent = (r.json().get("filings") or {}).get("recent") or {}
            forms = recent.get("form") or []
            dates = recent.get("filingDate") or []
            items_col = recent.get("items") or []

            latest_date = None
            latest_form = None
            for idx, form in enumerate(forms[:80]):
                f_up = str(form).upper()
                f_date = str(dates[idx]) if idx < len(dates) else ""
                f_items = items_col[idx] if idx < len(items_col) else []
                is_earn_8k = f_up == "8-K" and ("2.02" in str(f_items))
                if f_up in ("10-Q", "10-K") or is_earn_8k:
                    latest_date = f_date
                    latest_form = "8-K (2.02)" if is_earn_8k else f_up
                    break

            if latest_date:
                days_ago = (today - dt.date.fromisoformat(latest_date[:10])).days
                results[sym] = {
                    "source": "SEC_EDGAR",
                    "form": latest_form,
                    "filing_date": latest_date[:10],
                    "days_ago": days_ago,
                    "verified_recent": 0 <= days_ago <= RECENT_DAYS,
                }
        except Exception:
            continue
    return results


def _check_india_nse(symbols: List[str]) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    if not symbols:
        return results
    today = dt.date.today()
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://www.nseindia.com/",
        }
    )
    try:
        sess.get("https://www.nseindia.com/", timeout=10)
    except Exception:
        return results

    keywords = ("financial result", "quarterly result", "audited", "unaudited", "outcome of board meeting")
    for sym in symbols:
        clean = sym.upper().replace(".NS", "").replace(".BO", "").strip()
        try:
            url = f"https://www.nseindia.com/api/corporate-announcements?index=equities&symbol={clean}"
            r = sess.get(url, timeout=10)
            time.sleep(0.25)
            if r.status_code != 200:
                continue
            rows = r.json()
            if not isinstance(rows, list):
                continue
            for item in rows[:25]:
                desc = f"{item.get('desc','')} {item.get('attchmntText','')}".lower()
                if any(k in desc for k in keywords):
                    raw_dt = str(item.get("an_dt") or item.get("sort_date") or "")[:11]
                    parsed = None
                    for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
                        try:
                            parsed = dt.datetime.strptime(raw_dt.strip(), fmt).date()
                            break
                        except Exception:
                            pass
                    if parsed:
                        days_ago = (today - parsed).days
                        results[sym] = {
                            "source": "NSE_FILINGS",
                            "form": str(item.get("desc") or "Financial Results")[:60],
                            "filing_date": parsed.isoformat(),
                            "days_ago": days_ago,
                            "verified_recent": 0 <= days_ago <= RECENT_DAYS,
                        }
                        break
        except Exception:
            continue
    return results


def main() -> None:
    docs = Path("docs")
    docs.mkdir(parents=True, exist_ok=True)
    cands = _load_candidate_symbols(docs)

    us_res = _check_us_sec(cands["us"])
    in_res = _check_india_nse(cands["india"])

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "updated_utc": now_utc,
        "recent_window_days": RECENT_DAYS,
        "india": in_res,
        "us": us_res,
    }
    out = docs / "official_earnings.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    in_rec = sum(1 for v in in_res.values() if v.get("verified_recent"))
    us_rec = sum(1 for v in us_res.values() if v.get("verified_recent"))
    print(
        f"Saved {out} — India checked: {len(in_res)} (recent: {in_rec}), "
        f"US SEC checked: {len(us_res)} (recent: {us_rec})"
    )


if __name__ == "__main__":
    main()
