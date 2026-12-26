"""
Shared Genuine-News Trust Filter for Phase 1 & Phase 2 (India + US)

Filters out generic blogs, listicles, clickbait, rumors, sponsored posts, and
unrelated market-wrap articles before they enter rule learning or daily scoring.

Usage in Phase 1 / Phase 2:
    from news_trust_filter import is_genuine_news, filter_news_df
    ok, score, reason = is_genuine_news(headline, source=src, url=url, symbol="TITAN.NS", company_name="Titan")
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import pandas as pd

# Trusted domains (India + US major wires, financial press, exchanges & official newswires)
TRUSTED_DOMAINS: Set[str] = {
    # Global wires & official filings
    "reuters.com",
    "bloomberg.com",
    "apnews.com",
    "ft.com",
    "wsj.com",
    "sec.gov",
    "nseindia.com",
    "bseindia.com",
    "prnewswire.com",
    "businesswire.com",
    "globenewswire.com",
    # India financial press
    "economictimes.indiatimes.com",
    "livemint.com",
    "moneycontrol.com",
    "business-standard.com",
    "financialexpress.com",
    "cnbctv18.com",
    "ndtvprofit.com",
    "thehindubusinessline.com",
    "zeebiz.com",
    # US financial press
    "cnbc.com",
    "marketwatch.com",
    "barrons.com",
    "finance.yahoo.com",
    "investors.com",
    "seekingalpha.com",
}

TRUSTED_SOURCE_NAMES: Set[str] = {
    "reuters",
    "bloomberg",
    "associated press",
    "financial times",
    "wall street journal",
    "wsj",
    "cnbc",
    "cnbc-tv18",
    "cnbctv18",
    "economic times",
    "the economic times",
    "mint",
    "livemint",
    "moneycontrol",
    "business standard",
    "financial express",
    "ndtv profit",
    "businessline",
    "the hindu businessline",
    "marketwatch",
    "barron's",
    "barrons",
    "yahoo finance",
    "pr newswire",
    "business wire",
    "globenewswire",
    "sec",
    "nse",
    "bse",
    "pti",
    "press trust of india",
}

# Phrases typical of fake news, unverified rumors, clickbait, sponsored promos, or generic listicles
FAKE_OR_NOISE_PATTERNS: List[str] = [
    r"\bunverified\b",
    r"\brumou?r(?:s|ed)?\b",
    r"\bwhatsapp\b",
    r"\btelegram\b",
    r"\bpaid content\b",
    r"\bsponsored\b",
    r"\badvertorial\b",
    r"\bjackpot\b",
    r"\bmultibagger\b",
    r"\bhot tip\b",
    r"\bguaranteed return\b",
    r"\bget rich\b",
    r"\bpump and dump\b",
    r"\bnifty 50 outlook\b",
    r"\bsensex outlook\b",
    r"\bshare market news\b",
    r"\bstock market live updates\b",
    r"\bmarket wrap\b",
    r"\bstocks to buy today\b",
    r"\btop \d+ stocks to buy\b",
    r"\bstocks to watch today\b",
    r"\bprice prediction\b",
    r"\bliquide blog\b",
    r"\b24/7 wall st\b",
]

# Weak/SEO-heavy domains to exclude by default (can extend via data/blocked_sources.json)
BLOCKED_DOMAINS: Set[str] = {
    "liquide.life",
    "blogspot.com",
    "medium.com",
    "substack.com",
    "wordpress.com",
    "quora.com",
    "reddit.com",
}


def _load_extra_phrases(paths: List[Path]) -> List[str]:
    out: List[str] = []
    for p in paths:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    out.extend(str(x).strip().lower() for x in data if str(x).strip())
            except Exception:
                pass
    return out


def _domain_of(url: str) -> str:
    if not url:
        return ""
    try:
        host = urlparse(str(url)).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _is_trusted_source(source: str, url: str) -> bool:
    dom = _domain_of(url)
    if dom:
        if any(dom == b or dom.endswith("." + b) for b in BLOCKED_DOMAINS):
            return False
        if any(dom == t or dom.endswith("." + t) for t in TRUSTED_DOMAINS):
            return True
    src = str(source or "").strip().lower()
    if src and any(t in src for t in TRUSTED_SOURCE_NAMES):
        return True
    return False


def _is_stock_relevant(text_lc: str, symbol: str = "", company_name: str = "") -> bool:
    """Require headline/body to mention the stock symbol or a meaningful company token."""
    if not symbol and not company_name:
        return True
    clean_sym = symbol.upper().replace(".NS", "").replace(".BO", "").strip()
    if clean_sym and len(clean_sym) >= 2 and re.search(rf"\b{re.escape(clean_sym.lower())}\b", text_lc):
        return True
    if company_name:
        stop = {"limited", "ltd", "inc", "corp", "corporation", "co", "company", "plc", "india", "the", "and", "group", "holdings"}
        tokens = [w for w in re.findall(r"[a-z0-9]+", company_name.lower()) if len(w) >= 3 and w not in stop]
        if any(re.search(rf"\b{re.escape(tok)}\b", text_lc) for tok in tokens[:3]):
            return True
    return False


def is_genuine_news(
    headline: str,
    body: str = "",
    source: str = "",
    url: str = "",
    symbol: str = "",
    company_name: str = "",
    extra_noise_phrases: Optional[List[str]] = None,
    require_trusted_source: bool = False,
) -> Tuple[bool, int, str]:
    """
    Validate whether a news item is genuine, relevant, and trustworthy.
    Returns (is_genuine, trust_score_0_100, reason).
    """
    hl = str(headline or "").strip()
    if len(hl) < 12:
        return False, 0, "too_short"

    full_lc = f"{hl} {body or ''}".lower()

    # 1. Hard block fake/rumor/spam/generic listicle phrases
    for pat in FAKE_OR_NOISE_PATTERNS:
        if re.search(pat, full_lc):
            return False, 10, f"blocked_pattern:{pat}"

    # 2. Block learned noise phrases from Phase 1 LLM refiner
    for ph in extra_noise_phrases or []:
        if ph and ph in full_lc:
            return False, 15, f"learned_noise:{ph}"

    # 3. Check blocked domain
    dom = _domain_of(url)
    if dom and any(dom == b or dom.endswith("." + b) for b in BLOCKED_DOMAINS):
        return False, 10, f"blocked_domain:{dom}"

    # 4. Source reputation check
    trusted = _is_trusted_source(source, url)
    score = 80 if trusted else 50
    if require_trusted_source and not trusted:
        return False, score, "untrusted_source"

    # 5. Stock-relevance check (stops generic Nifty/S&P wraps from attaching to random stocks)
    if symbol or company_name:
        if not _is_stock_relevant(full_lc, symbol, company_name):
            return False, max(20, score - 40), "not_stock_specific"
        score = min(100, score + 10)

    # 6. Mild penalty for ALL-CAPS sensational headlines
    alpha = [c for c in hl if c.isalpha()]
    if len(alpha) >= 15 and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.7:
        score = max(0, score - 25)
        if score < 50:
            return False, score, "sensational_caps"

    return True, score, "trusted_genuine" if trusted else "accepted_relevant"


def filter_news_df(
    df: pd.DataFrame,
    headline_col: str = "headline",
    body_col: Optional[str] = None,
    source_col: Optional[str] = None,
    url_col: Optional[str] = None,
    symbol_col: Optional[str] = None,
    company_col: Optional[str] = None,
    require_trusted_source: bool = False,
    noise_files: Optional[List[Path]] = None,
) -> Tuple[pd.DataFrame, int]:
    """Filter a DataFrame to genuine, stock-specific news. Returns (filtered_df, dropped_count)."""
    extra = _load_extra_phrases(
        noise_files or [Path("data/noise_phrases.json"), Path("data_us/noise_phrases.json")]
    )
    keep_mask: List[bool] = []
    trust_scores: List[int] = []
    trust_reasons: List[str] = []

    for _, row in df.iterrows():
        ok, sc, rsn = is_genuine_news(
            headline=str(row.get(headline_col, "")),
            body=str(row.get(body_col, "")) if body_col and body_col in df.columns else "",
            source=str(row.get(source_col, "")) if source_col and source_col in df.columns else "",
            url=str(row.get(url_col, "")) if url_col and url_col in df.columns else "",
            symbol=str(row.get(symbol_col, "")) if symbol_col and symbol_col in df.columns else "",
            company_name=str(row.get(company_col, "")) if company_col and company_col in df.columns else "",
            extra_noise_phrases=extra,
            require_trusted_source=require_trusted_source,
        )
        keep_mask.append(ok)
        trust_scores.append(sc)
        trust_reasons.append(rsn)

    out = df.copy()
    out["trust_score"] = trust_scores
    out["trust_reason"] = trust_reasons
    filtered = out[pd.Series(keep_mask, index=out.index)].reset_index(drop=True)
    return filtered, int(len(df) - len(filtered))


if __name__ == "__main__":
    # Quick sanity check using sample headlines from your Dec 26 run
    samples = [
        ("Merry Christmas for Zomato-parent Eternal as daily order value tops Rs 500 crore", "Economic Times", "https://economictimes.indiatimes.com/x", "ETERNAL.NS", "Eternal"),
        ("Share Market News: Nifty 50 Outlook & Prediction - Liquide Blog", "Liquide Blog", "https://liquide.life/blog", "TITAN.NS", "Titan"),
        ("Sales, Earnings Gains Push Palo Alto Shares Higher – Up 170% YTD", "IBD", "https://www.investors.com/x", "PANW", "Palo Alto Networks"),
        ("Unverified rumor: penny stock guaranteed return hot tip!", "Unknown", "https://medium.com/spam", "XYZ", "XYZ Corp"),
    ]
    for hl, src, u, sym, comp in samples:
        ok, sc, rsn = is_genuine_news(hl, source=src, url=u, symbol=sym, company_name=comp)
        print(f"{'PASS' if ok else 'DROP'} ({sc:3d}) [{sym:10s}] {rsn:28s} | {hl[:65]}")