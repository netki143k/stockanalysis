"""
Phase 1 LLM Rule Architect & Backtest Verifier (India + US)

Runs right AFTER run_phase1_1000.py (e.g., Sunday workflow) using only 2 Gemini
calls per week (1 India, 1 US). Combines:
  1. Market-relative (excess) return vs ^NSEI / ^GSPC
  2. Volume-confirmation check (vol_ratio_20d when available in checkpoint CSV)
  3. LLM discovery of new event/keyword rules + generic noise-filter phrases
  4. Confidence gate (min samples + excess-return edge) before merging

Safety guarantees:
  - NEVER deletes existing rules in learned_rules.json (cumulative merge only).
  - Unproven LLM suggestions are logged to suggested_rules_review.json.
  - Safe retry/backoff on Gemini 429/500/502/503/504; exits cleanly if unavailable.

Usage:
  set GEMINI_API_KEY=...
  python phase1_llm_rule_refiner.py
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

try:
    import yfinance as yf
except Exception:
    yf = None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MIN_SAMPLES = max(5, int(os.getenv("MIN_RULE_SAMPLES", "5")))
MIN_BULL_HIT_PCT = 55.0
MAX_BEAR_HIT_PCT = 45.0
BIG_MOVE_THRESHOLD_PCT = 4.0


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _post_gemini_retry(url: str, payload: Dict, timeout: int = 90, max_retries: int = 4) -> Optional[Dict]:
    retryable = {429, 500, 502, 503, 504}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in retryable and attempt < max_retries:
                wait = 5.0 * (2 ** (attempt - 1))
                print(f"Gemini HTTP {resp.status_code} (attempt {attempt}/{max_retries}). Retrying in {wait:.0f}s...")
                time.sleep(wait)
                continue
            print(f"Gemini HTTP {resp.status_code} — skipping LLM rule refinement cleanly.")
            return None
        except requests.RequestException as exc:
            if attempt < max_retries:
                wait = 5.0 * (2 ** (attempt - 1))
                print(f"Gemini request error: {exc} (attempt {attempt}/{max_retries}). Retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                print(f"Gemini request failed: {exc}")
                return None
    return None


def _extract_json_block(text: str) -> Optional[Dict]:
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{.*\}", cleaned, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


def _load_learned_rules(rules_path: Path) -> Tuple[List[Dict], str]:
    """Load learned_rules.json supporting either list-of-dicts or dict-of-rules format."""
    if not rules_path.exists():
        return [], "list"
    try:
        raw = json.loads(rules_path.read_text(encoding="utf-8"))
    except Exception:
        return [], "list"
    if isinstance(raw, list):
        return raw, "list"
    if isinstance(raw, dict):
        if "rules" in raw and isinstance(raw["rules"], list):
            return raw["rules"], "wrapped_list"
        items = []
        for k, v in raw.items():
            if isinstance(v, dict):
                entry = dict(v)
                entry.setdefault("pattern", k)
                items.append(entry)
        return items, "dict"
    return [], "list"


def _save_learned_rules(rules_path: Path, rules: List[Dict], fmt: str) -> None:
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "dict":
        out = {str(r.get("pattern") or r.get("keyword") or i): r for i, r in enumerate(rules)}
    elif fmt == "wrapped_list":
        out = {"updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "rules": rules}
    else:
        out = rules
    rules_path.write_text(json.dumps(out, indent=2), encoding="utf-8")



def _fetch_article_snippet(url: str, max_chars: int = 1200) -> str:
    """Best-effort fetch of clean article text from a news URL (no crash on paywalls/errors)."""
    if not url or not str(url).startswith(("http://", "https://")):
        return ""
    try:
        resp = requests.get(
            str(url),
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0 (compatible; StockResearchBot/1.0)"},
        )
        if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", "").lower():
            return ""
        raw = re.sub(r"(?is)<(script|style|nav|header|footer|aside).*?>.*?</\1>", " ", resp.text)
        text = re.sub(r"(?s)<[^>]+>", " ", raw)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception:
        return ""


def _load_latest_checkpoint(folder: Path) -> Optional[pd.DataFrame]:
    """Find the richest Phase 1 historical events CSV inside folder."""
    csvs = sorted(folder.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    for p in csvs:
        if p.name != "historical_events.csv":
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        hcol = _pick_col(df, ["headline", "title", "news", "event_text"])
        rcol = _pick_col(df, ["ret_1d_pct", "actual_1d_pct", "ret_1d", "return_1d", "actual_1d", "pct_change_1d"])
        if hcol and rcol and len(df) >= 30:
            dcol = _pick_col(df, ["day0_date", "date", "event_date", "news_date", "pub_date", "published"])
            scol = _pick_col(df, ["symbol", "ticker"])
            vcol = _pick_col(df, ["vol_ratio_20d", "vol_ratio", "volume_ratio"])
            out = pd.DataFrame()
            bcol = _pick_col(df, ["full_text", "body", "content", "article", "summary", "description", "snippet"])
            ucol = _pick_col(df, ["url", "link", "article_url"])
            out["headline"] = df[hcol].astype(str)
            out["body"] = df[bcol].fillna("").astype(str) if bcol else ""
            out["url"] = df[ucol].fillna("").astype(str) if ucol else ""
            out["full_text"] = (out["headline"] + " " + out["body"]).str.strip()
            out["headline_lc"] = out["full_text"].str.lower()
            out["ret_1d_pct"] = pd.to_numeric(df[rcol], errors="coerce")
            out["date"] = pd.to_datetime(df[dcol], errors="coerce").dt.strftime("%Y-%m-%d") if dcol else ""
            out["symbol"] = df[scol].fillna("").astype(str).str.strip().str.upper() if scol else ""
            out["vol_ratio_20d"] = pd.to_numeric(df[vcol], errors="coerce") if vcol else np.nan
            out = out.dropna(subset=["ret_1d_pct"]).copy()
            if not out.empty and out["ret_1d_pct"].abs().median() < 0.15 and out["ret_1d_pct"].abs().max() < 1.0:
                out["ret_1d_pct"] = out["ret_1d_pct"] * 100.0
            print(f"Loaded {len(out)} historical events from {p}")
            return out
    return None


def _attach_excess_returns(df: pd.DataFrame, bench_ticker: str) -> pd.DataFrame:
    df = df.copy()
    df["excess_1d_pct"] = np.nan
    if yf is None or not df["date"].str.len().eq(10).any():
        return df
    valid_dates = sorted([d for d in df["date"].unique() if len(d) == 10])
    try:
        s_dt = dt.date.fromisoformat(valid_dates[0]) - dt.timedelta(days=5)
        e_dt = dt.date.fromisoformat(valid_dates[-1]) + dt.timedelta(days=5)
        raw = yf.download(bench_ticker, start=s_dt.isoformat(), end=e_dt.isoformat(), auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return df
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        bmap = {idx.strftime("%Y-%m-%d"): float(v) for idx, v in (close.pct_change() * 100.0).dropna().items()}
        df["bench_1d_pct"] = df["date"].map(bmap)
        df["excess_1d_pct"] = df["ret_1d_pct"] - df["bench_1d_pct"]
    except Exception:
        pass
    return df


def _rule_key(r: Dict) -> str:
    return str(r.get("pattern") or r.get("keyword") or r.get("rule") or "").strip().lower()


def _pattern_events(df: pd.DataFrame, pattern: str) -> pd.DataFrame:
    """Count a phrase once per stock and trading date, not per article."""
    if not pattern.strip() or not {"symbol", "date", "headline_lc"}.issubset(df.columns):
        return df.iloc[0:0].copy()
    mask = df["headline_lc"].str.contains(
        r"\b" + re.escape(pattern.strip().lower()) + r"\b", regex=True, na=False)
    sub = df[mask].copy()
    sub["symbol"] = sub["symbol"].fillna("").astype(str).str.strip().str.upper()
    sub = sub[sub["symbol"].ne("") & sub["date"].notna() & sub["date"].astype(str).str.len().eq(10)]
    return sub.drop_duplicates(["symbol", "date"])


def _verify_rule(df: pd.DataFrame, pattern: str, expected_dir: str) -> Dict:
    pat = pattern.strip().lower()
    sub = _pattern_events(df, pat).dropna(subset=["excess_1d_pct", "ret_1d_pct"])
    n = int(len(sub))
    if n < MIN_SAMPLES:
        return {"passed": False, "reason": f"low_samples ({n} < {MIN_SAMPLES})", "samples": n}

    avg_raw = float(sub["ret_1d_pct"].mean())
    avg_exc = float(sub["excess_1d_pct"].mean())
    hit_pos = float((sub["excess_1d_pct"] > 0).mean() * 100.0)

    # Volume-confirmed slice when available
    vol_note = None
    hi_vol = sub[sub["vol_ratio_20d"] >= 1.5]
    if len(hi_vol) >= 5:
        vol_note = f"hi_vol(n={len(hi_vol)}, exc={float(hi_vol['excess_1d_pct'].mean()):+.2f}%)"

    exp = expected_dir.upper()
    if exp == "BULLISH":
        passed = (hit_pos >= MIN_BULL_HIT_PCT) and (avg_exc > 0.0)
    elif exp == "BEARISH":
        passed = (hit_pos <= MAX_BEAR_HIT_PCT) and (avg_exc < 0.0)
    else:
        passed = False

    return {
        "passed": passed,
        "samples": n,
        "avg_ret_1d_pct": round(avg_raw, 3),
        "avg_excess_1d_pct": round(avg_exc, 3),
        "excess_win_rate_pct": round(hit_pos, 1),
        "vol_confirm": vol_note,
        "reason": "verified" if passed else f"failed_gate (win={hit_pos:.1f}%, exc={avg_exc:+.2f}%)",
    }


def _verify_rule_holdout(df: pd.DataFrame, pattern: str, direction: str) -> Dict:
    """Require independent chronological training and validation evidence."""
    result = _verify_rule(df, pattern, direction)
    if not result["passed"]:
        return result
    events = _pattern_events(df, pattern).dropna(subset=["excess_1d_pct", "ret_1d_pct"])
    dates = sorted(events["date"].unique())
    if len(dates) < 2:
        return {**result, "passed": False, "reason": "insufficient_holdout_dates"}
    split = dates[max(1, min(len(dates) - 1, int(len(dates) * 0.7)))]
    train = _verify_rule(events[events["date"] < split], pattern, direction)
    holdout = _verify_rule(events[events["date"] >= split], pattern, direction)
    passed = train["passed"] and holdout["passed"]
    return {**result, "passed": passed, "holdout_samples": holdout["samples"],
            "holdout_excess_pct": holdout.get("avg_excess_1d_pct"), "holdout_start": split,
            "reason": "verified_on_holdout" if passed else "holdout_or_training_gate_failed"}


def _refine_market(folder: Path, market_label: str, bench_ticker: str, api_key: str) -> None:
    rules_path = folder / "learned_rules.json"
    noise_path = folder / "noise_phrases.json"
    review_path = folder / "suggested_rules_review.json"

    df = _load_latest_checkpoint(folder)
    if df is None:
        print(f"[{market_label}] No Phase 1 historical events CSV found in {folder}; skipping.")
        return
    df = _attach_excess_returns(df, bench_ticker)

    existing_rules, rules_fmt = _load_learned_rules(rules_path)
    existing_keys = [k for k in (_rule_key(r) for r in existing_rules) if k]

    # Identify repeated generic/noisy headlines & big unmatched movers
    freq = df["headline"].value_counts().head(15)
    repeated_list = [f"({cnt}x) {hl}" for hl, cnt in freq.items() if cnt >= 5]

    if existing_keys:
        pat_re = "|".join(re.escape(k) for k in existing_keys[:120])
        matched_mask = df["headline_lc"].str.contains(pat_re, regex=True, na=False)
    else:
        matched_mask = pd.Series(False, index=df.index)

    unmatched = df[~matched_mask & (df["excess_1d_pct"].abs() >= BIG_MOVE_THRESHOLD_PCT)].copy()
    unmatched = unmatched.reindex(unmatched["excess_1d_pct"].abs().sort_values(ascending=False).index).head(25)
    unmatched_lines = []
    for i, (_, r) in enumerate(unmatched.iterrows()):
        body_txt = str(r.get("body") or "").strip()
        if not body_txt and i < 20 and r.get("url"):
            body_txt = _fetch_article_snippet(str(r["url"]), max_chars=1000)
        news_block = f"HEADLINE: {r['headline']}"
        if body_txt:
            news_block += f" | FULL_TEXT: {body_txt[:1000]}"
        unmatched_lines.append(f"[{r['excess_1d_pct']:+.2f}% exc] {news_block}")

    prompt = (
        f"You are a quantitative news-rule architect for {market_label} equities.\n"
        f"IMPORTANT: Read the COMPLETE news text (headline + summary/full article body) for every "
        f"event below—do NOT rely on short keywords alone. Look for subtle catalysts, guidance changes, "
        f"hidden risks, and generic market-wrap/listicle articles.\n\n"
        f"EXISTING RULE PATTERNS ({len(existing_keys)}): {existing_keys[:80]}\n\n"
        f"REPEATED HEADLINES (possible generic blog/listicle noise):\n"
        + "\n".join(repeated_list[:15])
        + f"\n\nBIG UNMATCHED MOVERS WITH FULL NEWS (excess 1D return vs {bench_ticker}):\n"
        + "\n".join(unmatched_lines)
        + "\n\nReturn STRICT JSON ONLY with this schema:\n"
        "{\n"
        '  "proposed_rules": [\n'
        '    {"pattern": "short lowercase phrase (1-3 words)", "direction": "BULLISH|BEARISH", "rationale": "1 short sentence"}\n'
        "  ],\n"
        '  "noise_phrases": ["lowercase generic headline phrase to ignore"]\n'
        "}\n"
        "Rules: Propose 8-15 high-signal event-driven phrases NOT already in EXISTING RULE PATTERNS. "
        "Do NOT include ticker names or company names. Only genuine market catalysts. "
        f"Each pattern must occur on at least {MIN_SAMPLES} distinct stock-days."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    raw = _post_gemini_retry(url, payload)
    if not raw:
        return

    text = ""
    try:
        text = raw["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        print(f"[{market_label}] Unexpected Gemini response format.")
        return

    parsed = _extract_json_block(text)
    if not parsed:
        print(f"[{market_label}] Could not parse JSON from Gemini response.")
        return

    # 1. Verify proposed rules against real historical excess returns (never delete existing!)
    verified_added = 0
    review_log = []
    existing_set = set(existing_keys)
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for prop in parsed.get("proposed_rules") or []:
        pat = str(prop.get("pattern") or "").strip().lower()
        direction = str(prop.get("direction") or "").strip().upper()
        rationale = str(prop.get("rationale") or "").strip()
        if not pat or len(pat) < 3 or pat in existing_set:
            continue
        res = _verify_rule_holdout(df, pat, direction)
        entry = {
            "pattern": pat,
            "direction": direction,
            "rationale": rationale,
            "source": "llm_phase1_verified" if res["passed"] else "llm_phase1_unproven",
            "updated_utc": now_utc,
            **res,
        }
        review_log.append(entry)
        if res["passed"]:
            existing_rules.append(
                {
                    "pattern": pat,
                    "keyword": pat,
                    "rating": "BUY" if direction == "BULLISH" else "AVOID",
                    "direction": direction,
                    "samples": res["samples"],
                    "avg_ret_1d": res["avg_ret_1d_pct"],
                    "avg_excess_1d": res["avg_excess_1d_pct"],
                    "win_rate": res["excess_win_rate_pct"],
                    "vol_confirm": res["vol_confirm"],
                    "source": "llm_phase1_verified",
                    "holdout_start": res.get("holdout_start"),
                    "holdout_samples": res.get("holdout_samples"),
                    "holdout_excess_pct": res.get("holdout_excess_pct"),
                    "updated_utc": now_utc,
                }
            )
            existing_set.add(pat)
            verified_added += 1

    if verified_added > 0:
        _save_learned_rules(rules_path, existing_rules, rules_fmt)

    # 2. Cumulative merge of noise phrases
    existing_noise: List[str] = []
    if noise_path.exists():
        try:
            existing_noise = json.loads(noise_path.read_text(encoding="utf-8"))
        except Exception:
            existing_noise = []
    noise_set = {str(s).strip().lower() for s in existing_noise if str(s).strip()}
    new_noise = [
        str(s).strip().lower()
        for s in (parsed.get("noise_phrases") or [])
        if str(s).strip() and len(str(s).strip()) >= 5
        and len(_pattern_events(df, str(s))) >= MIN_SAMPLES
    ]
    merged_noise = sorted(noise_set | set(new_noise))
    noise_path.write_text(json.dumps(merged_noise, indent=2), encoding="utf-8")

    # 3. Save full audit log of proven + unproven suggestions
    review_path.write_text(
        json.dumps({"updated_utc": now_utc, "market": market_label, "suggestions": review_log}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[{market_label}] Verified & merged {verified_added} new rule(s) into {rules_path}; "
        f"noise phrases: {len(merged_noise)}; reviewed: {len(review_log)}."
    )


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set — skipping LLM Phase 1 rule refinement.")
        return
    _refine_market(Path("data"), "India (NSE)", "^NSEI", api_key)
    _refine_market(Path("data_us"), "US (NYSE/NASDAQ)", "^GSPC", api_key)


if __name__ == "__main__":
    main()
