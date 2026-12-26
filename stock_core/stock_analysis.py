"""Market-independent per-stock analysis.

Market-specific news classification is supplied through a policy.
"""
from dataclasses import dataclass
import json
import re
from typing import Callable

from stock_core.rating import assign_rating
from stock_core.news_evidence import headline_context


@dataclass(frozen=True)
class NewsPolicy:
    normalize_headline: Callable
    has_hard_veto: Callable
    is_noise_headline: Callable
    classify_category: Callable
    score_sentiment: Callable
    sentiment_bucket: Callable
    real_catalysts: frozenset


def analyze_stock(row, articles, snaps, rule_lookup, regime, analyzer, policy, price_field, pattern_rules=()):
    normalize_headline = policy.normalize_headline
    has_hard_veto = policy.has_hard_veto
    is_noise_headline = policy.is_noise_headline
    classify_category = policy.classify_category
    score_sentiment = policy.score_sentiment
    sentiment_bucket = policy.sentiment_bucket
    REAL_CATALYSTS = policy.real_catalysts
    sym = str(row["symbol"]).strip()
    name = str(row["company_name"])
    sector = str(row.get("sector", "Unknown"))

    seen = set()
    matched_moves, matched_p75, matched_wins, sentiments = [], [], [], []
    top_headline, top_category, best_abs = "", "None", -1.0
    vetoed = False
    has_real_catalyst = False
    noise_skipped = 0
    news_evidence = []
    matched_patterns = set()

    for art in articles:
        title = art["title"]
        if not title:
            continue
        norm = normalize_headline(title)[:60]
        if norm in seen:
            continue
        seen.add(norm)

        veto = has_hard_veto(title)
        if veto:
            vetoed = True

        noise = is_noise_headline(title)
        published = art.get("published_ist") or art.get("published_et")
        evidence = {
            "title": title, "url": art.get("link", ""),
            "published_at": published.isoformat() if hasattr(published, "isoformat") else published,
            "veto": veto, "noise": noise, "used_for_scoring": not noise,
        }
        news_evidence.append(evidence)
        if noise:
            noise_skipped += 1
            continue

        cat = classify_category(title)
        if cat in REAL_CATALYSTS:
            has_real_catalyst = True

        sent = score_sentiment(analyzer, title)
        evidence.update({"category": cat, "sentiment": sent})
        evidence.update(headline_context(title, analyzer, sent))
        bucket = sentiment_bucket(sent)
        sentiments.append(sent)

        if abs(sent) > best_abs:
            best_abs, top_headline, top_category = abs(sent), title, cat

        rule = rule_lookup.get((cat, bucket))
        # Prefer the most specific verified phrase when one matches this article.
        matches = [r for r in pattern_rules if r.get("source") == "llm_phase1_verified"
                   and r.get("samples", 0) >= 5 and r.get("holdout_samples", 0) >= 5 and r.get("pattern")
                   and re.search(r"\b" + re.escape(str(r["pattern"]).lower()) + r"\b", title.lower())]
        if matches:
            phrase = max(matches, key=lambda r: (len(r["pattern"]), r["samples"]))
            if all(phrase.get(k) is not None for k in ("avg_ret_1d", "win_rate")):
                rule = {"avg_1d_pct": phrase["avg_ret_1d"], "p75_1d_pct": phrase["avg_ret_1d"],
                        "win_rate_pct": phrase["win_rate"]}
                matched_patterns.add(phrase["pattern"])
        if rule:
            if not matches:
                matched_patterns.add(f"{cat} | {bucket}")
            matched_moves.append(rule["avg_1d_pct"])
            matched_p75.append(rule["p75_1d_pct"])
            matched_wins.append(rule["win_rate_pct"])

    snap = snaps.get(sym, {})
    last_close = snap.get("last_close")
    atr14 = snap.get("atr14")
    rsi14 = snap.get("rsi14")
    trend_ok = snap.get("trend_ok")
    stop_loss = round(last_close - 1.5 * atr14, 2) if (last_close and atr14) else None
    target_price = round(last_close + 3.0 * atr14, 2) if (last_close and atr14) else None

    avg_sent = round(sum(sentiments) / len(sentiments), 3) if sentiments else 0.0
    exp_move = round(sum(matched_moves) / len(matched_moves), 2) if matched_moves else 0.0
    exp_high = round(max(matched_p75), 2) if matched_p75 else 0.0
    win_rate = round(sum(matched_wins) / len(matched_wins), 1) if matched_wins else 50.0

    sent_pts = max(0.0, min(35.0, (avg_sent + 1.0) / 2.0 * 35.0))
    move_pts = max(0.0, min(35.0, (exp_move + 3.0) / 8.0 * 35.0))
    win_pts = max(0.0, min(20.0, win_rate / 100.0 * 20.0))
    vol_pts = 10.0 if (snap.get("vol_ratio") and snap["vol_ratio"] >= 1.3) else 5.0
    total_score = round(sent_pts + move_pts + win_pts + vol_pts, 1)

    rating, flag_note = assign_rating(
        total_score,
        regime["buy_threshold"],
        regime["strong_buy_threshold"],
        vetoed,
        trend_ok,
        rsi14,
        has_real_catalyst,
    )

    quality_flags = []
    if len(sentiments) == 0:
        quality_flags.append("No recent news")
    if last_close is None:
        quality_flags.append("Price unavailable")

    return {
        "symbol": sym,
        "company_name": name,
        "sector": sector,
        price_field: last_close,
        "stop_loss": stop_loss,
        "target_price": target_price,
        "atr14": atr14,
        "rsi14": rsi14,
        "dma50": snap.get("dma50"),
        "ret_5d_pct": snap.get("ret_5d_pct"),
        "trend_status": "UP" if trend_ok is True else ("DOWN" if trend_ok is False else "N/A"),
        "news_count": len(sentiments),
        "noise_skipped": noise_skipped,
        "avg_sentiment": avg_sent,
        "matched_rules": len(matched_moves),
        "matched_patterns_json": json.dumps(sorted(matched_patterns)),
        "expected_move_pct": exp_move,
        "upside_p75_pct": exp_high,
        "hist_win_rate_pct": win_rate,
        "score": total_score,
        "rating": rating,
        "filter_note": flag_note,
        "market_regime": regime.get("status", "UNKNOWN"),
        "score_explanation": (
            f"Sentiment {sent_pts:.1f}/35; historical move {move_pts:.1f}/35; "
            f"historical win rate {win_pts:.1f}/20; volume {vol_pts:.1f}/10. "
            f"{flag_note or 'No rating restriction'}"
        ),
        "data_quality": "; ".join(quality_flags) if quality_flags else "OK",
        "top_category": top_category,
        "top_headline": top_headline,
        "news_evidence_json": json.dumps(news_evidence, ensure_ascii=False),
    }
