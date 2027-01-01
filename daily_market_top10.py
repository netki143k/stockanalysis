"""Rank a full-market Phase 2 scan into a daily, evidence-linked Top 10."""
import argparse
import csv
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from stock_core.forward_validation import MARKETS, parse_news_evidence
from stock_core.model_intelligence import instant, number
from stock_core.daily_sentiment import load_adjustments, pattern_key, RULES


def rank_market(records, market, now, limit=10, adjustments=None):
    if now.tzinfo is None:
        raise ValueError("Scan time must include a timezone")
    price_field = "last_close_inr" if market == "india" else "last_close_usd"
    candidates, seen = [], set()
    rejected = Counter()
    scanned = news_stocks = 0
    for row in records:
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        scanned += 1
        evidence = []
        for item in parse_news_evidence(row.get("news_evidence_json")):
            stamp = instant(item.get("published_at"))
            try:
                url = urlsplit(str(item.get("url") or ""))
            except ValueError:
                continue
            if (item.get("used_for_scoring") and not item.get("noise") and url.scheme in ("http", "https")
                    and url.netloc and stamp and dt.timedelta(0) <= now - stamp <= dt.timedelta(hours=24)):
                evidence.append(item)
        if evidence:
            news_stocks += 1
        score, price = number(row.get("score")), number(row.get(price_field))
        move = number(row.get("expected_move_pct"))
        positive = [e for e in evidence if e.get("sentiment_label") == "POSITIVE" and not e.get("veto")]
        reasons = []
        if not positive:
            reasons.append("no_recent_positive_linked_news")
        if any(e.get("veto") for e in evidence):
            reasons.append("news_veto")
        if row.get("data_quality") != "OK":
            reasons.append("data_quality")
        if str(row.get("rating", "")).upper() not in ("BUY", "STRONG BUY"):
            reasons.append("rating_below_buy")
        if score is None or price is None or price <= 0 or move is None or move <= 0:
            reasons.append("missing_or_nonpositive_forecast")
        if reasons:
            rejected.update(reasons)
            continue
        article = max(positive, key=lambda e: number(e.get("context_sentiment")) or 0)
        keys = {pattern_key(e.get("category"), e.get("sentiment_label")) for e in evidence} - {None}
        adjustment = round(sum((adjustments or {}).get(key, 0.0) for key in keys) / len(keys), 2) if keys else 0.0
        candidates.append({"symbol": symbol, "company_name": row.get("company_name", ""),
                           "sector": row.get("sector", ""), "rating": row["rating"],
                           "base_score": score, "sentiment_adjustment": adjustment,
                           "score": round(max(0, min(100, score + adjustment)), 2),
                           "category": article.get("category"), "sentiment": article.get("sentiment_label"),
                           "reference_close": price, "predicted_pct": move,
                           "predicted_close": round(price * (1 + move / 100), 4),
                           "currency": "INR" if market == "india" else "USD",
                           "headline": article.get("title", ""), "url": article["url"],
                           "published_at": article["published_at"], "news_evidence": evidence,
                           "explanation": row.get("score_explanation") or row.get("filter_note", "")})
    candidates.sort(key=lambda r: (-r["score"], -r["predicted_pct"], r["symbol"]))
    return {"scanned_stocks": scanned, "stocks_with_recent_news": news_stocks,
            "eligible_stocks": len(candidates), "rejection_reasons": dict(rejected),
            "top10": [{**row, "rank": rank} for rank, row in enumerate(candidates[:limit], 1)]}


def build_report(report, market, now):
    day = now.astimezone(ZoneInfo(MARKETS[market][0])).date().isoformat()
    if report.stem != f"premarket_report_{day}":
        raise ValueError("Scoring report does not match the market's current date")
    with report.open(encoding="utf-8-sig", newline="") as stream:
        ranked = rank_market(csv.DictReader(stream), market, now,
                             adjustments=load_adjustments(RULES, now, market))
    return {"date": day, "market": market, "generated_at": now.astimezone(dt.timezone.utc).isoformat(),
            "method": "phase2_news_rules", "validation": "daily_scan_unverified", **ranked}


def save_report(payload, root=Path(".")):
    root = Path(root)
    content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    market, day = payload["market"], payload["date"]
    for path in (root / "docs" / f"daily_top10_{market}.json",
                 root / "data" / f"daily_top10_{market}_{day}.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=MARKETS, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = build_report(args.report, args.market, dt.datetime.now(dt.timezone.utc))
    if not result["scanned_stocks"] or not result["stocks_with_recent_news"]:
        raise SystemExit("No recent linked news found. Check the news provider before publishing.")
    save_report(result)
    print(f"{args.market}: scanned {result['scanned_stocks']}, eligible {result['eligible_stocks']}, "
          f"published {len(result['top10'])} picks")
    print(f"Rejection reasons (can overlap): {result['rejection_reasons']}")
    if not result["top10"]:
        print("::warning::No stocks passed the daily Top 10 filters. Review rejection reasons.")
