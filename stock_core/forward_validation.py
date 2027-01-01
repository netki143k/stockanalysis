"""File-backed, timestamped prediction ledger and session-return evaluation."""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

MARKETS = {
    "india": ("Asia/Kolkata", dt.time(9, 15), dt.time(15, 30), "^NSEI", 0.20),
    "us": ("America/New_York", dt.time(9, 30), dt.time(16), "^GSPC", 0.05),
}


def capture_window_reason(market, now):
    """Return why a capture is ineligible, or an empty string in the window."""
    if now.tzinfo is None:
        raise ValueError("Prediction timestamp must include a timezone")
    zone, opening, _, _, _ = MARKETS[market]
    local = now.astimezone(ZoneInfo(zone))
    if local.weekday() >= 5:
        return "weekend"
    if not dt.time(6) <= local.time() < opening:
        return "outside_pre_market_window"
    return ""


def has_session_capture(predictions, market, now):
    """Return whether this market already has a valid capture for its local date."""
    if now.tzinfo is None:
        raise ValueError("Prediction timestamp must include a timezone")
    day = now.astimezone(ZoneInfo(MARKETS[market][0])).date().isoformat()
    return any(row.get("market") == market and row.get("date") == day
               and row.get("quality_status") == "valid" for row in predictions)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_unique(path, rows, key):
    path = Path(path)
    existing = {row[key] for row in read_jsonl(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            if row[key] not in existing:
                stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
                existing.add(row[key])
                added += 1
    return added


def model_version(rules_path):
    return hashlib.sha256(Path(rules_path).read_bytes()).hexdigest()[:16]


def code_version(market):
    paths = [
        Path("phase2_premarket_score.py" if market == "india" else "us_phase2_premarket_score.py"),
        Path("phase1_learn_rules.py" if market == "india" else "us_phase1_learn_rules.py"),
        Path("stock_core/stock_analysis.py"), Path("stock_core/rating.py"),
        Path("stock_core/market_metrics.py"),
        Path("stock_core/news_evidence.py"),
        Path("stock_core/forward_validation.py"), Path("stock_core/model_intelligence.py"),
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def parse_news_evidence(raw):
    try:
        items = json.loads(raw or "[]") if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return []
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def capture_rows(market, report_date, records, version, now, code_hash=None):
    zone, opening, _, _, _ = MARKETS[market]
    if now.tzinfo is None:
        raise ValueError("Prediction timestamp must include a timezone")
    local = now.astimezone(ZoneInfo(zone))
    # Only record same-day, weekday pre-market reports. Holidays remain pending
    # until a matching market session exists.
    if local.date() != report_date or capture_window_reason(market, now):
        return []
    rows = []
    for record in records:
        symbol = str(record.get("symbol", "")).strip().upper()
        if not symbol:
            continue
        def number(name):
            try:
                value = float(record[name])
                return value if math.isfinite(value) else None
            except (KeyError, ValueError, TypeError):
                return None
        quality = []
        price_field = "last_close_inr" if market == "india" else "last_close_usd"
        if number(price_field) is None or number(price_field) <= 0:
            quality.append("missing_price")
        if not number("news_count"):
            quality.append("no_news")
        if number("score") is None:
            quality.append("missing_score")
        identifier = f"{market}:{report_date.isoformat()}:{symbol}"
        if quality:
            # Preserve failed attempts without blocking a later valid capture.
            identifier += f":excluded:{now.astimezone(dt.timezone.utc).isoformat()}"
        reference = number(price_field)
        predicted = number("expected_move_pct")
        evidence = parse_news_evidence(record.get("news_evidence_json"))
        top_title = record.get("top_headline", "")
        from stock_core.model_intelligence import instant
        published = [instant(item.get("published_at")) for item in evidence]
        ages = [(now - stamp).total_seconds() / 3600 for stamp in published
                if stamp is not None and stamp <= now]
        try:
            patterns = json.loads(record.get("matched_patterns_json") or "[]")
        except (TypeError, ValueError):
            patterns = []
        rows.append({
            "id": identifier,
            "market": market, "date": report_date.isoformat(), "symbol": symbol,
            "captured_at": now.astimezone(dt.timezone.utc).isoformat(),
            "rules_hash": version, "score": number("score"),
            "code_hash": code_hash,
            "rating": str(record.get("rating", "")),
            "company_name": record.get("company_name", ""),
            "sector": record.get("sector", ""),
            "top_headline": top_title,
            "top_headline_url": next((item.get("url", "") for item in evidence
                                      if item.get("title") == top_title), ""),
            "news_evidence": evidence,
            "filter_note": record.get("filter_note", ""),
            "market_regime": record.get("market_regime") or "UNKNOWN",
            "explanation": record.get("score_explanation") or record.get("filter_note") or "",
            "matched_patterns": [p for p in patterns if isinstance(p, str)] if isinstance(patterns, list) else [],
            "newest_news_age_hours": round(min(ages), 2) if ages else None,
            "predicted_pct": predicted,
            "currency": "INR" if market == "india" else "USD",
            "reference_close": reference,
            "predicted_close": round(reference * (1 + predicted / 100), 4)
                               if reference and reference > 0 and predicted is not None else None,
            "quality_status": "valid" if not quality else "excluded",
            "quality_reason": ",".join(quality),
            "momentum_5d_pct": number("ret_5d_pct"),
            "sentiment": number("avg_sentiment"),
        })
    return rows


def session_outcome(prediction, prices, benchmark, now):
    """Grade the exact predicted session at open-to-close, after it ends.

    Prices and benchmark are date-keyed maps of (open, close). Missing sessions
    are left ungraded, including exchange holidays.
    """
    zone, _, closing, _, cost = MARKETS[prediction["market"]]
    day = dt.date.fromisoformat(prediction["date"])
    end = dt.datetime.combine(day, closing, ZoneInfo(zone))
    if now.tzinfo is None or now < end + dt.timedelta(minutes=20):
        return None
    if day not in prices or day not in benchmark:
        return None
    try:
        op, close = map(float, prices[day])
        bop, bclose = map(float, benchmark[day])
        if not all(math.isfinite(v) and v > 0 for v in (op, close, bop, bclose)):
            return None
    except (ValueError, TypeError):
        return None
    gross = (close / op - 1) * 100
    bench = (bclose / bop - 1) * 100
    previous = None
    for prior_day in sorted((d for d in prices if d < day), reverse=True):
        try:
            value = float(prices[prior_day][1])
            if math.isfinite(value) and value > 0:
                previous = value
                break
        except (TypeError, ValueError, IndexError):
            continue
    forecast_actual = (close / previous - 1) * 100 if previous else None
    return {"id": prediction["id"], "market": prediction["market"],
            "date": prediction["date"], "symbol": prediction["symbol"],
            "rating": prediction["rating"], "score": prediction["score"],
            "predicted_pct": prediction["predicted_pct"],
            "session_open": round(op, 4), "actual_close": round(close, 4),
            "previous_close": round(previous, 4) if previous else None,
            "forecast_actual_pct": round(forecast_actual, 6) if forecast_actual is not None else None,
            "gross_pct": round(gross, 6), "net_pct": round(gross - cost, 6),
            "benchmark_pct": round(bench, 6), "cost_pct": cost,
            "graded_at": now.astimezone(dt.timezone.utc).isoformat()}
