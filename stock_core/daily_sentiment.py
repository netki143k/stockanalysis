"""Forward-only feedback for the daily Top 10, grouped by market and news sentiment."""
import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from stock_core.forward_validation import MARKETS, read_jsonl
from stock_core.model_intelligence import instant, number

OUTCOMES = Path("data/daily_sentiment_outcomes.jsonl")
RULES = Path("docs/daily_sentiment_rules.json")


def pattern_key(category, sentiment):
    category, sentiment = str(category or "").strip(), str(sentiment or "").strip().upper()
    return (category, sentiment) if category and sentiment in {"POSITIVE", "NEGATIVE", "NEUTRAL", "MIXED"} else None


def eligible_capture(payload):
    market = payload.get("market")
    if market not in MARKETS or payload.get("scope") == "preview_watchlist":
        return False
    stamp = instant(payload.get("generated_at"))
    if not stamp:
        return False
    zone, opening, _, _, _ = MARKETS[market]
    local = stamp.astimezone(ZoneInfo(zone))
    return (local.date().isoformat() == payload.get("date") and local.weekday() < 5
            and dt.time(6) <= local.time() < opening)


def grade_pick(payload, pick, prices, benchmark, now):
    """Grade only a frozen pre-open pick after its exact session closes."""
    if pick.get("selection_type", "qualified_buy") != "qualified_buy" or not eligible_capture(payload) or now.tzinfo is None:
        return None
    market = payload["market"]
    zone, _, closing, _, _ = MARKETS[market]
    day = dt.date.fromisoformat(payload["date"])
    if now < dt.datetime.combine(day, closing, ZoneInfo(zone)) + dt.timedelta(minutes=20):
        return None
    if day not in prices or day not in benchmark:
        return None
    prior_days = sorted(d for d in benchmark if d < day)
    if not prior_days:
        return None
    try:
        close = float(prices[day][1])
        reference = float(pick["reference_close"])
        bench_close, bench_previous = float(benchmark[day][1]), float(benchmark[prior_days[-1]][1])
        if not all(math.isfinite(v) and v > 0 for v in (close, reference, bench_close, bench_previous)):
            return None
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    article = next((e for e in pick.get("news_evidence", []) if e.get("url") == pick.get("url")), {})
    key = pattern_key(article.get("category"), article.get("sentiment_label"))
    if not key:
        return None
    patterns = sorted({key for e in pick.get("news_evidence", [])
                       if e.get("used_for_scoring") and not e.get("noise")
                       for key in [pattern_key(e.get("category"), e.get("sentiment_label"))] if key})
    actual = (close / reference - 1) * 100
    bench = (bench_close / bench_previous - 1) * 100
    cost = MARKETS[market][4]
    return {"id": f"{market}:{day}:{pick['symbol']}", "market": market, "date": str(day),
            "symbol": pick["symbol"], "category": key[0], "sentiment": key[1],
            "patterns": [{"category": c, "sentiment": s} for c, s in patterns],
            "url": pick.get("url"), "generated_at": payload["generated_at"],
            "reference_close": reference, "actual_close": close, "predicted_pct": pick.get("predicted_pct"),
            "actual_pct": round(actual, 6), "benchmark_pct": round(bench, 6),
            "excess_net_pct": round(actual - bench - cost, 6), "graded_at": now.astimezone(dt.timezone.utc).isoformat()}


def derive_rules(outcomes, now):
    """Require five occurrences across five sessions and a two-session holdout."""
    groups = defaultdict(dict)
    for row in outcomes:
        stamp = instant(row.get("graded_at"))
        value = number(row.get("excess_net_pct"))
        if (row.get("market") not in MARKETS or not stamp or stamp > now
                or value is None or not row.get("id") or not row.get("date")):
            continue
        patterns = row.get("patterns") or [row]
        keys = {pattern_key(p.get("category"), p.get("sentiment")) for p in patterns if isinstance(p, dict)}
        for key in keys - {None}:
            groups[(row["market"], *key)][row["id"]] = row
    rules = []
    for (market, category, sentiment), indexed in sorted(groups.items()):
        sessions = defaultdict(list)
        for row in indexed.values():
            sessions[row["date"]].append(float(row["excess_net_pct"]))
        days = sorted(sessions)
        train_days, holdout_days = days[:-2], days[-2:]
        train = mean(mean(sessions[d]) for d in train_days) if train_days else None
        holdout = mean(mean(sessions[d]) for d in holdout_days) if holdout_days else None
        adjustment = 0.0
        if len(indexed) >= 5 and len(days) >= 5 and train is not None and holdout is not None:
            if train >= 0.1 and holdout >= 0.1:
                adjustment = min(3.0, round(min(train, holdout), 2))
            elif train <= -0.1 and holdout <= -0.1:
                adjustment = -min(3.0, round(min(abs(train), abs(holdout)), 2))
        rules.append({"market": market, "category": category, "sentiment": sentiment,
                      "samples": len(indexed), "sessions": len(days), "train_sessions": len(train_days),
                      "holdout_sessions": len(holdout_days), "train_excess_pct": round(train, 4) if train is not None else None,
                      "holdout_excess_pct": round(holdout, 4) if holdout is not None else None,
                      "score_adjustment": adjustment, "status": "active" if adjustment else "observing"})
    return {"updated_at": now.astimezone(dt.timezone.utc).isoformat(), "rules": rules}


def load_adjustments(path, now, market):
    path = Path(path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    updated = instant(payload.get("updated_at"))
    if not updated or updated > now:
        return {}
    return {(r["category"], r["sentiment"]): max(-3.0, min(3.0, number(r.get("score_adjustment")) or 0))
            for r in payload.get("rules", []) if r.get("market") == market and r.get("status") == "active"
            and pattern_key(r.get("category"), r.get("sentiment"))}
