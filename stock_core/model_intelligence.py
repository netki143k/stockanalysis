"""Forward-only diagnostics. All returns are percentages after configured costs."""
import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from stock_core.forward_validation import MARKETS, capture_window_reason, read_jsonl


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def instant(value):
    if isinstance(value, dt.datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            if value.endswith(" UTC"):
                value = value[:-4] + "+00:00"
            parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return parsed if parsed.tzinfo else None


def score_band(score):
    score = number(score)
    return min(9, max(0, int(score // 10))) * 10 if score is not None else None


def calibrated_confidence(market, score, outcomes, now):
    """Estimate positive net return frequency from earlier graded score-band picks."""
    band = score_band(score)
    rows = [r for r in outcomes if r.get("market") == market
            and score_band(r.get("score")) == band and band is not None
            and number(r.get("net_pct")) is not None
            and instant(r.get("graded_at")) is not None and instant(r["graded_at"]) < now]
    # Count distinct sessions to avoid treating correlated stocks as independent days.
    sessions = len({r["date"] for r in rows})
    probability = round(100 * mean(number(r["net_pct"]) > 0 for r in rows), 1) if len(rows) >= 20 and sessions >= 5 else None
    return {"positive_net_probability_pct": probability, "confidence_samples": len(rows),
            "confidence_sessions": sessions, "confidence_band": band}


def _average(values):
    return round(mean(values), 4) if values else None


def _metrics(rows):
    net = [number(r.get("net_pct")) for r in rows if number(r.get("net_pct")) is not None]
    excess = [number(r["net_pct"]) - number(r["benchmark_pct"]) for r in rows
              if number(r.get("net_pct")) is not None and number(r.get("benchmark_pct")) is not None]
    errors = [abs(number(r["predicted_pct"]) - number(r["forecast_actual_pct"])) for r in rows
              if number(r.get("predicted_pct")) is not None and number(r.get("forecast_actual_pct")) is not None]
    return {"signals": len(net), "sessions": len({r["date"] for r in rows}),
            "win_rate_pct": _average([100 * (v > 0) for v in net]),
            "avg_net_pct": _average(net), "avg_excess_pct": _average(excess), "mae_pct": _average(errors)}


def llm_vs_rules(predictions, outcomes, archives):
    """Compare equal-sized picks on complete, pre-open captured universes."""
    grades = {r["id"]: r for r in outcomes}
    groups = defaultdict(list)
    for p in predictions:
        if p.get("quality_status") == "valid":
            groups[(p["market"], p["date"])].append(p)
    sessions = {}
    for archive in archives:
        stamp = instant(archive.get("updated_utc"))
        if not stamp:
            continue
        picks = archive.get("top10", [])
        for market in MARKETS:
            if capture_window_reason(market, stamp):
                continue
            day = stamp.astimezone(ZoneInfo(MARKETS[market][0])).date().isoformat()
            key = (market, day)
            universe = groups.get(key, [])
            if not universe or any(p["id"] not in grades for p in universe):
                continue
            symbols = {str(p.get("symbol", "")).upper() for p in picks
                       if str(p.get("market", "")).lower() == market and p.get("url")
                       and str(p.get("impact", "")).upper() == "BULLISH"}
            by_symbol = {p["symbol"].upper(): p for p in universe}
            if not symbols or not symbols.issubset(by_symbol):
                continue
            # Exclude post-open or future captures from the comparison.
            if any(not instant(p.get("captured_at")) or instant(p["captured_at"]) >=
                   dt.datetime.combine(dt.date.fromisoformat(day), MARKETS[market][1],
                                       ZoneInfo(MARKETS[market][0])) for p in universe):
                continue
            ranked = sorted(universe, key=lambda p: (-float(p["score"]), p["symbol"]))[:len(symbols)]
            ai = [grades[by_symbol[s]["id"]] for s in sorted(symbols)]
            rules = [grades[p["id"]] for p in ranked]
            previous = sessions.get(key)
            if previous is None or stamp < previous[0]:
                sessions[key] = (stamp, {"market": market, "date": day, "picks": len(symbols),
                    "llm_net_pct": _average([r["net_pct"] for r in ai]),
                    "rules_net_pct": _average([r["net_pct"] for r in rules])})
    return [value[1] for _, value in sorted(sessions.items())]


def build_intelligence(predictions, outcomes, archives=(), reviews=None, now=None, capture_health=()):
    now = now or dt.datetime.now(dt.timezone.utc)
    by_id = {p["id"]: p for p in predictions}
    valid = [r for r in outcomes if r.get("id") in by_id and by_id[r["id"]].get("quality_status") == "valid"]
    result = {"updated_utc": now.isoformat(), "markets": {}, "llm_vs_rules": llm_vs_rules(predictions, valid, archives),
              "rules": reviews or {}, "history": [], "signals": [], "forward_rules": [], "price_series": []}
    for market in MARKETS:
        rows = sorted((r for r in valid if r["market"] == market), key=lambda r: (r["date"], r["id"]))
        picks = [p for p in predictions if p.get("market") == market]
        graded_ids = {r["id"] for r in rows}
        pattern_groups = defaultdict(list)
        for row in rows:
            for pattern in set(by_id[row["id"]].get("matched_patterns") or []):
                pattern_groups[pattern].append(row)
        result["forward_rules"].extend({"market": market, "pattern": pattern, **_metrics(group)}
                                       for pattern, group in sorted(pattern_groups.items()))
        weeks, regimes, bands, days = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for row in rows:
            day = dt.date.fromisoformat(row["date"])
            week = day - dt.timedelta(days=day.weekday())
            weeks[str(week)].append(row)
            regimes[by_id[row["id"]].get("market_regime") or "UNKNOWN"].append(row)
            bands[score_band(row.get("score"))].append(row)
            days[row["date"]].append(row)
        dates = sorted(days)
        attempts = sorted((r for r in capture_health if r.get("market") == market),
                          key=lambda r: r.get("recorded_at", ""))
        reasons = defaultdict(int)
        for p in picks:
            if p.get("quality_status") != "valid":
                for reason in str(p.get("quality_reason") or "unknown").split(","):
                    reasons[reason] += 1
        recent = dates[-5:]
        baseline = dates[-25:-5]
        recent_metrics = _metrics([r for d in recent for r in days[d]])
        base_metrics = _metrics([r for d in baseline for r in days[d]])
        delta = (recent_metrics["win_rate_pct"] - base_metrics["win_rate_pct"]
                 if len(recent) == 5 and len(baseline) >= 20 else None)
        calibration = []
        for band, group in sorted(bands.items(), key=lambda item: -1 if item[0] is None else item[0]):
            probabilities = [(number(by_id[r["id"]].get("positive_net_probability_pct")), number(r.get("net_pct")))
                             for r in group]
            pairs = [(p, v) for p, v in probabilities if p is not None and v is not None]
            calibration.append({"score_band": band, **_metrics(group),
                "mean_confidence_pct": _average([p for p, _ in pairs]),
                "brier": _average([((p / 100) - (v > 0)) ** 2 for p, v in pairs])})
        result["markets"][market] = {
            "weekly": [{"week_start": w, **_metrics(group)} for w, group in sorted(weeks.items(), reverse=True)],
            "regimes": {regime: _metrics(group) for regime, group in regimes.items()},
            "calibration": calibration,
            "health": {"captured": len(picks), "excluded": sum(p.get("quality_status") != "valid" for p in picks),
                       "stale_news": sum((number(p.get("newest_news_age_hours")) or 0) > 24 for p in picks),
                       "missing_news_time": sum(p.get("newest_news_age_hours") is None for p in picks),
                       "exclusion_reasons": dict(reasons), "last_capture": attempts[-1] if attempts else None,
                       "pending": sum(p.get("quality_status") == "valid" and p["id"] not in graded_ids for p in picks)},
            "drift": {"recent_minus_baseline_win_pp": round(delta, 2) if delta is not None else None,
                      "alert": delta is not None and delta <= -10,
                      "recent": recent_metrics, "baseline": base_metrics},
        }
        if picks:
            latest = max(p["date"] for p in picks)
            result["signals"].extend({k: p.get(k) for k in (
                "market", "date", "symbol", "score", "rating", "captured_at", "market_regime",
                "positive_net_probability_pct", "confidence_samples", "confidence_sessions",
                "newest_news_age_hours", "explanation", "quality_status", "quality_reason",
                "top_headline", "top_headline_url")} for p in
                sorted((p for p in picks if p["date"] == latest and p.get("quality_status") == "valid"),
                       key=lambda p: -(number(p.get("score")) or 0))[:20])
    result["history"] = [{"market": r["market"], "date": r["date"], "symbol": r["symbol"],
                           "predicted_pct": r.get("predicted_pct"), "actual_pct": r.get("forecast_actual_pct"),
                           "predicted_close": by_id[r["id"]].get("predicted_close"),
                           "actual_close": r.get("actual_close"), "explanation": by_id[r["id"]].get("explanation", "")}
                          for r in sorted(valid, key=lambda r: (r["date"], r["id"]), reverse=True)[:100]]
    series = defaultdict(list)
    for row in valid:
        forecast = number(by_id[row["id"]].get("predicted_close"))
        actual = number(row.get("actual_close"))
        if forecast is not None and actual is not None:
            series[(row["market"], row["symbol"])].append(
                {"date": row["date"], "predicted": forecast, "actual": actual})
    eligible = [(key, sorted(values, key=lambda r: r["date"])[-12:]) for key, values in series.items()
                if len({r["date"] for r in values}) >= 2]
    for (market, symbol), values in sorted(eligible, key=lambda item: item[1][-1]["date"], reverse=True)[:5]:
        result["price_series"].append({"market": market, "symbol": symbol, "values": values})
    return result


def write_intelligence(root=Path(".")):
    root = Path(root)
    archives, reviews = [], {}
    paths = sorted((root / "data").glob("llm_top10_news_*.json"))
    paths += sorted((root / "data").glob("llm_forward_*.json"))
    for path in paths:
        try:
            archives.append(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            continue
    for market, folder in (("india", "data"), ("us", "data_us")):
        path = root / folder / "suggested_rules_review.json"
        if path.exists():
            try:
                reviews[market] = json.loads(path.read_text(encoding="utf-8")).get("suggestions", [])
            except (ValueError, OSError):
                reviews[market] = []
    result = build_intelligence(read_jsonl(root / "data/forward_predictions.jsonl"),
                                read_jsonl(root / "data/forward_outcomes.jsonl"), archives, reviews,
                                capture_health=read_jsonl(root / "data/capture_health.jsonl"))
    # Historical training statistics are useful even before the forward ledger
    # has any valid captures. Keep them separate from forward performance.
    result["historical_rules"] = {}
    for market, folder in (("india", "data"), ("us", "data_us")):
        path = root / folder / "learned_rules.json"
        try:
            book = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (ValueError, OSError):
            book = {}
        rules = [r for r in book.get("rules", []) if isinstance(r, dict)]
        result["historical_rules"][market] = {
            "generated_at": book.get("generated_at"), "total_rules": len(rules),
            "total_events": book.get("total_events"), "total_companies": book.get("total_companies"),
            "rules": sorted(rules, key=lambda r: (-(number(r.get("samples")) or 0),
                                                  str(r.get("category", "")),
                                                  str(r.get("sentiment_bucket", "")))),
        }
    feedback_path = root / "docs/daily_sentiment_rules.json"
    try:
        feedback_rules = json.loads(feedback_path.read_text(encoding="utf-8")).get("rules", []) if feedback_path.exists() else []
    except (ValueError, OSError):
        feedback_rules = []
    feedback_outcomes = read_jsonl(root / "data/daily_sentiment_outcomes.jsonl")
    result["daily_sentiment"] = {
        "rules": feedback_rules,
        "outcomes": sorted(feedback_outcomes, key=lambda r: (r.get("date", ""), r.get("id", "")), reverse=True)[:100],
        "total_outcomes": len(feedback_outcomes),
    }
    path = root / "docs/model_intelligence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
