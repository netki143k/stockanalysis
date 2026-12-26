"""Join frozen pre-market forecasts to later observed closing prices."""
import csv
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

from stock_core.forward_validation import MARKETS, read_jsonl

PRICE_COLUMNS = (
    "date", "market", "symbol", "company_name", "sector", "currency", "status", "rating", "score",
    "captured_at", "reference_close", "predicted_pct", "predicted_close",
    "previous_close", "session_open", "actual_close", "actual_close_change_pct",
    "price_error", "absolute_error_pct", "top_headline", "top_headline_url", "filter_note", "quality_reason",
)


def price_report_rows(predictions, outcomes):
    grades = {r["id"]: r for r in outcomes}
    rows = []
    for prediction in predictions:
        outcome = grades.get(prediction["id"], {})
        actual = outcome.get("actual_close")
        forecast = prediction.get("predicted_close")
        error = forecast - actual if forecast is not None and actual else None
        status = ("EXCLUDED" if prediction.get("quality_status") != "valid"
                  else "VALIDATED" if actual is not None
                  else "PRICE_UNAVAILABLE" if outcome else "PENDING")
        rows.append({
            **{key: prediction.get(key) for key in
               ("date", "market", "symbol", "company_name", "sector", "currency", "rating", "score", "captured_at",
                "top_headline", "top_headline_url", "filter_note",
                "reference_close", "predicted_pct", "predicted_close", "quality_reason")},
            "status": status,
            "previous_close": outcome.get("previous_close"),
            "session_open": outcome.get("session_open"),
            "actual_close": actual,
            "actual_close_change_pct": outcome.get("forecast_actual_pct"),
            "price_error": round(error, 4) if error is not None else None,
            "absolute_error_pct": round(abs(error) / actual * 100, 4) if error is not None else None,
        })
    return sorted(rows, key=lambda r: (r["date"], r["market"], r["symbol"]), reverse=True)


def write_price_report(predictions_path, outcomes_path, output_path):
    rows = price_report_rows(read_jsonl(predictions_path), read_jsonl(outcomes_path))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PRICE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def previous_session_rows(predictions, outcomes, now):
    """Latest completed recommendation session per market, including holidays."""
    if now.tzinfo is None:
        raise ValueError("A timezone-aware timestamp is required")
    candidates = []
    latest = {}
    for row in price_report_rows(predictions, outcomes):
        market = row["market"]
        if market not in MARKETS or row["status"] == "EXCLUDED":
            continue
        zone, _, closing, _, _ = MARKETS[market]
        local = now.astimezone(ZoneInfo(zone))
        day = dt.date.fromisoformat(row["date"])
        end = dt.datetime.combine(day, closing, ZoneInfo(zone)) + dt.timedelta(minutes=20)
        if day > local.date() or now < end:
            continue
        latest[market] = max(latest.get(market, day), day)
        candidates.append((market, day, row))
    rows = [row for market, day, row in candidates if latest[market] == day]
    return sorted(rows, key=lambda r: (r["market"], -(r["score"] or 0), r["symbol"]))


def write_previous_session_report(predictions_path, outcomes_path, output_path, now):
    rows = previous_session_rows(read_jsonl(predictions_path), read_jsonl(outcomes_path), now)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PRICE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows
