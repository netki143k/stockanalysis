"""Join frozen pre-market forecasts to later observed closing prices."""
import csv
import datetime as dt
import math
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


def previous_session_with_references(predictions, outcomes, now, data_dir=Path("data")):
    """Show labeled replay references for markets without a completed capture.

    Replay rows never enter the forward ledger or accuracy statistics.
    """
    rows = previous_session_rows(predictions, outcomes, now)
    captured_markets = {row["market"] for row in rows}
    data_dir = Path(data_dir)
    sources = {"india": data_dir / "realtime_30d_test.csv",
               "us": data_dir.parent / "data_us" / "realtime_backtest_results.csv"}

    def number(value):
        try:
            result = float(value)
            return result if math.isfinite(result) else None
        except (TypeError, ValueError):
            return None

    for market, source in sources.items():
        if market in captured_markets or not source.exists():
            continue
        zone, _, closing, _, _ = MARKETS[market]
        candidates = []
        with source.open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream):
                try:
                    day = dt.date.fromisoformat(record.get("date", ""))
                except ValueError:
                    continue
                end = dt.datetime.combine(day, closing, ZoneInfo(zone)) + dt.timedelta(minutes=20)
                if day.weekday() >= 5 or now < end or not record.get("symbol"):
                    continue
                candidates.append((day, record))
        if not candidates:
            continue
        latest = max(day for day, _ in candidates)
        seen_symbols = set()
        for day, record in candidates:
            symbol = record["symbol"].strip().upper()
            if day != latest or symbol in seen_symbols:
                continue
            seen_symbols.add(symbol)
            previous = number(record.get("prev_day_close"))
            actual = number(record.get("day0_close"))
            move = number(record.get("pred_1d_pct"))
            forecast = round(previous * (1 + move / 100), 4) if previous and move is not None else None
            error = round(forecast - actual, 4) if forecast is not None and actual else None
            rows.append({
                "date": day.isoformat(), "market": market, "symbol": symbol,
                "company_name": record.get("company_name", ""), "currency": "INR" if market == "india" else "USD",
                "status": "REPLAY_REFERENCE", "rating": record.get("rating") or record.get("signal"),
                "score": number(record.get("score")), "captured_at": None, "reference_close": previous,
                "predicted_pct": move, "predicted_close": forecast, "actual_close": actual,
                "actual_close_change_pct": number(record.get("actual_1d_pct")), "price_error": error,
                "absolute_error_pct": round(abs(error) / actual * 100, 4) if error is not None else None,
                "top_headline": record.get("headline") or record.get("title", ""),
                "filter_note": "Historical replay; original pre-market capture unverified.",
                "quality_reason": "reference_only",
            })
    return sorted(rows, key=lambda r: (r["market"], -(r.get("score") or 0), r["symbol"]))


def write_previous_session_report(predictions_path, outcomes_path, output_path, now):
    rows = previous_session_with_references(read_jsonl(predictions_path), read_jsonl(outcomes_path), now,
                                            Path(predictions_path).parent)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PRICE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows
