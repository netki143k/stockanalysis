"""Publish ledger snapshots to an explicitly configured Google spreadsheet."""
import datetime as dt
import json
import os
from pathlib import Path
from urllib.parse import quote

from stock_core.display_time import format_ist
from stock_core.forward_validation import read_jsonl
from stock_core.price_report import PRICE_COLUMNS, previous_session_with_references, price_report_rows
from stock_core.news_evidence import NEWS_COLUMNS, news_link_rows

PREDICTION_COLUMNS = ("id", "market", "date", "symbol", "captured_at", "rules_hash",
                      "score", "rating", "predicted_pct", "currency", "reference_close", "predicted_close",
                      "code_hash", "quality_status", "quality_reason",
                      "momentum_5d_pct", "sentiment", "top_headline", "top_headline_url")
OUTCOME_COLUMNS = ("id", "market", "date", "symbol", "rating", "score", "predicted_pct",
                   "forecast_actual_pct", "gross_pct", "net_pct", "benchmark_pct",
                   "cost_pct", "graded_at", "previous_close", "session_open", "actual_close")


def main():
    spreadsheet = os.environ.get("GOOGLE_SHEETS_SPREADSHEET_ID", "").strip()
    credentials = os.environ.get("GOOGLE_SHEETS_SERVICE_ACCOUNT_JSON", "").strip()
    if not spreadsheet or not credentials:
        print("Google Sheets sync skipped. Configure the spreadsheet ID and service account JSON.")
        return

    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account

    account = service_account.Credentials.from_service_account_info(
        json.loads(credentials), scopes=["https://www.googleapis.com/auth/spreadsheets"])
    session = AuthorizedSession(account)
    base = "https://sheets.googleapis.com/v4/spreadsheets/" + quote(spreadsheet, safe="")
    metadata = session.get(base, params={"fields": "sheets.properties"}, timeout=60)
    metadata.raise_for_status()
    tabs = {s["properties"]["title"]: s["properties"] for s in metadata.json().get("sheets", [])}
    names = ("StockAnalysis_Predictions", "StockAnalysis_Outcomes", "StockAnalysis_Summary",
             "StockAnalysis_Comparisons", "StockAnalysis_PriceReport", "StockAnalysis_PreviousSession",
             "StockAnalysis_NewsLinks", "StockAnalysis_WeeklyAccuracy", "StockAnalysis_Confidence",
             "StockAnalysis_Regimes", "StockAnalysis_RuleTracker", "StockAnalysis_AIComparison",
             "StockAnalysis_DataHealth", "StockAnalysis_Signals", "StockAnalysis_ForwardRules",
             "StockAnalysis_DailyTop10India", "StockAnalysis_DailyTop10US", "StockAnalysis_DailyTop10History",
             "StockAnalysis_SentimentOutcomes", "StockAnalysis_SentimentRules")
    requests = [{"addSheet": {"properties": {"title": name}}} for name in names if name not in tabs]
    if requests:
        response = session.post(base + ":batchUpdate", json={"requests": requests}, timeout=60)
        response.raise_for_status()
        metadata = session.get(base, params={"fields": "sheets.properties"}, timeout=60)
        metadata.raise_for_status()
        tabs = {s["properties"]["title"]: s["properties"] for s in metadata.json()["sheets"]}

    def table(path, columns):
        return [list(columns)] + [[row.get(c) if row.get(c) is not None else "" for c in columns]
                                 for row in read_jsonl(path)]

    summary_path = Path("docs/forward_validation.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    metrics = ("captured", "graded", "buy_count", "buy_net_win_rate_pct",
               "buy_avg_net_pct", "buy_avg_excess_pct", "mae_pct")
    comparison_path = Path("docs/forward_comparison.json")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.exists() else {}
    comparison_columns = ("sessions", "avg_net_pct", "avg_excess_pct", "excess_vs_champion_pct",
                          "paired_95pct_interval")
    comparison_rows = [["market", "model", *comparison_columns]]
    for market, models in comparison.get("markets", {}).items():
        for model, values in models.items():
            comparison_rows.append([market, model, *[
                json.dumps(values[c]) if isinstance(values.get(c), list) else
                (values.get(c) if values.get(c) is not None else "") for c in comparison_columns]])
    predictions = read_jsonl("data/forward_predictions.jsonl")
    outcomes = read_jsonl("data/forward_outcomes.jsonl")
    prices = price_report_rows(predictions, outcomes)
    previous = previous_session_with_references(predictions, outcomes, dt.datetime.now(dt.timezone.utc))
    news = news_link_rows(predictions)
    tables = {
        names[0]: table("data/forward_predictions.jsonl", PREDICTION_COLUMNS),
        names[1]: table("data/forward_outcomes.jsonl", OUTCOME_COLUMNS),
        names[2]: [["market", *metrics]] + [
            [market, *[values.get(m) if values.get(m) is not None else "" for m in metrics]]
            for market, values in summary.get("markets", {}).items()],
        names[3]: comparison_rows,
        names[4]: [list(PRICE_COLUMNS)] + [
            [row.get(c) if row.get(c) is not None else "" for c in PRICE_COLUMNS] for row in prices],
        names[5]: [list(PRICE_COLUMNS)] + [
            [row.get(c) if row.get(c) is not None else "" for c in PRICE_COLUMNS] for row in previous],
        names[6]: [list(NEWS_COLUMNS)] + [
            [row.get(c) if row.get(c) is not None else "" for c in NEWS_COLUMNS] for row in news],
    }
    intelligence_path = Path("docs/model_intelligence.json")
    intelligence = json.loads(intelligence_path.read_text(encoding="utf-8")) if intelligence_path.exists() else {}
    markets = intelligence.get("markets", {})

    def records(columns, rows):
        return [list(columns)] + [[row.get(c) if row.get(c) is not None else "" for c in columns] for row in rows]

    tables[names[7]] = records(("market", "week_start", "signals", "sessions", "win_rate_pct", "avg_net_pct",
                               "avg_excess_pct", "mae_pct"),
                              [{**r, "market": m} for m, v in markets.items() for r in v.get("weekly", [])])
    tables[names[8]] = records(("market", "score_band", "signals", "sessions", "mean_confidence_pct",
                               "win_rate_pct", "brier"),
                              [{**r, "market": m} for m, v in markets.items() for r in v.get("calibration", [])])
    tables[names[9]] = records(("market", "regime", "signals", "sessions", "win_rate_pct", "avg_net_pct",
                               "avg_excess_pct"),
                              [{**r, "market": m, "regime": k} for m, v in markets.items()
                               for k, r in v.get("regimes", {}).items()])
    tables[names[10]] = records(("market", "pattern", "samples", "passed", "reason", "holdout_samples",
                                "holdout_excess_pct"),
                               [{**r, "market": m} for m, rows in intelligence.get("rules", {}).items() for r in rows])
    tables[names[11]] = records(("market", "date", "picks", "llm_net_pct", "rules_net_pct"),
                               intelligence.get("llm_vs_rules", []))
    tables[names[12]] = records(("market", "captured", "excluded", "pending", "stale_news", "missing_news_time",
                                "recent_minus_baseline_win_pp", "alert", "last_status", "last_capture_ist"),
                               [{**v.get("health", {}), **v.get("drift", {}), "market": m,
                                 "last_status": (v.get("health", {}).get("last_capture") or {}).get("status"),
                                 "last_capture_ist": format_ist((v.get("health", {}).get("last_capture") or {}).get("recorded_at") or "")}
                                for m, v in markets.items()])
    tables[names[13]] = records(("market", "date", "symbol", "score", "rating", "captured_at", "market_regime",
                                "positive_net_probability_pct", "confidence_samples", "confidence_sessions",
                                "newest_news_age_hours", "explanation", "quality_status", "quality_reason"),
                               intelligence.get("signals", []))
    tables[names[14]] = records(("market", "pattern", "signals", "sessions", "win_rate_pct", "avg_net_pct",
                                "avg_excess_pct"), intelligence.get("forward_rules", []))
    daily_columns = ("date", "market", "rank", "symbol", "company_name", "rating", "score", "currency",
                     "reference_close", "predicted_pct", "predicted_close", "headline", "url", "published_at",
                     "explanation", "generated_at", "validation", "category", "sentiment", "base_score",
                     "sentiment_adjustment", "selection_type", "forecast_status")

    def daily_rows(payload):
        return [{**row, **{k: payload.get(k) for k in ("date", "market", "generated_at", "validation")}}
                for row in payload.get("top10", []) if isinstance(row, dict)]

    for index, market in ((15, "india"), (16, "us")):
        path = Path(f"docs/daily_top10_{market}.json")
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        tables[names[index]] = records(daily_columns, daily_rows(payload))
    history = []
    for path in sorted(Path("data").glob("daily_top10_*.json"), reverse=True):
        history.extend(daily_rows(json.loads(path.read_text(encoding="utf-8"))))
    tables[names[17]] = records(daily_columns, history)
    feedback_rows = [{**r, "patterns_json": json.dumps(r.get("patterns", []), ensure_ascii=False)}
                     for r in read_jsonl("data/daily_sentiment_outcomes.jsonl")]
    tables[names[18]] = records(("market", "date", "symbol", "category", "sentiment", "url", "reference_close",
                                 "actual_close", "predicted_pct", "actual_pct", "benchmark_pct", "excess_net_pct",
                                 "generated_at", "graded_at", "patterns_json"), feedback_rows)
    sentiment_path = Path("docs/daily_sentiment_rules.json")
    sentiment_rules = json.loads(sentiment_path.read_text(encoding="utf-8")) if sentiment_path.exists() else {}
    tables[names[19]] = records(("market", "category", "sentiment", "samples", "sessions", "train_sessions",
                                 "holdout_sessions", "train_excess_pct", "holdout_excess_pct",
                                 "score_adjustment", "status"), sentiment_rules.get("rules", []))
    # Convert timestamps only at the presentation boundary. The ledgers retain
    # their timezone-aware originals for grading and deduplication.
    timestamp_columns = {"captured_at", "graded_at", "published_at", "generated_at"}
    for values in tables.values():
        for index, column in enumerate(values[0]):
            if column in timestamp_columns:
                values[0][index] = column + "_ist"
                for row in values[1:]:
                    if row[index]:
                        row[index] = format_ist(row[index])
    for name, values in tables.items():
        # Expand dedicated tabs before writing large ledgers.
        grid = tabs[name]["gridProperties"]
        rows, cols = max(len(values), grid["rowCount"]), max(len(values[0]), grid["columnCount"])
        if rows != grid["rowCount"] or cols != grid["columnCount"]:
            response = session.post(base + ":batchUpdate", json={"requests": [{"updateSheetProperties": {
                "properties": {"sheetId": tabs[name]["sheetId"], "gridProperties": {
                    "rowCount": rows, "columnCount": cols}},
                "fields": "gridProperties.rowCount,gridProperties.columnCount"}}]}, timeout=60)
            response.raise_for_status()
        target = quote("'" + name + "'!A1", safe="")
        response = session.put(base + "/values/" + target, params={"valueInputOption": "RAW"},
                               json={"values": values}, timeout=120)
        response.raise_for_status()
        # Remove obsolete generated rows when a previous-session snapshot shrinks.
        # Limit the clear to the columns managed by this exporter.
        if len(values) < rows:
            last_column = chr(ord("A") + len(values[0]) - 1)
            remainder = quote(f"'{name}'!A{len(values) + 1}:{last_column}{rows}", safe="")
            response = session.post(base + "/values/" + remainder + ":clear", json={}, timeout=60)
            response.raise_for_status()
    print("Google Sheets snapshots updated.")


if __name__ == "__main__":
    main()
