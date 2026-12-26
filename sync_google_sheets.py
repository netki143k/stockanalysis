"""Publish ledger snapshots to an explicitly configured Google spreadsheet."""
import datetime as dt
import json
import os
from pathlib import Path
from urllib.parse import quote

from stock_core.display_time import format_ist
from stock_core.forward_validation import read_jsonl
from stock_core.price_report import PRICE_COLUMNS, previous_session_rows, price_report_rows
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
             "StockAnalysis_NewsLinks")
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
    previous = previous_session_rows(predictions, outcomes, dt.datetime.now(dt.timezone.utc))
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
    # Convert timestamps only at the presentation boundary. The ledgers retain
    # their timezone-aware originals for grading and deduplication.
    timestamp_columns = {"captured_at", "graded_at", "published_at"}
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
