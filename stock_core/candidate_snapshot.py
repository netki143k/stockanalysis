"""Build the dashboard's canonical candidates from the latest enrichment."""
import json
from pathlib import Path


def candidate_snapshot(enrichment, report_dates):
    markets = {"india": [], "us": []}
    for symbol, row in (enrichment.get("stocks") or {}).items():
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or symbol).strip().upper()
        market = str(row.get("market") or "").strip().lower()
        if not symbol:
            continue
        bucket = "india" if market == "india" or symbol.endswith((".NS", ".BO")) else "us"
        markets[bucket].append({**row, "symbol": symbol})
    for rows in markets.values():
        rows.sort(key=lambda r: (-(r.get("composite_score_0_100") or 0), r["symbol"]))
    return {**markets, "source_report_dates": dict(report_dates),
            "updated_utc": enrichment.get("updated_utc")}


def write_candidate_snapshot(docs_dir, enrichment, report_dates):
    result = candidate_snapshot(enrichment, report_dates)
    path = Path(docs_dir) / "enriched_candidates.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
