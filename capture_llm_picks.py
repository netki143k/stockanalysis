"""Capture optional Gemini picks before the same market opens for fair comparison."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from llm_top10_news import allowed_evidence, call_gemini, format_all_stocks, load_json, summarize_rules, validate_picks
from stock_core.forward_validation import MARKETS, capture_window_reason


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("market", choices=MARKETS)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    market = args.market
    now = dt.datetime.now(dt.timezone.utc)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or capture_window_reason(market, now):
        print("Gemini comparison skipped: API key unavailable or pre-open window closed.")
        return
    day = now.astimezone(ZoneInfo(MARKETS[market][0])).date()
    report = args.report_dir / f"premarket_report_{day}.csv"
    output = Path("data") / f"llm_forward_{market}_{day}.json"
    if output.exists() or not report.exists():
        print("Gemini comparison skipped: snapshot already exists or report is missing.")
        return
    folder = Path("data" if market == "india" else "data_us")
    rules = summarize_rules(load_json(folder / "learned_rules.json", {}))
    regime = load_json(args.report_dir / "market_regime.json", {})
    lines = format_all_stocks(report, "India" if market == "india" else "US",
                              "INR" if market == "india" else "USD",
                              "last_close_inr" if market == "india" else "last_close_usd")
    picks = call_gemini(key, day, lines if market == "india" else [],
                        lines if market == "us" else [], rules if market == "india" else "Unavailable",
                        rules if market == "us" else "Unavailable",
                        regime if market == "india" else {}, regime if market == "us" else {})
    picks = validate_picks(picks, {market.upper(): allowed_evidence(report)})
    finished = dt.datetime.now(dt.timezone.utc)
    if not picks or capture_window_reason(market, finished) or finished.astimezone(ZoneInfo(MARKETS[market][0])).date() != day:
        print("Gemini comparison skipped: no grounded picks or response arrived after the window.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"date": str(day), "updated_utc": finished.isoformat(), "top10": picks}, indent=2),
                      encoding="utf-8")
    print(f"Saved pre-open Gemini comparison: {output}")


if __name__ == "__main__":
    main()
