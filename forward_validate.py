"""Capture or grade forward predictions without changing the scoring scripts."""
from stock_core.display_time import format_ist
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from stock_core.forward_validation import (
    MARKETS, append_unique, capture_rows, capture_window_reason, code_version, has_session_capture, model_version, read_jsonl, session_outcome,
)
from stock_core.forward_comparison import compare_models
from stock_core.price_report import write_previous_session_report, write_price_report
from stock_core.news_evidence import write_news_links
from stock_core.model_intelligence import calibrated_confidence, write_intelligence

PREDICTIONS = Path("data/forward_predictions.jsonl")
OUTCOMES = Path("data/forward_outcomes.jsonl")
PRICE_REPORT = Path("data/forward_price_report.csv")
PREVIOUS_REPORT = Path("data/previous_session_report.csv")


def refresh_price_reports(now):
    write_price_report(PREDICTIONS, OUTCOMES, PRICE_REPORT)
    write_previous_session_report(PREDICTIONS, OUTCOMES, PREVIOUS_REPORT, now)
    write_news_links(PREDICTIONS, Path("data/forward_news_links.csv"))


def capture(market, report_dir=None):
    zone = ZoneInfo(MARKETS[market][0])
    now = dt.datetime.now(dt.timezone.utc)
    reason = capture_window_reason(market, now)
    if reason:
        print(f"[{market}] Capture rejected: {reason}. Current time {format_ist(now)}. "
              "Only same-day weekday predictions completed before the exchange opens can be graded.")
        return False
    day = now.astimezone(zone).date()
    directory = Path("data" if market == "india" else "data_us")
    report = (Path(report_dir) if report_dir else directory) / f"premarket_report_{day}.csv"
    if not report.exists():
        print(f"[{market}] Capture failed: expected report {report} was not produced.")
        return False
    with report.open(encoding="utf-8-sig", newline="") as stream:
        rows = capture_rows(market, day, csv.DictReader(stream),
                            model_version(directory / "learned_rules.json"), now, code_version(market))
    prior_outcomes = read_jsonl(OUTCOMES)
    for row in rows:
        row.update(calibrated_confidence(market, row["score"], prior_outcomes, now))
    count = append_unique(PREDICTIONS, rows, "id")
    refresh_price_reports(now)
    write_intelligence()
    valid = sum(r["quality_status"] == "valid" for r in rows)
    print(f"[{market}] Recorded {count} new predictions; {valid}/{len(rows)} quality-valid")
    if not rows:
        print(f"[{market}] Capture failed: report has no usable symbol rows; time={format_ist(now)}")
    if valid < len(rows):
        reasons = sorted({r["quality_reason"] for r in rows if r["quality_reason"]})
        print(f"[{market}] Excluded from grading: {', '.join(reasons)}")
    if rows and not valid:
        print(f"[{market}] Capture failed: all rows were excluded. Check price, news and score availability.")
    return valid > 0


def price_maps(symbols, start, end):
    import yfinance as yf

    result = {symbol: {} for symbol in symbols}
    try:
        frame = yf.download(symbols, start=str(start), end=str(end), group_by="ticker",
                            auto_adjust=False, progress=False)
        if frame.empty:
            return result
        for symbol in symbols:
            try:
                part = frame[symbol] if getattr(frame.columns, "nlevels", 1) > 1 else frame
                result[symbol] = {index.date(): (row["Open"], row["Close"])
                                  for index, row in part.iterrows()}
            except (KeyError, TypeError):
                continue
    except Exception as exc:
        print(f"Price data unavailable: {exc}")
    return result


def grade():
    predictions = read_jsonl(PREDICTIONS)
    graded = {row["id"] for row in read_jsonl(OUTCOMES)}
    now = dt.datetime.now(dt.timezone.utc)
    pending = [p for p in predictions if p["id"] not in graded
               and p.get("quality_status") == "valid"
               and dt.date.fromisoformat(p["date"]) <= now.date()]
    results = []
    cache = {}
    if pending:
        start = min(dt.date.fromisoformat(p["date"]) for p in pending) - dt.timedelta(days=10)
        end = max(dt.date.fromisoformat(p["date"]) for p in pending) + dt.timedelta(days=1)
        symbols = sorted({p["symbol"] for p in pending} |
                         {MARKETS[p["market"]][3] for p in pending})
        for offset in range(0, len(symbols), 100):
            cache.update(price_maps(symbols[offset:offset + 100], start, end))
    for p in pending:
        day = dt.date.fromisoformat(p["date"])
        benchmark = MARKETS[p["market"]][3]
        outcome = session_outcome(p, cache.get(p["symbol"], {}), cache.get(benchmark, {}), now)
        if outcome is not None:
            results.append(outcome)
    append_unique(OUTCOMES, results, "id")
    write_validation_summary(now)


def write_validation_summary(now=None):
    """Rebuild derived reports from the local ledger without downloading prices."""
    now = now or dt.datetime.now(dt.timezone.utc)
    predictions = read_jsonl(PREDICTIONS)
    refresh_price_reports(now)
    outcomes = read_jsonl(OUTCOMES)
    summary = {"updated_utc": now.isoformat(), "markets": {}}
    for market in MARKETS:
        rows = [r for r in outcomes if r["market"] == market]
        buys = [r for r in rows if r["rating"] in ("BUY", "STRONG BUY")]
        def average(values):
            return round(sum(values) / len(values), 4) if values else None
        errors = [abs(r["predicted_pct"] - r["forecast_actual_pct"]) for r in rows
                  if r["predicted_pct"] is not None and r.get("forecast_actual_pct") is not None]
        summary["markets"][market] = {
            "captured": sum(p["market"] == market for p in predictions),
            "quality_excluded": sum(p["market"] == market and p.get("quality_status") != "valid"
                                    for p in predictions),
            "graded": len(rows), "buy_count": len(buys),
            "buy_net_win_rate_pct": average([100.0 * (r["net_pct"] > 0) for r in buys]),
            "buy_avg_net_pct": average([r["net_pct"] for r in buys]),
            "buy_avg_excess_pct": average([r["net_pct"] - r["benchmark_pct"] for r in buys]),
            "mae_pct": average(errors),
        }
    path = Path("docs/forward_validation.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    comparison = compare_models(predictions, outcomes)
    comparison["updated_utc"] = now.isoformat()
    Path("docs/forward_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    write_intelligence()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("market", choices=MARKETS)
    cap.add_argument("--report-dir")
    window = sub.add_parser("check-window")
    window.add_argument("market", choices=MARKETS)
    status = sub.add_parser("capture-status")
    status.add_argument("market", choices=MARKETS)
    health = sub.add_parser("record-health")
    health.add_argument("market", choices=MARKETS)
    health.add_argument("status", choices=("success", "failure", "skipped_window"))
    health.add_argument("--run-id", required=True)
    sub.add_parser("grade")
    args = parser.parse_args()
    if args.command == "capture-status":
        now = dt.datetime.now(dt.timezone.utc)
        print("true" if has_session_capture(read_jsonl(PREDICTIONS), args.market, now) else "false")
        raise SystemExit(0)
    if args.command == "record-health":
        append_unique(Path("data/capture_health.jsonl"), [{
            "id": f"{args.market}:{args.run_id}", "market": args.market, "status": args.status,
            "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }], "id")
        write_intelligence()
        raise SystemExit(0)
    if args.command == "check-window":
        import sys
        now = dt.datetime.now(dt.timezone.utc)
        reason = capture_window_reason(args.market, now)
        print(f"[{args.market}] {format_ist(now)}: {reason or 'capture window open'}", file=sys.stderr)
        print("false" if reason else "true")
        raise SystemExit(0)
    if args.command == "capture":
        raise SystemExit(0 if capture(args.market, args.report_dir) else 1)
    grade()
