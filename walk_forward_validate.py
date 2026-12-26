"""Exploratory expanding-window validation of historical category forecasts.

Only pre-open published articles are used. Historical feed timestamps do not
prove when an article was actually available to this system.
"""
import argparse
from pathlib import Path

import pandas as pd

from stock_core.forward_validation import MARKETS


def prepare_events(frame, market):
    zone, opening, _, _, _ = MARKETS[market]
    published_col = "published_ist" if market == "india" else "published_et"
    required = {"symbol", "day0_date", published_col, "category", "sentiment_bucket", "ret_1d_pct"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    data = frame.copy()
    data["date"] = pd.to_datetime(data["day0_date"], errors="coerce").dt.normalize()
    published = pd.to_datetime(data[published_col], errors="coerce", utc=True, format="mixed")
    session_open = data["date"].dt.tz_localize(zone) + pd.Timedelta(
        hours=opening.hour, minutes=opening.minute)
    data["actual"] = pd.to_numeric(data["ret_1d_pct"], errors="coerce")
    data = data[published.notna() & (published < session_open)].copy()
    data = data.dropna(subset=["date", "symbol", "category", "sentiment_bucket", "actual"])
    data["symbol"] = data["symbol"].astype(str).str.strip().str.upper()
    data = data[data["symbol"].ne("")]
    # Each stock-day contributes once to each category during training.
    return data.sort_values("date", kind="stable").drop_duplicates(
        ["date", "symbol", "category", "sentiment_bucket"])


def validate(data, min_train_months=6, min_samples=10):
    if data.empty:
        return pd.DataFrame()
    first = data["date"].min().to_period("M").start_time
    last = data["date"].max().to_period("M").start_time
    start = first + pd.DateOffset(months=min_train_months)
    outputs = []
    while start <= last:
        end = start + pd.DateOffset(months=1)
        train = data[data["date"] < start]
        test = data[(data["date"] >= start) & (data["date"] < end)].copy()
        if not train.empty and not test.empty:
            groups = train.groupby(["category", "sentiment_bucket"])["actual"].agg(["mean", "count"])
            means = groups.loc[groups["count"] >= min_samples, "mean"].to_dict()
            baseline = float(train["actual"].mean())
            test["predicted"] = [means.get((c, b), baseline)
                                 for c, b in zip(test["category"], test["sentiment_bucket"])]
            # One forecast per stock-day, independent of article count.
            daily = test.groupby(["date", "symbol"], as_index=False).agg(
                predicted=("predicted", "mean"), actual=("actual", "mean"))
            daily["baseline"] = baseline
            daily["fold"] = start.strftime("%Y-%m")
            daily["final_holdout"] = start == last
            outputs.append(daily)
        start = end
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-train-months", type=int, default=6)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--output-dir", default="reports/walk_forward")
    args = parser.parse_args()
    if args.min_train_months < 1 or args.min_samples < 1:
        parser.error("Training months and minimum samples must be positive")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for market, directory in (("india", "data"), ("us", "data_us")):
        data = prepare_events(pd.read_csv(Path(directory) / "historical_events.csv"), market)
        results = validate(data, args.min_train_months, args.min_samples)
        results.to_csv(out / f"{market}_forecasts.csv", index=False)
        if results.empty:
            continue
        for fold, rows in results.groupby("fold"):
            summaries.append({
                "market": market, "fold": fold, "final_holdout": bool(rows["final_holdout"].iloc[0]),
                "stock_days": len(rows),
                "mae_pct": (rows["actual"] - rows["predicted"]).abs().mean(),
                "baseline_mae_pct": (rows["actual"] - rows["baseline"]).abs().mean(),
                "direction_accuracy_pct": ((rows["predicted"] > 0) == (rows["actual"] > 0)).mean() * 100,
            })
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False) if not summary.empty else "Not enough historical data.")


if __name__ == "__main__":
    main()
