"""
Fast, resumable Phase 1 Rule Discovery for 1,000+ stocks (India NSE or US NYSE/NASDAQ).
-------------------------------------------------------------------------------------
Uses:
  - Batch yfinance downloads (chunks of 50 symbols)
  - Concurrent Google News RSS workers (quarterly windows for 4x speed across 365 days)
  - Incremental CSV checkpointing every chunk (safe to resume anytime)
  - Exports historical_events.csv and learned_rules.json

Usage:
  python run_phase1_1000.py --market india --universe data/nse_universe_1000plus.csv --days 365
  python run_phase1_1000.py --market us    --universe data_us/us_universe_1000plus.csv --days 365
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

EVENT_COLUMNS = (
    "symbol", "sector", "event_date", "prev_day_close", "day0_close", "category",
    "sentiment", "sentiment_bucket", "ret_1d_pct", "ret_3d_pct", "abn_1d_pct", "headline",
)


def normalize_event_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept historical Phase 1 files without losing their source columns."""
    out = frame.copy()
    for target, aliases in (("event_date", ("day0_date", "date")),
                            ("headline", ("title",))):
        if target not in out:
            out[target] = pd.NA
        for alias in aliases:
            if alias in out:
                out[target] = out[target].combine_first(out[alias])
    return out


def prepare_event_checkpoint(path: Path) -> List[str]:
    """Align old and new CSV layouts before appending any rows."""
    if not path.exists():
        return list(EVENT_COLUMNS)
    old = pd.read_csv(path)
    normalized = normalize_event_columns(old)
    columns = list(normalized.columns) + [c for c in EVENT_COLUMNS if c not in normalized]
    normalized = normalized.reindex(columns=columns)
    if not normalized.equals(old):
        # Write beside the checkpoint and replace only after a complete write.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                             dir=path.parent, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                normalized.to_csv(stream, index=False)
            temporary.replace(path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return columns


def save_event_chunk(path: Path, records: List[Dict], columns: List[str], write_header: bool) -> List[str]:
    """Write rows in checkpoint order, including legacy date and title aliases."""
    frame = normalize_event_columns(pd.DataFrame(records))
    if write_header:
        columns = list(dict.fromkeys([*EVENT_COLUMNS, *frame.columns]))
    for alias, source in (("day0_date", "event_date"), ("title", "headline")):
        if alias in columns and alias not in frame:
            frame[alias] = frame[source]
    frame.reindex(columns=columns).to_csv(
        path, mode="w" if write_header else "a", header=write_header, index=False
    )
    return columns


def build_windows(days: int, step_days: int = 90) -> List[Tuple[dt.date, dt.date]]:
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    out = []
    cur = start
    while cur < end:
        nxt = min(end, cur + dt.timedelta(days=step_days))
        out.append((cur, nxt))
        cur = nxt
    return out


def fetch_rss_window(
    company_name: str,
    symbol: str,
    after_date: dt.date,
    before_date: dt.date,
    tz: dt.tzinfo,
    market: str,
    max_items: int = 15,
    retries: int = 2,
) -> List[Dict]:
    if market == "india":
        q = f'"{company_name}" stock OR share OR NSE after:{after_date.isoformat()} before:{before_date.isoformat()}'
        locale = "hl=en-IN&gl=IN&ceid=IN:en"
    else:
        clean_sym = symbol.replace(".NS", "")
        q = f'("{company_name}" OR {clean_sym}) stock after:{after_date.isoformat()} before:{before_date.isoformat()}'
        locale = "hl=en-US&gl=US&ceid=US:en"

    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&{locale}"
    for attempt in range(retries + 1):
        try:
            feed = feedparser.parse(url)
            items = []
            for e in feed.entries[:max_items]:
                pub = None
                if getattr(e, "published_parsed", None):
                    pub = dt.datetime(*e.published_parsed[:6], tzinfo=dt.timezone.utc).astimezone(tz)
                items.append({"title": e.get("title", "").strip(), "published": pub})
            return items
        except Exception:
            if attempt < retries:
                time.sleep(0.4 * (2 ** attempt))
    return []


def align_day(pub: dt.datetime, trading_dates: List[dt.date], close_h: int, close_m: int) -> Optional[int]:
    pub_d = pub.date()
    after_close = (pub.hour > close_h) or (pub.hour == close_h and pub.minute >= close_m)
    for i, td in enumerate(trading_dates):
        if (td > pub_d) or (not after_close and td == pub_d):
            return i
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast resumable Phase 1 trainer for 1,000+ stocks")
    parser.add_argument("--market", choices=["india", "us"], required=True)
    parser.add_argument("--universe", required=True)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--window-days", type=int, default=90, help="90=quarterly (fast), 30=monthly (deeper)")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-samples", type=int, default=15)
    parser.add_argument("--max-stocks", type=int, default=0, help="0 = train on all rows in universe CSV")
    parser.add_argument("--reset", action="store_true", help="Ignore previous checkpoint and restart")
    args = parser.parse_args()

    if args.market == "india":
        from phase1_learn_rules import IST, classify_category, normalize_headline, score_sentiment, sentiment_bucket
        tz, bench_sym, close_h, close_m, out_dir = IST, "^NSEI", 15, 30, Path("data")
    else:
        from us_phase1_learn_rules import ET, classify_category, normalize_headline, score_sentiment, sentiment_bucket
        tz, bench_sym, close_h, close_m, out_dir = ET, "^GSPC", 16, 0, Path("data_us")

    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "historical_events.csv"
    ckpt_path = out_dir / "phase1_done_symbols.json"
    rules_path = out_dir / "learned_rules.json"

    universe = pd.read_csv(args.universe)
    if args.max_stocks and args.max_stocks > 0:
        universe = universe.head(args.max_stocks)

    done_syms = set()
    if not args.reset and ckpt_path.exists():
        try:
            done_syms = set(json.loads(ckpt_path.read_text(encoding="utf-8")))
        except Exception:
            done_syms = set()

    pending = universe[~universe["symbol"].astype(str).str.strip().isin(done_syms)].reset_index(drop=True)
    print(f"[{args.market.upper()}] Total universe: {len(universe)} | Already done: {len(done_syms)} | Pending: {len(pending)}")

    if not pending.empty:
        end_d = dt.date.today() + dt.timedelta(days=1)
        start_d = dt.date.today() - dt.timedelta(days=args.days + 15)
        bench_df = yf.download(bench_sym, start=start_d.isoformat(), end=end_d.isoformat(), auto_adjust=True, progress=False)
        if isinstance(bench_df.columns, pd.MultiIndex):
            bench_df.columns = bench_df.columns.get_level_values(0)
        bench_df.index = pd.to_datetime(bench_df.index).date

        windows = build_windows(args.days, args.window_days)
        analyzer = SentimentIntensityAnalyzer()
        write_header = args.reset or not events_path.exists()
        columns = list(EVENT_COLUMNS) if write_header else prepare_event_checkpoint(events_path)
        wrote_events = False

        for cstart in range(0, len(pending), args.chunk_size):
            chunk = pending.iloc[cstart : cstart + args.chunk_size]
            syms = [str(s).strip() for s in chunk["symbol"].tolist()]
            print(f"\n--- Chunk {cstart + 1}..{cstart + len(chunk)} / {len(pending)} ---")

            try:
                raw = yf.download(
                    syms, start=start_d.isoformat(), end=end_d.isoformat(),
                    auto_adjust=True, progress=False, group_by="ticker", threads=True,
                )
            except Exception as exc:
                print(f"Price chunk download error: {exc}")
                continue

            single = len(syms) == 1
            chunk_events: List[Dict] = []

            def _process_stock(row_dict: Dict) -> Tuple[str, List[Dict]]:
                sym = str(row_dict["symbol"]).strip()
                name = str(row_dict["company_name"]).strip()
                sector = str(row_dict.get("sector", "Unknown"))
                evs: List[Dict] = []
                try:
                    sdf = raw if single else raw[sym]
                    if sdf is None or sdf.empty:
                        return sym, evs
                    sdf = sdf.dropna(subset=["Close"]).copy()
                    if len(sdf) < 20:
                        return sym, evs
                    sdf.index = pd.to_datetime(sdf.index).date
                    tdates = list(sdf.index)
                except Exception:
                    return sym, evs

                seen = set()
                for w_start, w_end in windows:
                    arts = fetch_rss_window(name, sym, w_start, w_end, tz, args.market)
                    for art in arts:
                        title = art["title"]
                        pub = art["published"]
                        if not title or pub is None:
                            continue
                        key = normalize_headline(title)[:60]
                        if key in seen:
                            continue
                        seen.add(key)

                        idx0 = align_day(pub, tdates, close_h, close_m)
                        if idx0 is None or idx0 <= 0 or idx0 >= len(tdates):
                            continue
                        d_prev, d0 = tdates[idx0 - 1], tdates[idx0]
                        prev_c = float(sdf.loc[d_prev, "Close"])
                        c0 = float(sdf.loc[d0, "Close"])
                        if prev_c <= 0:
                            continue
                        ret_1d = (c0 - prev_c) / prev_c * 100.0
                        ret_3d = np.nan
                        if idx0 + 2 < len(tdates):
                            d2 = tdates[idx0 + 2]
                            ret_3d = (float(sdf.loc[d2, "Close"]) - prev_c) / prev_c * 100.0

                        bench_1d = 0.0
                        if d_prev in bench_df.index and d0 in bench_df.index:
                            bp = float(bench_df.loc[d_prev, "Close"])
                            if bp > 0:
                                bench_1d = (float(bench_df.loc[d0, "Close"]) - bp) / bp * 100.0

                        sent = score_sentiment(analyzer, title)
                        evs.append({
                            "symbol": sym,
                            "sector": sector,
                            "event_date": d0.isoformat(),
                            "prev_day_close": round(prev_c, 2),
                            "day0_close": round(c0, 2),
                            "category": classify_category(title),
                            "sentiment": round(sent, 3),
                            "sentiment_bucket": sentiment_bucket(sent),
                            "ret_1d_pct": round(ret_1d, 2),
                            "ret_3d_pct": round(float(ret_3d), 2) if not np.isnan(ret_3d) else None,
                            "abn_1d_pct": round(ret_1d - bench_1d, 2),
                            "headline": title,
                        })
                return sym, evs

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                for sym, evs in pool.map(_process_stock, chunk.to_dict(orient="records")):
                    chunk_events.extend(evs)
                    done_syms.add(sym)

            if chunk_events:
                columns = save_event_chunk(events_path, chunk_events, columns, write_header)
                write_header = False
                wrote_events = True
            ckpt_path.write_text(json.dumps(sorted(done_syms)), encoding="utf-8")
            print(f"Saved {len(chunk_events)} events this chunk (total done: {len(done_syms)}/{len(universe)})")

        if args.reset and not wrote_events:
            print("No historical events collected. Existing checkpoint retained.")
            return

    if not events_path.exists():
        print("No historical events collected.")
        return

    all_df = normalize_event_columns(pd.read_csv(events_path))
    # Load existing rules first so NO existing rule is ever removed
    existing_map: Dict[Tuple[str, str], Dict] = {}
    preserved_patterns = {}
    if rules_path.exists():
        try:
            old_payload = json.loads(rules_path.read_text(encoding="utf-8"))
            for r in old_payload.get("rules", []):
                if r.get("pattern") and not r.get("category"):
                    preserved_patterns[str(r["pattern"]).lower()] = r
                    continue
                key = (str(r.get("category", "")), str(r.get("sentiment_bucket", "")))
                existing_map[key] = r
        except Exception as exc:
            print(f"Warning: could not read existing rules ({exc}); starting fresh merge.")

    added_count = 0
    updated_count = 0
    kept_count = 0

    for (cat, bucket), grp in all_df.groupby(["category", "sentiment_bucket"]):
        grp = grp.dropna(subset=["symbol", "event_date"]).drop_duplicates(["symbol", "event_date"])
        if len(grp) < max(5, args.min_samples):
            continue
        vals = grp["ret_1d_pct"].dropna()
        if len(vals) < max(5, args.min_samples):
            continue
        key = (str(cat), str(bucket))
        new_rule = {
            "category": key[0],
            "sentiment_bucket": key[1],
            "samples": int(len(vals)),
            "avg_1d_pct": round(float(vals.mean()), 2),
            "median_1d_pct": round(float(vals.median()), 2),
            "p75_1d_pct": round(float(np.percentile(vals, 75)), 2),
            "win_rate_pct": round(float((vals > 0).mean() * 100.0), 1),
            "avg_abn_1d_pct": round(float(grp["abn_1d_pct"].dropna().mean()), 2),
        }
        if key not in existing_map:
            existing_map[key] = new_rule
            added_count += 1
        elif new_rule["samples"] >= int(existing_map[key].get("samples", 0)):
            existing_map[key] = new_rule
            updated_count += 1
        else:
            kept_count += 1

    unchanged_count = len(existing_map) - added_count - updated_count - kept_count
    rules = list(existing_map.values())
    rules.sort(key=lambda r: (r["avg_1d_pct"], r["samples"]), reverse=True)
    rules.extend(preserved_patterns.values())

    payload = {
        "market": args.market,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "trained_stocks": len(done_syms) if done_syms else int(all_df["symbol"].nunique()),
        "total_events": int(len(all_df)),
        "rules": rules,
    }
    rules_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"\nMerged {len(rules)} total rules -> {rules_path} "
        f"(Added: {added_count}, Updated: {updated_count}, "
        f"Preserved stronger/older: {kept_count + max(0, unchanged_count)})"
    )


if __name__ == "__main__":
    main()
