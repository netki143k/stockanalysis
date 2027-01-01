"""Grade archived daily picks and publish validated sentiment adjustments."""
import argparse
import datetime as dt
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from publish_forward_ledger import git
from stock_core.daily_sentiment import OUTCOMES, RULES, derive_rules, eligible_capture, grade_pick
from stock_core.forward_validation import MARKETS, append_unique, read_jsonl


def grade():
    from forward_validate import price_maps

    now = dt.datetime.now(dt.timezone.utc)
    existing = {r["id"] for r in read_jsonl(OUTCOMES)}
    pending = []
    for path in sorted(Path("data").glob("daily_top10_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not eligible_capture(payload):
            continue
        market, day = payload["market"], dt.date.fromisoformat(payload["date"])
        if now.date() < day:
            continue
        for pick in payload.get("top10", []):
            if pick.get("selection_type", "qualified_buy") != "qualified_buy":
                continue
            if f"{market}:{day}:{pick['symbol']}" not in existing:
                pending.append((payload, pick, day))
    results = []
    for market, (_, _, _, index, _) in MARKETS.items():
        items = [(p, pick, day) for p, pick, day in pending if p["market"] == market]
        if not items:
            continue
        symbols = sorted({pick["symbol"] for _, pick, _ in items} | {index})
        start = min(day for _, _, day in items) - dt.timedelta(days=10)
        end = max(day for _, _, day in items) + dt.timedelta(days=1)
        prices = {}
        for offset in range(0, len(symbols), 100):
            prices.update(price_maps(symbols[offset:offset + 100], start, end))
        for payload, pick, _ in items:
            result = grade_pick(payload, pick, prices.get(pick["symbol"], {}), prices.get(index, {}), now)
            if result:
                results.append(result)
    count = append_unique(OUTCOMES, results, "id") if results else 0
    print(f"Graded {count} daily picks; {len(pending) - count} remain pending or unavailable.")


def publish(branch, attempts=4):
    source_rows = read_jsonl(OUTCOMES)
    for attempt in range(1, attempts + 1):
        git("fetch", "origin", branch)
        with tempfile.TemporaryDirectory(prefix="sentiment-feedback-") as temporary:
            tree = Path(temporary) / "tree"
            git("worktree", "add", "--detach", str(tree), "FETCH_HEAD")
            try:
                added = append_unique(tree / OUTCOMES, source_rows, "id") if source_rows else 0
                now = dt.datetime.now(dt.timezone.utc)
                rules = derive_rules(read_jsonl(tree / OUTCOMES), now)
                target = tree / RULES
                previous = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
                changed = previous.get("rules") != rules["rules"]
                if changed:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(rules, indent=2, allow_nan=False), encoding="utf-8")
                if not added and not changed:
                    print("No feedback changes to publish.")
                    return
                subprocess.run([sys.executable, "tabbed_dashboard_builder.py"], cwd=tree, check=True)
                paths = [str(p) for p in (OUTCOMES, RULES) if (tree / p).exists()] + ["docs/index.html"]
                git("add", "--", *paths, cwd=tree)
                if git("diff", "--cached", "--quiet", cwd=tree, check=False).returncode == 0:
                    print("No feedback changes to publish.")
                    return
                git("commit", "-m", "chore: update daily sentiment feedback", cwd=tree)
                pushed = git("push", "origin", f"HEAD:refs/heads/{branch}", cwd=tree, check=False)
                if pushed.returncode == 0:
                    print("Published daily sentiment feedback.")
                    return
                print(f"Push attempt {attempt} failed: {pushed.stderr.strip()}")
            finally:
                git("worktree", "remove", "--force", str(tree))
    raise RuntimeError("Could not publish sentiment feedback after retries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("grade")
    sub.add_parser("publish").add_argument("--branch", required=True)
    args = parser.parse_args()
    grade() if args.command == "grade" else publish(args.branch)
