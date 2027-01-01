"""Publish a market scan without overwriting concurrent dashboard updates."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from publish_forward_ledger import git


def publish(market, branch, attempts=4):
    source = Path(f"docs/daily_top10_{market}.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    archive = Path(f"data/daily_top10_{market}_{payload['date']}.json")
    for _ in range(attempts):
        git("fetch", "origin", branch)
        with tempfile.TemporaryDirectory(prefix="daily-top10-") as temporary:
            tree = Path(temporary) / "tree"
            git("worktree", "add", "--detach", str(tree), "FETCH_HEAD")
            try:
                existing = tree / source
                if existing.exists() and json.loads(existing.read_text(encoding="utf-8")).get("generated_at", "") >= payload["generated_at"]:
                    print("A newer or equal scan is already published.")
                    return
                for relative in (source, archive):
                    # Preserve the first published forecast for honest grading.
                    if relative == archive and (tree / relative).exists():
                        continue
                    (tree / relative).parent.mkdir(parents=True, exist_ok=True)
                    (tree / relative).write_bytes(source.read_bytes())
                subprocess.run([sys.executable, "tabbed_dashboard_builder.py"], cwd=tree, check=True)
                git("add", "--", str(source), str(archive), "docs/index.html", cwd=tree)
                if git("diff", "--cached", "--quiet", cwd=tree, check=False).returncode == 0:
                    return
                git("commit", "-m", f"chore: publish {market} daily top 10", cwd=tree)
                if git("push", "origin", f"HEAD:refs/heads/{branch}", cwd=tree, check=False).returncode == 0:
                    print(f"Published {market} daily Top 10.")
                    return
            finally:
                git("worktree", "remove", "--force", str(tree))
    raise RuntimeError("Could not publish daily Top 10 after retries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=("india", "us"), required=True)
    parser.add_argument("--branch", required=True)
    args = parser.parse_args()
    publish(args.market, args.branch)
