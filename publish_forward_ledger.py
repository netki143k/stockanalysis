"""Publish forward ledger additions against the latest branch and rebuild derived files."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from stock_core.forward_validation import append_unique, read_jsonl

LEDGERS = ("data/forward_predictions.jsonl", "data/forward_outcomes.jsonl", "data/capture_health.jsonl")
OUTPUTS = (*LEDGERS, "data/forward_price_report.csv", "data/previous_session_report.csv",
           "data/forward_news_links.csv", "docs/forward_validation.json", "docs/forward_comparison.json",
           "docs/model_intelligence.json", "docs/index.html")


def git(*args, cwd=None, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, text=True, capture_output=True)


def merge_inputs(source, destination):
    """Keep already-published IDs and add this run's missing records."""
    source, destination = Path(source), Path(destination)
    for name in LEDGERS:
        if (source / name).exists():
            append_unique(destination / name, read_jsonl(source / name), "id")
    for path in (source / "data").glob("llm_forward_*.json"):
        target = destination / "data" / path.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())


def publish(branch, attempts=4):
    source = Path.cwd()
    for attempt in range(1, attempts + 1):
        git("fetch", "origin", branch)
        with tempfile.TemporaryDirectory(prefix="forward-publish-") as temporary:
            worktree = Path(temporary) / "tree"
            git("worktree", "add", "--detach", str(worktree), "FETCH_HEAD")
            try:
                merge_inputs(source, worktree)
                subprocess.run([sys.executable, "-c", "from forward_validate import write_validation_summary; "
                                "write_validation_summary()"], cwd=worktree, check=True)
                subprocess.run([sys.executable, "tabbed_dashboard_builder.py"], cwd=worktree, check=True)
                paths = [name for name in OUTPUTS if (worktree / name).exists()]
                paths += [str(p.relative_to(worktree)) for p in (worktree / "data").glob("llm_forward_*.json")]
                git("add", "--", *paths, cwd=worktree)
                if git("diff", "--cached", "--quiet", cwd=worktree, check=False).returncode == 0:
                    print("Forward ledger already published.")
                    return
                git("commit", "-m", "chore: update forward validation ledger", cwd=worktree)
                pushed = git("push", "origin", f"HEAD:refs/heads/{branch}", cwd=worktree, check=False)
                if pushed.returncode == 0:
                    print("Forward ledger published.")
                    return
                print(f"Push attempt {attempt} failed: {pushed.stderr.strip()}")
            finally:
                git("worktree", "remove", "--force", str(worktree))
    raise RuntimeError("Could not publish the forward ledger after retries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", required=True)
    publish(parser.parse_args().branch)
