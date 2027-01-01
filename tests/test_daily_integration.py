"""Offline integration checks for the daily scan, feedback and Sheets exporter."""
import contextlib
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import daily_sentiment_feedback
import publish_daily_top10
import phase2_premarket_score
import sync_google_sheets
import us_phase2_premarket_score
from daily_market_top10 import build_report, save_report
from stock_core.daily_sentiment import OUTCOMES


class DailyIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "Git is required for local publishing checks")
    def test_publish_to_local_remote_preserves_scan_and_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote, repo = root / "remote.git", root / "repo"
            repo.mkdir()
            def git(*args, cwd=repo):
                result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
                if result.returncode:
                    self.fail(f"Local Git command failed: {args[0]}: {result.stderr}")
                return result.stdout
            git("init", "--bare", str(remote), cwd=root)
            git("init", "-b", "main")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            git("remote", "add", "origin", str(remote))
            (repo / "tabbed_dashboard_builder.py").write_text(
                "from pathlib import Path\nPath('docs').mkdir(exist_ok=True)\n"
                "Path('docs/index.html').write_text('dashboard', encoding='utf-8')\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "initial")
            git("push", "origin", "main")
            with contextlib.chdir(repo):
                Path("docs").mkdir()
                payload = {"market": "india", "date": "2026-12-28", "generated_at": "2026-12-28T02:30:00Z", "top10": []}
                Path("docs/daily_top10_india.json").write_text(json.dumps(payload), encoding="utf-8")
                publish_daily_top10.publish("india", "main")
                Path("data").mkdir()
                OUTCOMES.write_text(json.dumps({"id": "india:2026-12-28:X", "market": "india", "date": "2026-12-28",
                    "category": "Earnings", "sentiment": "POSITIVE", "excess_net_pct": 1,
                    "graded_at": "2026-12-28T12:00:00Z"}) + "\n", encoding="utf-8")
                daily_sentiment_feedback.publish("main")
            self.assertIn("2026-12-28", git("--git-dir", str(remote), "show", "main:data/daily_top10_india_2026-12-28.json"))
            self.assertIn("Earnings", git("--git-dir", str(remote), "show", "main:docs/daily_sentiment_rules.json"))

    def test_both_scoring_commands_produce_rankable_reports(self):
        for module, market, price_field in (
                (phase2_premarket_score, "india", "last_close_inr"),
                (us_phase2_premarket_score, "us", "last_close_usd")):
            with self.subTest(market=market), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                watchlist, rules = root / "watch.csv", root / "rules.json"
                watchlist.write_text("symbol,company_name,sector\nTEST,Test Co,Tech\n", encoding="utf-8")
                rules.write_text(json.dumps({"rules": [{"category": "Earnings", "sentiment_bucket": "Positive",
                    "avg_1d_pct": 2, "p75_1d_pct": 3, "win_rate_pct": 80}]}), encoding="utf-8")
                now = dt.datetime.now(dt.timezone.utc)
                news = [{"title": "Test Co profit rises and raises guidance", "link": "https://example.com/news",
                         "published_ist": now}]
                regime = {"status": "NEUTRAL", "vix": 15, "buy_threshold": 60, "strong_buy_threshold": 75}
                snapshot = {"TEST": {"last_close": 100, "atr14": 2, "rsi14": 55,
                                      "trend_ok": True, "vol_ratio": 1.5}}
                with patch.object(sys, "argv", ["score", "--watchlist", str(watchlist), "--rules", str(rules),
                                                "--out-dir", str(root), "--sleep", "0"]), \
                     patch.object(module, "get_market_regime", return_value=regime), \
                     patch.object(module, "batch_price_snapshots", return_value=snapshot), \
                     patch.object(module, "fetch_overnight_news", return_value=news), \
                     patch.object(module, "classify_category", return_value="Earnings"), \
                     patch.object(module, "score_sentiment", return_value=0.8), \
                     patch.object(module, "sentiment_bucket", return_value="Positive"), \
                     contextlib.redirect_stdout(__import__("io").StringIO()):
                    module.main()
                report = next(root.glob("premarket_report_*.csv"))
                result = build_report(report, market, dt.datetime.now(dt.timezone.utc))
                self.assertEqual(result["top10"][0]["symbol"], "TEST")
                self.assertEqual(result["top10"][0]["reference_close"], 100)
                save_report(result, root)
                self.assertTrue((root / f"docs/daily_top10_{market}.json").exists())

    def test_grading_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            Path("data").mkdir()
            payload = {"market": "india", "date": "2026-12-28", "generated_at": "2026-12-28T02:30:00Z",
                       "top10": [{"symbol": "TEST", "reference_close": 100, "predicted_pct": 2,
                                  "url": "https://example.com", "news_evidence": [
                                      {"url": "https://example.com", "category": "Earnings",
                                       "sentiment_label": "POSITIVE", "used_for_scoring": True}]}]}
            Path("data/daily_top10_india_2026-12-28.json").write_text(json.dumps(payload), encoding="utf-8")
            day = dt.date(2026, 12, 28)
            prices = {"TEST": {day: (100, 104)}, "^NSEI": {
                day - dt.timedelta(days=3): (100, 100), day: (100, 101)}}
            with patch("forward_validate.price_maps", return_value=prices), contextlib.redirect_stdout(__import__("io").StringIO()):
                daily_sentiment_feedback.grade()
                first = OUTCOMES.read_text(encoding="utf-8")
                daily_sentiment_feedback.grade()
            self.assertEqual(first, OUTCOMES.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(first)["excess_net_pct"], 2.8)

    def test_sheets_export_creates_and_writes_feedback_tabs(self):
        class Response:
            def __init__(self, value=None):
                self.value = value or {}
            def raise_for_status(self):
                pass
            def json(self):
                return self.value

        class Session:
            def __init__(self, _):
                self.tabs, self.writes = {}, {}
                instances.append(self)
            def get(self, *args, **kwargs):
                return Response({"sheets": [{"properties": p} for p in self.tabs.values()]})
            def post(self, url, **kwargs):
                for request in kwargs.get("json", {}).get("requests", []):
                    if "addSheet" in request:
                        title = request["addSheet"]["properties"]["title"]
                        self.tabs[title] = {"title": title, "sheetId": len(self.tabs),
                                            "gridProperties": {"rowCount": 1000, "columnCount": 26}}
                return Response()
            def put(self, url, **kwargs):
                self.writes[url] = kwargs["json"]["values"]
                return Response()

        instances = []
        modules = {}
        for name in ("google", "google.auth", "google.auth.transport", "google.auth.transport.requests",
                     "google.oauth2", "google.oauth2.service_account"):
            modules[name] = types.ModuleType(name)
            modules[name].__path__ = []
        modules["google.auth.transport.requests"].AuthorizedSession = Session
        modules["google.oauth2.service_account"].Credentials = types.SimpleNamespace(
            from_service_account_info=lambda *args, **kwargs: object())
        modules["google.oauth2"].service_account = modules["google.oauth2.service_account"]
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), patch.dict(sys.modules, modules), \
             patch.dict(os.environ, {"GOOGLE_SHEETS_SPREADSHEET_ID": "test",
                                     "GOOGLE_SHEETS_SERVICE_ACCOUNT_JSON": "{}"}), \
             contextlib.redirect_stdout(__import__("io").StringIO()):
            sync_google_sheets.main()
        self.assertIn("StockAnalysis_SentimentRules", instances[0].tabs)
        self.assertIn("StockAnalysis_SentimentOutcomes", instances[0].tabs)
        self.assertIn("StockAnalysis_DailyTop10India", instances[0].tabs)
        self.assertEqual(len(instances[0].writes), 20)


if __name__ == "__main__":
    unittest.main()
