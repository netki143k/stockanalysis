import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from daily_market_top10 import build_report, rank_market, save_report
from tabbed_dashboard_builder import _build_tab_daily_top10


NOW = dt.datetime(2026, 12, 28, 12, tzinfo=dt.timezone.utc)


def candidate(symbol, score=80, **overrides):
    evidence = {"title": "Profit rises", "url": "https://example.com/news",
                "published_at": (NOW - dt.timedelta(hours=1)).isoformat(),
                "used_for_scoring": True, "noise": False, "veto": False,
                "sentiment_label": "POSITIVE", "context_sentiment": 0.8}
    return {"symbol": symbol, "company_name": symbol, "score": score, "rating": "BUY",
            "last_close_inr": 100, "last_close_usd": 50, "expected_move_pct": 2,
            "data_quality": "OK", "news_evidence_json": json.dumps([evidence]), **overrides}


class DailyTop10Tests(unittest.TestCase):
    def test_ranking_deduplicates_and_limits_per_market(self):
        rows = [candidate(f"S{i}", 70 + i) for i in range(15)]
        rows.append(candidate("S14", 99))
        result = rank_market(rows, "us", NOW)
        self.assertEqual(result["scanned_stocks"], 15)
        self.assertEqual(len(result["top10"]), 10)
        self.assertEqual(result["top10"][0]["symbol"], "S14")
        self.assertEqual(result["top10"][0]["predicted_close"], 51)
        self.assertEqual(result["top10"][0]["currency"], "USD")
        self.assertEqual(rank_market(rows, "india", NOW)["top10"][0]["predicted_close"], 102)

    def test_rejects_missing_stale_veto_and_bad_data(self):
        good = json.loads(candidate("X")["news_evidence_json"])[0]
        def with_news(**changes):
            return json.dumps([{**good, **changes}])
        rows = [candidate("STALE", news_evidence_json=with_news(published_at="2026-12-25T00:00:00Z")),
                candidate("VETO", news_evidence_json=with_news(veto=True)),
                candidate("BADURL", news_evidence_json=with_news(url="http://[")),
                candidate("NEG", news_evidence_json=with_news(sentiment_label="NEGATIVE")),
                candidate("PRICE", last_close_inr=None), candidate("MOVE", expected_move_pct=0),
                candidate("QUALITY", data_quality="Price unavailable"), candidate("OK")]
        result = rank_market(rows, "india", NOW)
        self.assertEqual([r["symbol"] for r in result["top10"]], ["OK", "NEG", "MOVE"])
        self.assertEqual(result["top10"][1]["selection_type"], "watchlist")
        self.assertIsNone(result["top10"][2]["predicted_pct"])
        self.assertEqual(result["top10"][2]["selection_type"], "watchlist")

    def test_watchlist_does_not_displace_qualified_buys(self):
        rows = [candidate("WATCH", 99, rating="HOLD"), candidate("BUY", 70)]
        result = rank_market(rows, "us", NOW)
        self.assertEqual([r["symbol"] for r in result["top10"]], ["BUY", "WATCH"])
        self.assertEqual(result["eligible_stocks"], 1)

    def test_report_date_and_dashboard_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "premarket_report_2026-12-28.csv"
            report.write_text("symbol,score\n", encoding="utf-8")
            payload = build_report(report, "india", NOW)
            payload["top10"] = [{"rank": 1, "symbol": "<script>", "headline": "<b>news</b>",
                                 "url": "https://example.com", "score": 80, "predicted_pct": 2}]
            save_report(payload, root)
            panel = _build_tab_daily_top10(root / "docs")
            self.assertIn("&lt;script&gt;", panel)
            self.assertNotIn("<script>", panel)
            self.assertTrue((root / "data/daily_top10_india_2026-12-28.json").exists())
            with self.assertRaises(ValueError):
                build_report(root / "premarket_report_2026-12-27.csv", "india", NOW)


if __name__ == "__main__":
    unittest.main()
