import datetime as dt
import unittest

from stock_core.forward_comparison import compare_models
from stock_core.forward_validation import capture_rows


class ComparisonTests(unittest.TestCase):
    def test_quality_flags_allow_later_valid_capture(self):
        day = dt.date(2026, 7, 6)
        now = dt.datetime(2026, 7, 6, 13, tzinfo=dt.timezone.utc)
        bad = {"symbol": "X", "score": 70, "news_count": 0, "last_close_usd": None}
        good = {**bad, "news_count": 2, "last_close_usd": 100}
        excluded = capture_rows("us", day, [bad], "rules", now)[0]
        valid = capture_rows("us", day, [good], "rules", now)[0]
        self.assertEqual(excluded["quality_status"], "excluded")
        self.assertIn("missing_price", excluded["quality_reason"])
        self.assertEqual(valid["quality_status"], "valid")
        self.assertNotEqual(excluded["id"], valid["id"])

    def test_paired_comparison_requires_complete_universe(self):
        predictions = [
            {"id": str(i), "market": "us", "date": "2026-07-06", "quality_status": "valid",
             "score": i, "momentum_5d_pct": 2-i, "sentiment": i}
            for i in range(3)
        ]
        outcomes = [{"id": str(i), "net_pct": float(i), "benchmark_pct": 0.5} for i in range(3)]
        self.assertEqual(compare_models(predictions, outcomes[:2], 1)["daily"], [])
        result = compare_models(predictions, outcomes, 1)
        self.assertEqual(result["markets"]["us"]["champion"]["avg_net_pct"], 2)
        self.assertEqual(result["markets"]["us"]["momentum"]["avg_net_pct"], 0)
        self.assertEqual(result["markets"]["us"]["momentum"]["excess_vs_champion_pct"], -2)
        self.assertIsNone(result["markets"]["us"]["momentum"]["paired_95pct_interval"])
