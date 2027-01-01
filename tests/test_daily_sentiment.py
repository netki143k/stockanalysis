import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from daily_market_top10 import rank_market
from stock_core.daily_sentiment import derive_rules, eligible_capture, grade_pick, load_adjustments
from test_daily_market_top10 import NOW, candidate


class SentimentFeedbackTests(unittest.TestCase):
    def test_only_preopen_and_completed_sessions_are_graded(self):
        payload = {"market": "india", "date": "2026-12-28", "generated_at": "2026-12-28T02:30:00Z"}
        pick = {"symbol": "X.NS", "reference_close": 100, "predicted_pct": 2,
                "url": "https://example.com", "news_evidence": [
                    {"url": "https://example.com", "category": "Earnings", "sentiment_label": "POSITIVE",
                     "used_for_scoring": True},
                    {"category": "Policy", "sentiment_label": "NEGATIVE", "used_for_scoring": True}]}
        day = dt.date(2026, 12, 28)
        prices = {day: (101, 104)}
        benchmark = {day - dt.timedelta(days=3): (100, 100), day: (100, 101)}
        self.assertTrue(eligible_capture(payload))
        self.assertIsNone(grade_pick(payload, pick, prices, benchmark, NOW - dt.timedelta(days=1)))
        result = grade_pick(payload, pick, prices, benchmark, NOW)
        self.assertEqual(result["actual_pct"], 4)
        self.assertIsNone(grade_pick(payload, {**pick, "selection_type": "watchlist"}, prices, benchmark, NOW))
        self.assertEqual(result["excess_net_pct"], 2.8)
        self.assertEqual(len(result["patterns"]), 2)
        self.assertFalse(eligible_capture({**payload, "generated_at": "2026-12-28T05:00:00Z"}))

    def test_five_sessions_and_holdout_required(self):
        rows = [{"id": str(i), "market": "india", "date": f"2026-12-{i+1:02}",
                 "category": "Earnings", "sentiment": "POSITIVE", "excess_net_pct": 1,
                 "graded_at": "2026-12-28T23:00:00Z"} for i in range(5)]
        self.assertEqual(derive_rules(rows[:4], NOW)["rules"], [])  # future grades excluded
        later = NOW + dt.timedelta(days=2)
        self.assertEqual(derive_rules(rows[:4], later)["rules"][0]["status"], "observing")
        rule = derive_rules(rows, later)["rules"][0]
        self.assertEqual(rule["score_adjustment"], 1)
        rows[-1]["excess_net_pct"] = rows[-2]["excess_net_pct"] = -2
        self.assertEqual(derive_rules(rows, later)["rules"][0]["score_adjustment"], 0)
        for row in rows:
            row["excess_net_pct"] = -8
        self.assertEqual(derive_rules(rows, later)["rules"][0]["score_adjustment"], -3)

    def test_adjustment_changes_ranking_and_is_market_specific(self):
        news = json.loads(candidate("A")["news_evidence_json"])
        news[0]["category"] = "Earnings"
        rows = [candidate("A", 80, news_evidence_json=json.dumps(news)), candidate("B", 81)]
        result = rank_market(rows, "india", NOW, adjustments={("Earnings", "POSITIVE"): 3})
        self.assertEqual(result["top10"][0]["symbol"], "A")
        self.assertEqual(result["top10"][0]["base_score"], 80)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            path.write_text(json.dumps({"updated_at": NOW.isoformat(), "rules": [
                {"market": "india", "category": "Earnings", "sentiment": "POSITIVE",
                 "status": "active", "score_adjustment": 3}]}), encoding="utf-8")
            self.assertEqual(load_adjustments(path, NOW, "us"), {})
            self.assertEqual(load_adjustments(path, NOW, "india")[("Earnings", "POSITIVE")], 3)
            self.assertEqual(load_adjustments(path, NOW - dt.timedelta(seconds=1), "india"), {})


if __name__ == "__main__":
    unittest.main()
