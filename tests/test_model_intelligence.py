import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from phase1_llm_rule_refiner import _verify_rule_holdout
from stock_core.intelligence_view import render_intelligence
from stock_core.model_intelligence import build_intelligence, calibrated_confidence, llm_vs_rules, write_intelligence
from stock_core.rule_learning import derive_rule_rows
from stock_core.stock_analysis import NewsPolicy, analyze_stock

UTC = dt.timezone.utc


class IntelligenceTests(unittest.TestCase):
    def test_historical_rules_populate_without_forward_captures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/learned_rules.json").write_text(json.dumps({
                "total_events": 12, "rules": [{"category": "<Earnings>", "sentiment_bucket": "Positive",
                                               "samples": 6, "avg_1d_pct": 1.2}]}), encoding="utf-8")
            data = write_intelligence(root)
            self.assertEqual(data["historical_rules"]["india"]["total_rules"], 1)
            self.assertEqual(data["markets"]["india"]["health"]["captured"], 0)
            page = render_intelligence(data)
            self.assertIn("&lt;Earnings&gt;", page)
            self.assertIn("Waiting for forward captures", page)
            self.assertIn("Historical training rules", page)

    def test_confidence_uses_only_prior_grades_and_requires_sessions(self):
        now = dt.datetime(2026, 7, 20, tzinfo=UTC)
        rows = [{"market": "us", "score": 75, "net_pct": 1 if i % 2 else -1,
                 "date": f"2026-07-{i // 4 + 1:02}", "graded_at": "2026-07-10T21:00:00+00:00"}
                for i in range(20)]
        self.assertEqual(calibrated_confidence("us", 75, rows, now)["positive_net_probability_pct"], 50)
        self.assertIsNone(calibrated_confidence("us", 75, rows[:19], now)["positive_net_probability_pct"])
        self.assertIsNone(calibrated_confidence("us", 75, rows, now - dt.timedelta(days=15))["positive_net_probability_pct"])

    def test_comparison_requires_complete_preopen_universe(self):
        predictions = [{"id": str(i), "market": "us", "date": "2026-07-06", "symbol": s,
                        "score": 80-i, "quality_status": "valid", "captured_at": "2026-07-06T13:00:00+00:00"}
                       for i, s in enumerate(("X", "Y"))]
        outcomes = [{"id": str(i), "market": "us", "date": "2026-07-06", "symbol": s,
                     "net_pct": i + 1, "benchmark_pct": 0} for i, s in enumerate(("X", "Y"))]
        archive = {"updated_utc": "2026-07-06T13:05:00+00:00",
                   "top10": [{"market": "US", "symbol": "Y", "impact": "BULLISH", "url": "https://example.com"}]}
        self.assertEqual(llm_vs_rules(predictions, outcomes[:1], [archive]), [])
        comparison = llm_vs_rules(predictions, outcomes, [archive])
        self.assertEqual(comparison[0]["llm_net_pct"], 2)
        self.assertEqual(comparison[0]["rules_net_pct"], 1)
        self.assertEqual(llm_vs_rules(predictions, outcomes, [{**archive, "updated_utc": "2026-07-06T14:00:00+00:00"}]), [])

    def test_dashboard_weekly_health_and_price_history(self):
        predictions, outcomes = [], []
        for i in range(2):
            day = f"2026-07-0{6+i}"
            predictions.append({"id": str(i), "market": "us", "date": day, "symbol": "<X>",
                                "quality_status": "valid", "score": 70, "predicted_close": 101+i,
                                "market_regime": "RISK-ON", "matched_patterns": ["Earnings"]})
            outcomes.append({"id": str(i), "market": "us", "date": day, "symbol": "<X>",
                             "score": 70, "net_pct": 1, "benchmark_pct": 0, "predicted_pct": 1,
                             "forecast_actual_pct": 2, "actual_close": 102+i})
        data = build_intelligence(predictions, outcomes)
        self.assertEqual(data["markets"]["us"]["weekly"][0]["signals"], 2)
        self.assertEqual(data["forward_rules"][0]["signals"], 2)
        self.assertEqual(len(data["price_series"]), 1)
        page = render_intelligence(data)
        self.assertIn("Weekly accuracy", page)
        self.assertIn("&lt;X&gt;", page)
        self.assertNotIn("<X>", page)

    def test_rule_requires_chronological_holdout(self):
        rows = [{"symbol": "X", "date": f"2026-01-{i:02}", "headline_lc": "raises guidance",
                 "ret_1d_pct": 2, "excess_1d_pct": 1, "vol_ratio_20d": 1}
                for i in range(1, 21)]
        self.assertTrue(_verify_rule_holdout(pd.DataFrame(rows), "raises guidance", "BULLISH")["passed"])
        self.assertFalse(_verify_rule_holdout(pd.DataFrame(rows[:5]), "raises guidance", "BULLISH")["passed"])

    def test_duplicate_news_cannot_promote_category(self):
        rows = [{"symbol": "X", "day0_date": "2026-01-01", "category": "Earnings",
                 "sentiment_bucket": "Strong Positive", "gap_pct": 1,
                 "ret_1d_pct": 2, "abn_1d_pct": 1}] * 10
        self.assertEqual(derive_rule_rows(pd.DataFrame(rows)), [])

    def test_only_holdout_verified_phrases_affect_scoring(self):
        policy = NewsPolicy(str.lower, lambda _: False, lambda _: False, lambda _: "Earnings",
                            lambda *_: 0.8, lambda _: "Strong Positive", frozenset({"Earnings"}))
        phrase = {"pattern": "raises guidance", "source": "llm_phase1_verified",
                  "samples": 20, "holdout_samples": 5, "avg_ret_1d": 3, "win_rate": 75}
        result = analyze_stock({"symbol": "X", "company_name": "Example"},
                               [{"title": "Company raises guidance"}], {"X": {"last_close": 100}},
                               {}, {"buy_threshold": 60, "strong_buy_threshold": 75},
                               None, policy, "last_close_usd", [phrase])
        self.assertEqual(result["expected_move_pct"], 3)
        self.assertIn("raises guidance", result["matched_patterns_json"])
