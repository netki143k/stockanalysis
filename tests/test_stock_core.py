import unittest

from stock_core.rating import assign_rating
from stock_core.stock_analysis import NewsPolicy, analyze_stock


class RatingTests(unittest.TestCase):
    def test_existing_rating_boundaries_and_filters(self):
        self.assertEqual(assign_rating(90, 60, 75, True, True, 50, True)[0], "AVOID")
        self.assertEqual(assign_rating(75, 60, 75, False, True, 50, True)[0], "STRONG BUY")
        self.assertEqual(assign_rating(75, 60, 75, False, False, 50, True)[0], "HOLD")
        self.assertEqual(assign_rating(75, 60, 75, False, True, 76, True)[0], "BUY")
        self.assertEqual(assign_rating(60, 60, 75, False, True, 50, False)[0], "BUY")
        self.assertEqual(assign_rating(44, 60, 75, False, True, 50, True)[0], "AVOID")

    def test_market_policy_and_price_field_are_injected(self):
        policy = NewsPolicy(
            str.lower, lambda title: "fraud" in title, lambda title: False,
            lambda title: "Earnings", lambda analyzer, title: 0.8,
            lambda score: "Strong Positive", frozenset({"Earnings"}),
        )
        rules = {("Earnings", "Strong Positive"): {
            "avg_1d_pct": 2, "p75_1d_pct": 3, "win_rate_pct": 80,
        }}
        result = analyze_stock(
            {"symbol": "X", "company_name": "Example"},
            [{"title": "Earnings"}, {"title": "Earnings"}],
            {"X": {"last_close": 100, "atr14": 2, "trend_ok": True}},
            rules, {"buy_threshold": 60, "strong_buy_threshold": 75},
            None, policy, "last_close_usd",
        )
        self.assertEqual(result["news_count"], 1)
        self.assertEqual(result["matched_rules"], 1)
        self.assertEqual(result["last_close_usd"], 100)
        self.assertEqual(result["stop_loss"], 97)
        self.assertEqual(result["target_price"], 106)
        self.assertEqual(result["expected_move_pct"], 2)
