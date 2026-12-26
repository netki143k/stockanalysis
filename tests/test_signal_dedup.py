import unittest

import pandas as pd

from signal_dedup import unique_stock_days


class UniqueStockDaysTests(unittest.TestCase):
    def test_selects_highest_score_without_using_outcome(self):
        rows = pd.DataFrame([
            {"date": "2026-01-01", "symbol": " aapl ", "score": 70, "actual_1d_pct": -2},
            {"date": "2026-01-01", "symbol": "AAPL", "score": 60, "actual_1d_pct": 9},
            {"date": "2026-01-02", "symbol": "AAPL", "score": 50, "actual_1d_pct": 1},
        ])
        result = unique_stock_days(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["actual_1d_pct"], -2)
        self.assertEqual(result.iloc[0]["symbol"], "AAPL")
        self.assertEqual(len(rows), 3)

    def test_ties_are_stable_and_missing_keys_are_removed(self):
        rows = pd.DataFrame([
            {"date": "2026-01-01", "symbol": "X", "score": 5, "id": 1},
            {"date": "2026-01-01", "symbol": "X", "score": 5, "id": 2},
            {"date": None, "symbol": "X", "score": 9, "id": 3},
            {"date": "2026-01-01", "symbol": None, "score": 9, "id": 4},
        ])
        self.assertEqual(unique_stock_days(rows)["id"].tolist(), [1])

    def test_without_scores_uses_input_order(self):
        rows = pd.DataFrame([{"date": "2026-01-01", "symbol": "X", "id": i} for i in (2, 1)])
        self.assertEqual(unique_stock_days(rows)["id"].tolist(), [2])


if __name__ == "__main__":
    unittest.main()
