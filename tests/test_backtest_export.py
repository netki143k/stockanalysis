import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import test_30d_and_export as exporter


class BacktestExportTests(unittest.TestCase):
    def test_pct_columns_are_not_rescaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "signals.csv"
            pd.DataFrame([
                {"date": "2026-01-01", "symbol": "X", "rating": "BUY", "score": 70,
                 "actual_1d_pct": 0.2, "pred_1d_pct": 0.1},
                {"date": "2026-01-01", "symbol": "X", "rating": "BUY", "score": 60,
                 "actual_1d_pct": 0.2, "pred_1d_pct": 0.1},
            ]).to_csv(path, index=False)
            frame, error = exporter._load_market_df(path, "India (NSE)")
            self.assertEqual(error, "")
            self.assertEqual(len(frame), 1)
            self.assertAlmostEqual(frame.iloc[0]["actual_1d_pct"], 0.2)

    @patch.object(exporter, "_fetch_benchmark_returns", return_value={"2026-01-01": 0.1})
    def test_curve_deducts_cost_once_per_buy(self, _benchmark):
        frame = pd.DataFrame([
            {"date": "2026-01-01", "symbol": "X", "verdict": "BUY", "score": 70,
             "actual_1d_pct": 1.0, "pred_1d_pct": 0.8, "headline": "news"},
            {"date": "2026-01-01", "symbol": "X", "verdict": "BUY", "score": 60,
             "actual_1d_pct": 1.0, "pred_1d_pct": 0.7, "headline": "more news"},
        ])
        result = exporter._summarize_market(frame, "India (NSE)", "^NSEI")
        self.assertEqual(result["total"], 1)
        self.assertAlmostEqual(result["buy_cum_return_pct"], 0.8)
        self.assertEqual(result["daily_curve"][0]["buy_count"], 1)
