import datetime as dt
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from pathlib import Path

import pandas as pd

from stock_core.forward_validation import append_unique, capture_rows, has_session_capture, session_outcome
from walk_forward_validate import validate
from forward_validate import capture

UTC = dt.timezone.utc


class ForwardValidationTests(unittest.TestCase):
    def test_existing_capture_uses_market_local_day_and_valid_rows(self):
        now = dt.datetime(2026, 7, 7, 1, tzinfo=UTC)
        rows = [{"market": "india", "date": "2026-07-07", "quality_status": "valid"},
                {"market": "us", "date": "2026-07-06", "quality_status": "excluded"}]
        self.assertTrue(has_session_capture(rows, "india", now))
        self.assertFalse(has_session_capture(rows, "us", now))
        rows[1]["quality_status"] = "valid"
        self.assertTrue(has_session_capture(rows, "us", now))
        self.assertFalse(has_session_capture(rows, "india", now + dt.timedelta(days=1)))

    def test_weekend_capture_reports_reason_without_writing(self):
        output = StringIO()
        with patch("forward_validate.capture_window_reason", return_value="weekend"), redirect_stdout(output):
            self.assertFalse(capture("india"))
        self.assertIn("weekend", output.getvalue())
        self.assertIn("IST", output.getvalue())

    def test_capture_before_open_only_and_idempotent(self):
        day = dt.date(2026, 7, 6)
        records = [{"symbol": "AAPL", "score": 72, "rating": "BUY", "expected_move_pct": 1}]
        before = dt.datetime(2026, 7, 6, 13, 0, tzinfo=UTC)
        after = dt.datetime(2026, 7, 6, 13, 30, tzinfo=UTC)
        rows = capture_rows("us", day, records, "hash", before)
        self.assertEqual(len(rows), 1)
        self.assertEqual(capture_rows("us", day, records, "hash", after), [])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            self.assertEqual(append_unique(path, rows, "id"), 1)
            self.assertEqual(append_unique(path, rows, "id"), 0)

    def test_grade_uses_open_and_waits_for_close(self):
        day = dt.date(2026, 7, 6)
        p = {"id": "x", "market": "us", "date": str(day), "symbol": "X",
             "rating": "BUY", "score": 70, "predicted_pct": 2}
        prices = {day - dt.timedelta(days=3): (98, 100), day: (101, 103)}
        benchmark = {day: (100, 101)}
        self.assertIsNone(session_outcome(p, prices, benchmark, dt.datetime(2026, 7, 6, 19, tzinfo=UTC)))
        result = session_outcome(p, prices, benchmark, dt.datetime(2026, 7, 6, 21, tzinfo=UTC))
        self.assertAlmostEqual(result["net_pct"], (103 / 101 - 1) * 100 - 0.05, places=5)
        self.assertEqual(result["forecast_actual_pct"], 3)
        self.assertIsNone(session_outcome(p, prices, {}, dt.datetime(2026, 7, 6, 21, tzinfo=UTC)))

    def test_walk_forward_never_trains_on_test_month(self):
        frame = pd.DataFrame([
            {"date": pd.Timestamp("2026-01-05"), "symbol": "X", "category": "Earnings",
             "sentiment_bucket": "Positive", "actual": 1.0},
            {"date": pd.Timestamp("2026-02-05"), "symbol": "X", "category": "Earnings",
             "sentiment_bucket": "Positive", "actual": 100.0},
        ])
        result = validate(frame, min_train_months=1, min_samples=1)
        self.assertEqual(result.iloc[0]["predicted"], 1.0)
        self.assertTrue(result.iloc[0]["final_holdout"])
