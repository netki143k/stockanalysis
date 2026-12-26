import datetime as dt
import tempfile
import unittest
from pathlib import Path

from stock_core.forward_validation import capture_rows, session_outcome
from stock_core.price_report import previous_session_rows, price_report_rows, write_price_report


class PriceReportTests(unittest.TestCase):
    def test_forecast_then_actual_close(self):
        day = dt.date(2026, 7, 6)
        now = dt.datetime(2026, 7, 6, 13, tzinfo=dt.timezone.utc)
        prediction = capture_rows("us", day, [{
            "symbol": "X", "score": 70, "news_count": 1, "last_close_usd": 100,
            "expected_move_pct": 2, "rating": "BUY",
        }], "rules", now)[0]
        pending = price_report_rows([prediction], [])[0]
        self.assertEqual(pending["predicted_close"], 102)
        self.assertEqual(pending["status"], "PENDING")
        self.assertIsNone(pending["actual_close"])
        outcome = session_outcome(
            prediction, {day - dt.timedelta(days=3): (99, 100), day: (101, 103)},
            {day: (100, 101)}, dt.datetime(2026, 7, 6, 21, tzinfo=dt.timezone.utc))
        validated = price_report_rows([prediction], [outcome])[0]
        self.assertEqual(validated["actual_close"], 103)
        self.assertEqual(validated["price_error"], -1)
        self.assertEqual(validated["status"], "VALIDATED")

    def test_empty_report_has_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_price_report(path / "p.jsonl", path / "o.jsonl", path / "report.csv")
            self.assertIn("predicted_close", (path / "report.csv").read_text(encoding="utf-8"))

    def test_previous_session_uses_latest_completed_date_per_market(self):
        predictions = [
            {"id": f"{market}:{day}", "market": market, "date": day, "symbol": "X",
             "quality_status": "valid", "score": 70, "rating": "BUY"}
            for market in ("india", "us")
            for day in ("2026-07-02", "2026-07-03", "2026-07-06")
        ]
        # Monday before either market opens, with no weekend predictions.
        now = dt.datetime(2026, 7, 6, 2, 30, tzinfo=dt.timezone.utc)
        rows = previous_session_rows(predictions, [], now)
        self.assertEqual({(r["market"], r["date"]) for r in rows},
                         {("india", "2026-07-03"), ("us", "2026-07-03")})
        self.assertTrue(all(r["status"] == "PENDING" for r in rows))
