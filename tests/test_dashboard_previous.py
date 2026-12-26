import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from tabbed_dashboard_builder import _build_tab_previous_session


class PreviousDashboardTests(unittest.TestCase):
    def test_empty_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel = _build_tab_previous_session(Path(tmp), dt.datetime.now(dt.timezone.utc))
            self.assertIn("No completed captured sessions", panel)

    def test_prices_and_headlines_are_rendered_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prediction = {
                "id": "us:2026-07-03:X", "market": "us", "date": "2026-07-03",
                "symbol": "X", "company_name": "Example", "currency": "USD",
                "quality_status": "valid", "rating": "BUY", "score": 72,
                "reference_close": 100, "predicted_close": 102, "top_headline": "<script>bad</script>",
            }
            outcome = {"id": prediction["id"], "actual_close": 103}
            (folder / "forward_predictions.jsonl").write_text(json.dumps(prediction) + "\n", encoding="utf-8")
            (folder / "forward_outcomes.jsonl").write_text(json.dumps(outcome) + "\n", encoding="utf-8")
            now = dt.datetime(2026, 7, 6, 12, tzinfo=dt.timezone.utc)
            panel = _build_tab_previous_session(folder, now)
            self.assertIn("USD 102.00", panel)
            self.assertIn("USD 103.00", panel)
            self.assertIn("&lt;script&gt;", panel)
            self.assertNotIn("<script>", panel)
