import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import enrichment_helpers as helpers
import llm_top10_news


class EnrichmentTests(unittest.TestCase):
    def test_bundle_and_renderers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "stock_enrichment.json").write_text(
                json.dumps({"stocks": {"ABC": {"pe": 12}}}), encoding="utf-8")
            (folder / "sector_heatmap.json").write_text(
                json.dumps({"india": {"sectors": [{"sector": "Tech", "ret_1m_pct": 2}]}}),
                encoding="utf-8")
            (folder / "watchlist_alerts.json").write_text(
                json.dumps({"alerts": [{"symbol": "ABC", "flags": ["Earnings"]}]}), encoding="utf-8")
            bundle = helpers.load_enrichment_bundle(folder)
            self.assertIn("PE=12", helpers.format_stock_enrichment_suffix("ABC", bundle["stock_enrichment"]["stocks"]))
            self.assertIn("Tech", helpers.render_sector_heatmaps_html(bundle["sector_heatmap"]))
            self.assertIn("Earnings", helpers.render_watchlist_alert_chips_html(bundle["watchlist_alerts"]))
            self.assertIn("Earnings", helpers.format_watchlist_alerts_text(folder))

    @patch.object(llm_top10_news, "post_gemini_with_retry", return_value=None)
    @patch.object(llm_top10_news.requests, "get")
    def test_gemini_failure_is_skipped(self, _get, _post):
        result = llm_top10_news.call_gemini("test", dt.date(2026, 1, 1), [], [], "", "", {}, {})
        self.assertEqual(result, [])
