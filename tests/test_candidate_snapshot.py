import json
import tempfile
import unittest
from pathlib import Path

from stock_core.candidate_snapshot import candidate_snapshot, write_candidate_snapshot


class CandidateSnapshotTests(unittest.TestCase):
    def test_refresh_replaces_existing_candidates_and_records_dates(self):
        enrichment = {"updated_utc": "2026-07-06 03:00 UTC", "stocks": {
            "X.NS": {"symbol": "X.NS", "market": "India", "composite_score_0_100": 70},
            "AAPL": {"symbol": "AAPL", "market": "US", "composite_score_0_100": 80},
            "Y.NS": {"symbol": "Y.NS", "market": "India", "composite_score_0_100": 90},
        }}
        dates = {"india": "2026-07-06", "us": "2026-07-03"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enriched_candidates.json"
            path.write_text('{"india": [{"symbol": "OLD"}]}', encoding="utf-8")
            write_candidate_snapshot(directory, enrichment, dates)
            result = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([r["symbol"] for r in result["india"]], ["Y.NS", "X.NS"])
            self.assertEqual(result["us"][0]["symbol"], "AAPL")
            self.assertEqual(result["source_report_dates"], dates)

    def test_missing_market_does_not_reuse_old_candidates(self):
        result = candidate_snapshot({"stocks": {"X.NS": {"symbol": "X.NS"}}}, {"india": "2026-07-06"})
        self.assertEqual(result["us"], [])
