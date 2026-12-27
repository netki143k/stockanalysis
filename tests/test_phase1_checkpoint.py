import tempfile
import unittest
from pathlib import Path

import pandas as pd

from run_phase1_1000 import normalize_event_columns, prepare_event_checkpoint, save_event_chunk


class Phase1CheckpointTests(unittest.TestCase):
    def test_legacy_checkpoint_appends_with_matching_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            pd.DataFrame([{
                "symbol": "AAA", "day0_date": "2025-01-02", "title": "Old news",
                "link": "https://example.com/old", "category": "earnings",
            }]).to_csv(path, index=False)
            columns = prepare_event_checkpoint(path)
            save_event_chunk(path, [{
                "symbol": "BBB", "event_date": "2025-01-03", "headline": "New news",
                "category": "earnings",
            }], columns, False)
            result = pd.read_csv(path)
            self.assertEqual(result["event_date"].tolist(), ["2025-01-02", "2025-01-03"])
            self.assertEqual(result["headline"].tolist(), ["Old news", "New news"])
            self.assertEqual(result.loc[1, "day0_date"], "2025-01-03")
            self.assertEqual(result.loc[1, "title"], "New news")
            self.assertEqual(result.loc[0, "link"], "https://example.com/old")

    def test_existing_canonical_values_take_precedence(self):
        frame = pd.DataFrame({"event_date": ["2025-02-01", None],
                              "day0_date": ["2025-01-01", "2025-01-02"]})
        result = normalize_event_columns(frame)
        self.assertEqual(result["event_date"].tolist(), ["2025-02-01", "2025-01-02"])

    def test_new_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            columns = save_event_chunk(path, [{"symbol": "AAA", "event_date": "2025-01-02"}], [], True)
            save_event_chunk(path, [{"symbol": "BBB", "event_date": "2025-01-03"}], columns, False)
            self.assertEqual(pd.read_csv(path)["symbol"].tolist(), ["AAA", "BBB"])


if __name__ == "__main__":
    unittest.main()
