import json
import os
import tempfile
import unittest
from pathlib import Path

from publish_forward_ledger import merge_inputs
from forward_validate import write_validation_summary
from stock_core.forward_validation import read_jsonl


class PublishForwardLedgerTests(unittest.TestCase):
    def test_rebuilds_reports_without_price_download(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                write_validation_summary()
                self.assertTrue(Path("docs/forward_validation.json").exists())
                self.assertTrue(Path("docs/model_intelligence.json").exists())
                self.assertTrue(Path("data/forward_price_report.csv").exists())
            finally:
                os.chdir(previous)

    def test_merges_new_ids_without_overwriting_published_records(self):
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / "source", Path(directory) / "destination"
            for root, rows in ((source, [{"id": "a", "value": 2}, {"id": "b"}]),
                               (destination, [{"id": "a", "value": 1}, {"id": "c"}])):
                (root / "data").mkdir(parents=True)
                (root / "data/forward_predictions.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            merge_inputs(source, destination)
            merge_inputs(source, destination)
            rows = read_jsonl(destination / "data/forward_predictions.jsonl")
            self.assertEqual(rows, [{"id": "a", "value": 1}, {"id": "c"}, {"id": "b"}])

    def test_keeps_published_llm_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / "source", Path(directory) / "destination"
            for root, content in ((source, "new"), (destination, "published")):
                (root / "data").mkdir(parents=True)
                (root / "data/llm_forward_india_2026-07-06.json").write_text(content, encoding="utf-8")
            merge_inputs(source, destination)
            self.assertEqual((destination / "data/llm_forward_india_2026-07-06.json").read_text(), "published")
