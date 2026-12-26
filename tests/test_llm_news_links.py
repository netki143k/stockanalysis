import json
import tempfile
import unittest
from pathlib import Path

from tabbed_dashboard_builder import _build_tab_llm_feed


class LlmNewsLinkTests(unittest.TestCase):
    def test_saved_article_and_legacy_search_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp)
            (docs / "llm_top10_news.json").write_text(json.dumps({"top10": [
                {"symbol": "X", "headline": "Earnings <beat>", "url": "https://example.com/a?x=1&y=2"},
                {"symbol": "Y", "headline": "Legacy story", "url": "javascript:alert(1)"},
            ]}), encoding="utf-8")
            page = _build_tab_llm_feed(docs)
            self.assertIn('href="https://example.com/a?x=1&amp;y=2"', page)
            self.assertIn("Earnings &lt;beat&gt;", page)
            self.assertIn("Read original article", page)
            self.assertIn("https://news.google.com/search?", page)
            self.assertNotIn("javascript:", page)
