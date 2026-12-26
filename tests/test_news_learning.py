import datetime as dt
import json
import unittest

import pandas as pd

from llm_top10_news import validate_picks
from phase1_llm_rule_refiner import _pattern_events, _verify_rule
from stock_core.forward_validation import capture_rows
from stock_core.news_evidence import headline_context, news_link_rows


class NewsLearningTests(unittest.TestCase):
    def test_five_distinct_stock_days_required(self):
        rows = [{"symbol": "X", "date": f"2026-01-0{i}", "headline_lc": "raises guidance",
                 "ret_1d_pct": 2, "excess_1d_pct": 1, "vol_ratio_20d": 1}
                for i in range(1, 6)]
        four = pd.DataFrame(rows[:4] + [rows[0]] * 10)
        self.assertEqual(len(_pattern_events(four, "raises guidance")), 4)
        self.assertFalse(_verify_rule(four, "raises guidance", "BULLISH")["passed"])
        self.assertTrue(_verify_rule(pd.DataFrame(rows), "raises guidance", "BULLISH")["passed"])
        missing = pd.DataFrame(rows).assign(excess_1d_pct=float("nan"))
        self.assertFalse(_verify_rule(missing, "raises guidance", "BULLISH")["passed"])

    def test_news_links_and_context_are_preserved(self):
        context = headline_context("Company raises guidance but cuts guidance elsewhere", None)
        self.assertEqual(context["sentiment_label"], "MIXED")
        self.assertEqual(headline_context("Company denies fraud", None)["sentiment_label"], "NEUTRAL")
        evidence = [{"title": "Raises guidance", "url": "https://example.com/news",
                     "used_for_scoring": True, **context}]
        rows = capture_rows("us", dt.date(2026, 7, 6), [{
            "symbol": "X", "score": 70, "news_count": 1, "last_close_usd": 100,
            "top_headline": "Raises guidance", "news_evidence_json": json.dumps(evidence),
        }], "rules", dt.datetime(2026, 7, 6, 13, tzinfo=dt.timezone.utc))
        self.assertEqual(rows[0]["top_headline_url"], evidence[0]["url"])
        self.assertEqual(news_link_rows(rows)[0]["url"], evidence[0]["url"])

    def test_llm_picks_require_matching_source(self):
        allowed = {"US": {"X": {"https://example.com/news": {
            "title": "Original headline", "sentiment_label": "MIXED"}}}}
        picks = [
            {"market": "US", "symbol": "X", "impact": "BULLISH", "score": 80,
             "url": "https://example.com/invented"},
            {"market": "US", "symbol": "X", "impact": "BULLISH", "score": 80,
             "url": "https://example.com/news", "headline": "Invented headline"},
        ]
        result = validate_picks(picks, allowed)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["headline"], "Original headline")
