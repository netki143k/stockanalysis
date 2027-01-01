import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests
from stock_core import rss


class FeedTests(unittest.TestCase):
    def test_success_counts_empty_feed(self):
        response = SimpleNamespace(status_code=200, content=b"feed", raise_for_status=lambda: None)
        with patch.object(rss, "_wait_for_slot"), patch.object(rss, "_stats", rss.Counter()), \
             patch.object(rss.requests, "get", return_value=response), \
             patch.object(rss.feedparser, "parse", return_value=SimpleNamespace(entries=[])):
            rss.read_feed("https://example.com/rss")
            self.assertEqual(rss.feed_stats(), {"successful": 1, "empty": 1})

    def test_rate_limit_pauses_other_workers(self):
        def fail():
            raise requests.HTTPError("429")
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "20"}, raise_for_status=fail)
        with patch.object(rss, "_wait_for_slot"), patch.object(rss, "_next_request", 0), \
             patch.object(rss, "_stats", rss.Counter()), patch.object(rss.time, "monotonic", return_value=100), \
             patch.object(rss.requests, "get", return_value=response):
            with self.assertRaises(requests.HTTPError):
                rss.read_feed("https://example.com/rss")
            self.assertEqual(rss._next_request, 120)
            self.assertEqual(rss.feed_stats()["request_errors"], 1)
