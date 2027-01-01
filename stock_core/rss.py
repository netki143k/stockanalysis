"""Read news feeds with bounded timeouts and shared rate limiting."""
import threading
import time
from collections import Counter

import feedparser
import requests

_lock = threading.Lock()
_next_request = 0.0
_stats = Counter()
_INTERVAL = 0.25


def _wait_for_slot():
    global _next_request
    while True:
        with _lock:
            now = time.monotonic()
            delay = _next_request - now
            if delay <= 0:
                _next_request = now + _INTERVAL
                return
        time.sleep(min(delay, 1.0))


def feed_stats():
    with _lock:
        return dict(_stats)


def read_feed(url):
    global _next_request
    _wait_for_slot()
    try:
        response = requests.get(url, timeout=(5, 15))
        if response.status_code in (429, 503):
            try:
                pause = max(10, min(60, float(response.headers.get("Retry-After", 10))))
            except (TypeError, ValueError):
                pause = 10
            with _lock:
                _next_request = max(_next_request, time.monotonic() + pause)
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        with _lock:
            _stats["successful"] += 1
            if not feed.entries:
                _stats["empty"] += 1
        return feed
    except requests.RequestException:
        with _lock:
            _stats["request_errors"] += 1
        raise
