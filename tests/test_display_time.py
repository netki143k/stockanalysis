import datetime as dt
import unittest

from stock_core.display_time import format_ist
from stock_core.forward_validation import capture_window_reason


class DisplayTimeTests(unittest.TestCase):
    def test_utc_and_market_offsets_display_in_ist(self):
        self.assertEqual(format_ist("2026-12-26 20:50 UTC"), "2026-12-27 02:20 IST")
        self.assertEqual(format_ist("2026-07-06T09:30:00-04:00"), "2026-07-06 19:00 IST")
        self.assertEqual(format_ist("2026-07-06"), "2026-07-06")
        self.assertEqual(format_ist("Not run yet"), "Not run yet")

    def test_weekend_and_opening_are_excluded(self):
        utc = dt.timezone.utc
        self.assertEqual(capture_window_reason("india", dt.datetime(2026, 12, 26, 21, 18, tzinfo=utc)), "weekend")
        self.assertEqual(capture_window_reason("us", dt.datetime(2026, 7, 6, 13, 30, tzinfo=utc)), "outside_pre_market_window")
        self.assertEqual(capture_window_reason("us", dt.datetime(2026, 7, 6, 13, 0, tzinfo=utc)), "")
