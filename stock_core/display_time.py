"""Format instants for people in Indian Standard Time. Keep stored instants UTC."""
import datetime as dt
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def format_ist(value=None):
    """Format an aware datetime or an ISO/legacy UTC timestamp for display.

    Date-only values and unrecognized strings are returned unchanged.
    """
    if value is None:
        value = dt.datetime.now(dt.timezone.utc)
    if isinstance(value, str):
        original = value
        if value.endswith(" UTC"):
            value = value[:-4] + "+00:00"
        if "T" not in value and " " not in value:
            return original
        try:
            value = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return original
    if not isinstance(value, dt.datetime) or value.tzinfo is None:
        return str(value)
    return value.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
