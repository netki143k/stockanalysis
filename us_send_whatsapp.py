"""
Send the latest US pre-market report summary to WhatsApp via CallMeBot.

Required environment variables (GitHub Actions Secrets):
  CALLMEBOT_PHONE   Your WhatsApp number with country code, digits only (e.g. 9198XXXXXXXX)
  CALLMEBOT_APIKEY  Your CallMeBot API key
"""

from __future__ import annotations

import datetime as dt
import os
import urllib.parse
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ET = ZoneInfo("America/New_York")


def build_message(report_path: Path, top_n: int = 10) -> str:
    df = pd.read_csv(report_path)
    today = dt.datetime.now(ET).strftime("%d %b %Y")
    lines = [f"*US Pre-Market Report ({today})*", ""]

    if df.empty:
        lines.append("No US stocks scored today.")
        return "\n".join(lines)

    for _, row in df.head(top_n).iterrows():
        sym = str(row["symbol"])
        rating = str(row["rating"])
        score = row["score"]
        close = row["last_close_usd"]
        move = row["expected_move_pct"]
        upside = row["upside_p75_pct"]
        sign = "+" if float(move) >= 0 else ""
        lines.append(
            f"- *{sym}* (${close}) | {rating} ({score}) | Est: {sign}{move}% (P75: {upside}%)"
        )

    lines.append("")
    lines.append("Personal research only, not financial advice.")
    return "\n".join(lines)


def send_callmebot(phone: str, apikey: str, message: str) -> None:
    encoded = urllib.parse.quote(message)
    url = f"https://api.callmebot.com/whatsapp.php?phone={phone}&text={encoded}&apikey={apikey}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    print("US WhatsApp notification sent.")


def main() -> None:
    phone = os.environ.get("CALLMEBOT_PHONE", "").strip()
    apikey = os.environ.get("CALLMEBOT_APIKEY", "").strip()
    if not phone or not apikey:
        raise EnvironmentError("Missing CALLMEBOT_PHONE or CALLMEBOT_APIKEY environment variable.")

    reports = sorted(Path("data_us").glob("premarket_report_*.csv"))
    if not reports:
        raise FileNotFoundError("No premarket_report_*.csv found in data_us/.")

    msg = build_message(reports[-1], top_n=10)
    print(msg)
    send_callmebot(phone, apikey, msg)


if __name__ == "__main__":
    main()
