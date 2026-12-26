"""Traceable news evidence and conservative headline sentiment diagnostics."""
import csv
import re
from pathlib import Path

from stock_core.forward_validation import parse_news_evidence, read_jsonl

NEWS_COLUMNS = ("date", "market", "symbol", "captured_at", "title", "url", "published_at",
                "category", "sentiment", "context_sentiment", "sentiment_label",
                "used_for_scoring", "veto", "noise")

POSITIVE = ("beats estimates", "beat estimates", "raises guidance", "raised guidance",
            "profit rises", "revenue growth", "buyback", "upgrade", "order win")
NEGATIVE = ("misses estimates", "missed estimates", "cuts guidance", "cut guidance",
            "profit warning", "downgrade", "fraud", "bankruptcy", "loss widens")
NEGATION = {"no", "not", "never", "without", "denies", "denied"}


def headline_context(title, analyzer, fallback=0.0):
    """An experimental diagnostic. The production score remains unchanged."""
    lower = title.lower()
    base = analyzer.polarity_scores(title)["compound"] if analyzer is not None else fallback
    hits = {"positive": [], "negative": []}
    negated = False
    for label, phrases in (("positive", POSITIVE), ("negative", NEGATIVE)):
        for phrase in phrases:
            for match in re.finditer(r"\b" + re.escape(phrase) + r"\b", lower):
                preceding = re.findall(r"\b\w+\b", lower[max(0, match.start()-35):match.start()])[-3:]
                if not any(word in NEGATION for word in preceding):
                    hits[label].append(phrase)
                else:
                    negated = True
    if hits["positive"] and hits["negative"]:
        label = "MIXED"
    elif hits["positive"]:
        label = "POSITIVE"
    elif hits["negative"]:
        label = "NEGATIVE"
    elif negated:
        label = "NEUTRAL"
        base *= 0.5
    else:
        label = "POSITIVE" if base >= 0.15 else "NEGATIVE" if base <= -0.15 else "NEUTRAL"
    adjustment = 0.15 * (bool(hits["positive"]) - bool(hits["negative"]))
    return {"context_sentiment": round(max(-1, min(1, base + adjustment)), 4),
            "sentiment_label": label}


def news_link_rows(predictions):
    rows = []
    for prediction in predictions:
        seen = set()
        for item in parse_news_evidence(prediction.get("news_evidence")):
            url = str(item.get("url") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            rows.append({
                **{k: prediction.get(k) for k in ("date", "market", "symbol", "captured_at")},
                **{k: item.get(k) for k in NEWS_COLUMNS if k not in
                   ("date", "market", "symbol", "captured_at")},
            })
    return rows


def write_news_links(predictions_path, output_path):
    rows = news_link_rows(read_jsonl(predictions_path))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=NEWS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
