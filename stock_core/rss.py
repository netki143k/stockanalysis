"""Read news feeds with bounded network timeouts."""
import feedparser
import requests


def read_feed(url):
    response = requests.get(url, timeout=(5, 15))
    response.raise_for_status()
    return feedparser.parse(response.content)
