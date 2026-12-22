#!/usr/bin/env python3
"""
Finds the exact publication time of the news in gold_topics_news.csv and writes it to the column
published_utc (UTC). Most rows have only a date there: 07:00:00 / 08:00:00 is midnight in California.

The time is taken from the news page itself: datePublished, article:published_time and similar tags.
It is accepted only with a time zone and only if it is close to the date in the file (-24h .. +48h),
otherwise the value stays empty. A clock time that a site repeats too often (gold.org: 12:00:00) is a
default stamp, not a real time, and is dropped too. The column `date` is not changed.

One request per page, one request at a time per site; a site that refuses automated requests
(401 / 403 / 429 several times in a row) is not asked again in this run.
Answers are saved in annotation_work/news_times.jsonl, pages already checked are not requested again.

  python3 fill_news_time.py fetch           # annotated news with gold_impact != 0, then writes the column
  python3 fill_news_time.py fetch --all     # all annotated news
  python3 fill_news_time.py write           # rewrites the column from saved answers, no requests
"""

import argparse
import collections
import concurrent.futures as cf
import csv
import html
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import requests

import add_gold_news_features as gold

CACHE = os.path.join("annotation_work", "news_times.jsonl")
COL = gold.TIME_COL
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; news-time-check/0.1)", "Accept": "text/html"}
SITES_AT_ONCE = 48
MAX_REFUSALS = 4
MAX_BYTES = 3_000_000
DEFAULT_SHARE, DEFAULT_MIN = 0.2, 10     # same clock time in 20% of a site's news (at least 10) = default stamp
EARLIEST, LATEST = timedelta(hours=-24), timedelta(hours=48)

_NAMES = (r"article:published_time|og:article:published_time|published_time|datePublished|parsely-pub-date|"
          r"publish-?date|pubdate|og:pubdate|date|dc\.date(?:\.issued)?|sailthru\.date|article\.published|"
          r"cXenseParse:recs:publishtime")
PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r'"datePublished"\s*:\s*"([^"]{8,40})"',
    rf'<meta[^>]+(?:property|name|itemprop)=["\'](?:{_NAMES})["\'][^>]*?content=["\']([^"\']{{8,40}})["\']',
    rf'<meta[^>]+content=["\']([^"\']{{8,40}})["\'][^>]*?(?:property|name|itemprop)=["\'](?:{_NAMES})["\']',
    r'"(?:publishedAt|published_at|firstPublished|publishDate|first_published_at|publishedDate|pubDate)\\?"'
    r'\s*:\s*\\?"([^"\\]{8,40})',
    r'<time[^>]+datetime=["\']([^"\']{8,40})["\']')]
ISO = re.compile(r"(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d)(?::(\d\d))?(?:[.,]\d+)?\s*(Z|UTC|GMT|[+-]\d\d:?\d\d)?")


def parse_time(raw):
    """UTC datetime, or None when there is no time of day or no time zone."""
    raw = html.unescape(raw).strip()
    try:
        m = ISO.match(raw)
        if m:
            tz = m[4]
            if not tz:
                return None
            tz = "+00:00" if tz in ("Z", "UTC", "GMT") else tz if ":" in tz else f"{tz[:3]}:{tz[3:]}"
            t = datetime.fromisoformat(f"{m[1]}T{m[2]}:{m[3] or '00'}{tz}")
        else:
            t = parsedate_to_datetime(raw)
            if t.tzinfo is None:
                return None
    except (ValueError, TypeError, IndexError):
        return None
    if (t.hour, t.minute, t.second) == (0, 0, 0):       # date only
        return None
    return t.astimezone(timezone.utc)


def page_time(text):
    for p in PATTERNS:
        for raw in p.findall(text)[:3]:
            t = parse_time(raw)
            if t:
                return t
    return None


def fetch(session, url):
    """(status, UTC time or None)"""
    try:
        with session.get(url, headers=HEADERS, timeout=(5, 10), stream=True) as r:
            if r.status_code != 200:
                return f"http {r.status_code}", None
            body, start = b"", time.time()
            for part in r.iter_content(65536):
                body += part
                if len(body) > MAX_BYTES or time.time() - start > 15:
                    break
            t = page_time(body.decode(r.encoding or "utf-8", "replace"))
    except (requests.RequestException, LookupError) as e:
        return f"error {type(e).__name__}", None
    return ("ok", t) if t else ("no time on page", None)


def site_of(row):
    return urlsplit(row["url"]).netloc.removeprefix("www.")


def load_cache():
    if not os.path.exists(CACHE):
        return {}
    with open(CACHE, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def fetch_all(rows):
    have = load_cache()
    sites = {}
    for r in rows:
        if gold.news_id(r) not in have:
            sites.setdefault(site_of(r), []).append(r)
    total = sum(map(len, sites.values()))
    print(f"{total:,} pages on {len(sites):,} sites", flush=True)
    lock, os_dir = threading.Lock(), os.path.dirname(CACHE)
    os.makedirs(os_dir, exist_ok=True)

    with open(CACHE, "a", encoding="utf-8") as out:
        def site(news):
            session, refused = requests.Session(), 0
            for r in news:
                status, t = fetch(session, r["url"])
                refused = refused + 1 if status in ("http 401", "http 403", "http 429") else 0
                with lock:
                    out.write(json.dumps({"id": gold.news_id(r), "status": status,
                                          "utc": t.strftime("%Y-%m-%d %H:%M:%S") if t else ""}) + "\n")
                    out.flush()
                if refused >= MAX_REFUSALS:
                    return
        with cf.ThreadPoolExecutor(SITES_AT_ONCE) as ex:
            list(ex.map(site, sorted(sites.values(), key=len, reverse=True)))


def write():
    cache, rows = load_cache(), gold.load_news()
    far = default = 0
    clocks = collections.defaultdict(collections.Counter)
    for r in rows:
        t = cache.get(gold.news_id(r), {}).get("utc", "")
        if t and not EARLIEST <= datetime.fromisoformat(t) - datetime.fromisoformat(r["date"]) <= LATEST:
            t, far = "", far + 1
        r[COL] = t
        if t:
            clocks[site_of(r)][t[11:]] += 1
    for r in rows:
        c = clocks[site_of(r)]
        k = c[r[COL][11:]] if r[COL] else 0
        if k >= DEFAULT_MIN and k >= DEFAULT_SHARE * c.total():
            r[COL], default = "", default + 1
    gold.save_news(rows)
    print(f"{COL}: filled {sum(bool(r[COL]) for r in rows):,} of {len(cache):,} checked pages; rejected: "
          f"{far:,} far from the date in the file, {default:,} default stamps")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "write"])
    ap.add_argument("--all", action="store_true", help="all annotated news, not only gold_impact != 0")
    args = ap.parse_args()
    if args.cmd == "fetch":
        fetch_all([r for r in gold.load_news() if r["gold_impact"] and (args.all or float(r["gold_impact"]))])
    write()


if __name__ == "__main__":
    main()
