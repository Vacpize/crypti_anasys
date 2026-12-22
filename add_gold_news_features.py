#!/usr/bin/env python3
"""
Fills gold_topics_news.csv for the first 3 years of news (2016-12-09 .. 2019-12-08):

1) Annotation by Claude, same prompts and columns as in news_bd*_annotated.csv (see annotate_news.py):
   globality, clickbait, actors, subjects, sentiment, sentiment_score, gold_impact, economy_impact.
   gold_impact is the expected effect of the headline on the gold price, -1 (falls) .. 1 (rises).
   The model sees only the headline, never the real price, so the labels do not leak the future.

2) State of the gold market right before the news, from the first 4 years of gold_dxy.csv
   (daily prices at 08:00 UTC), last WINDOW trading days:
   volatility_gold  0..1   how strongly the price moves compared with all days of those 4 years:
                           0 = the calmest day, 0.5 = a typical day, 1 = the most turbulent day
                           (percentile rank of the std of daily log returns)
   inertia_gold    -1..1   does the price keep its direction: 1 steady rise, -1 steady fall,
                           0 direction is not kept
                           = (P(t) - P(t-WINDOW)) / sum of |daily price changes|

   These are NOT on the same scale as volatility_gold / inertia_gold in news_bd*_annotated.csv
   (there: % per day and 24 hours of 30-minute prices).

Rows after the first 3 years keep empty values. Original columns and row order are not changed.

Commands (needs ANTHROPIC_API_KEY in .env, except `write`):
  python3 add_gold_news_features.py submit    # sends both annotation passes via Batch API
  python3 add_gold_news_features.py status
  python3 add_gold_news_features.py collect   # downloads results, then does `write`
  python3 add_gold_news_features.py write     # rewrites the columns from saved results, no API calls
"""

import argparse
import csv
import os

import anthropic
import numpy as np
import pandas as pd

import annotate_news as an

NEWS = "gold_topics_news.csv"
PRICES = "gold_dxy.csv"
NEWS_END = "2019-12-09"        # first 3 years of news (exclusive)
PRICES_END = "2020-12-09"      # first 4 years of prices (exclusive)
WINDOW = 10                    # trading days
MIN_DAYS = 5                   # fewer daily changes than this -> empty value
ORIG_COLS = ["date", "news", "description", "url", "publisher", "topics"]
ANNOT_COLS = an.NEW_COLS + an.IMPACT_COLS
PRICE_COLS = ["volatility_gold", "inertia_gold"]

# separate result files, so the annotation of news_bd1/news_bd2 is not touched
for _task, _name in (("base", "gold"), ("impact", "gold_impact")):
    _sys, _schema, _, _ = an.TASKS[_task]
    an.TASKS[_task] = (_sys, _schema, os.path.join(an.WORK_DIR, f"results_{_name}.jsonl"),
                       os.path.join(an.WORK_DIR, f"batches_{_name}.json"))


def load_news():
    with open(NEWS, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return rows


def headlines(rows):
    """[(row number in the file, headline)] for the first 3 years."""
    return [(i, r["news"]) for i, r in enumerate(rows) if r["date"] < NEWS_END]


def price_features():
    p = pd.read_csv(PRICES, parse_dates=["timestamp"]).sort_values("timestamp")
    p = p[p["timestamp"] < PRICES_END].set_index("timestamp")["gold_usd_oz"]
    step = p.diff()
    n = step.rolling(WINDOW, min_periods=MIN_DAYS).count()
    vol = np.log(p).diff().rolling(WINDOW, min_periods=MIN_DAYS).std()
    inertia = step.rolling(WINDOW, min_periods=MIN_DAYS).sum() / step.abs().rolling(WINDOW, min_periods=MIN_DAYS).sum()
    out = pd.DataFrame({"volatility_gold": (vol.rank() - 1) / (vol.count() - 1),
                        "inertia_gold": inertia.clip(-1, 1)})
    return out.where(n >= MIN_DAYS).round(3).rename_axis("time").reset_index()


def news_price_features(rows, idx):
    t = pd.to_datetime(pd.Series([rows[i]["date"] for i in idx]))
    # 07:00:00 / 08:00:00 is a "date only" stamp (midnight in California, summer / winter time):
    # both mean the start of the same day, so both get that day's 08:00 price
    t = t.where(t.dt.strftime("%H:%M:%S") != "07:00:00", t + pd.Timedelta("1h"))
    left = pd.DataFrame({"time": t.astype("datetime64[ns]"), "row": idx}).sort_values("time", kind="stable")
    feats = price_features()
    feats["time"] = feats["time"].astype("datetime64[ns]")
    m = pd.merge_asof(left, feats, on="time", direction="backward", tolerance=pd.Timedelta("5D"))
    return m.set_index("row")[PRICE_COLS]


def write():
    rows = load_news()
    idx = [i for i, _ in headlines(rows)]
    base, impact = ({int(k): v for items in an.load_done(an.TASKS[t][2]).values() for k, v in items.items()}
                    for t in ("base", "impact"))
    price = news_price_features(rows, idx)
    for r in rows:
        r.update(dict.fromkeys(ANNOT_COLS + PRICE_COLS, ""))
    for i in idx:
        r, a, m = rows[i], base.get(i), impact.get(i)
        if a:
            r.update(globality=an.clamp(a["globality"], 0, 1), clickbait=an.clamp(a["clickbait"], 0, 1),
                     actors="|".join(dict.fromkeys(s.strip() for s in a["actors"] if s.strip())),
                     subjects="|".join(a["subjects"]), sentiment=a["sentiment"],
                     sentiment_score=an.clamp(a["sentiment_score"], -1, 1))
        if m:
            r.update({c: an.clamp(m[c], -1, 1) for c in an.IMPACT_COLS})
        for c in PRICE_COLS:
            v = price.at[i, c]
            r[c] = "" if pd.isna(v) else v
    tmp = NEWS + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ORIG_COLS + ANNOT_COLS + PRICE_COLS, delimiter=";", quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, NEWS)
    print(f"{NEWS}: {len(rows):,} rows, first 3 years {len(idx):,}: annotated {len(base):,}, "
          f"impact {len(impact):,}, price features {int(price['volatility_gold'].notna().sum()):,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["submit", "status", "collect", "write"])
    cmd = ap.parse_args().cmd
    if cmd != "write":
        an.load_env()
        client = anthropic.Anthropic()
        an.load_rows = load_news
        an.all_headlines = headlines
        an.write_outputs = lambda data: None      # the output file is written once, by write()
        for task in ("base", "impact"):
            an.use_task(task)
            {"submit": an.cmd_submit, "status": an.cmd_status, "collect": an.cmd_collect}[cmd](
                client, argparse.Namespace(limit=0))
    if cmd in ("collect", "write"):
        write()


if __name__ == "__main__":
    main()
