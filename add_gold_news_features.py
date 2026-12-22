#!/usr/bin/env python3
"""
Fills gold_topics_news.csv for the first 5 years of news (2016-12-09 .. 2021-12-08):

1) Annotation by Claude, same prompts and columns as in news_bd*_annotated.csv (see annotate_news.py):
   globality, clickbait, actors, subjects, sentiment, sentiment_score, gold_impact, economy_impact.
   gold_impact is the expected effect of the headline on the gold price, -1 (falls) .. 1 (rises),
   here multiplied by ((forecast + 1) / 2)^2: a forecast or influential event keeps all of it,
   a recap keeps 25%, noise keeps 0. The sign does not change. In news_bd*_annotated.csv it is not
   weighted. The unweighted answers stay in annotation_work/results_gold_impact.jsonl.
   Plus two columns that exist only here (FORECAST_SYSTEM and SURPRISE_SYSTEM below):
   forecast  -1..1   does the headline look ahead or sum up what already happened:
                     1 = forecast, or an influential event that can move the gold price
                     0 = report about a change that already happened, little further effect
                    -1 = noise: no relation to the gold market, or nothing new
   surprise   0..1   how unexpected the news is for the gold market: 0 = expected, routine or unrelated,
                     1 = shock. It is the model's judgement from the wording of the headline, not a
                     difference between published figures and analysts' forecasts. It has no direction.
   The model sees only the headline, never the real price, so the labels do not leak the future.

2) State of the gold market right before the news, from gold_dxy.csv
   (daily prices at 08:00 UTC), last WINDOW trading days:
   volatility_gold  0..1   how strongly the price moves compared with all days of the first 4 years:
                           0 = the calmest day, 0.5 = a typical day, 1 = the most turbulent day
                           (percentile rank of the std of daily log returns)
   inertia_gold    -1..1   does the price keep its direction: 1 steady rise, -1 steady fall,
                           0 direction is not kept
                           = (P(t) - P(t-WINDOW)) / sum of |daily price changes|

   These are NOT on the same scale as volatility_gold / inertia_gold in news_bd*_annotated.csv
   (there: % per day and 24 hours of 30-minute prices).

Rows after the first 5 years keep empty values (except gold_delta_next). Original columns and row order are not changed.
3) gold_delta_next - what the gold price really did AFTER the news, %, all years with a known price
   (gold_dxy.csv up to 2021-12-08, then the 08:00 UTC weekday rows of crypto_price_bd.csv, the same series).
   News of day D get the move of the next trading day: from the first 08:00 UTC price after the news day is
   over to the 08:00 price one trading day later. Most news have only a date, so the day of the news itself
   is skipped: part of its move could have happened before the publication. News of a weekend belong to Friday.
   This is the answer to compare forecasts with. It is the future: never give it to a model as an input.

Removed from the file (all years), see unrelated_crypto(): news with bitcoin in the headline, and news
with another cryptocurrency in the headline when neither headline nor description is about gold.

Commands (needs ANTHROPIC_API_KEY in .env, except `write`):
  python3 add_gold_news_features.py submit    # sends all annotation passes via Batch API
  python3 add_gold_news_features.py status
  python3 add_gold_news_features.py collect   # downloads results, then does `write`
  python3 add_gold_news_features.py write     # rewrites the columns from saved results, no API calls
"""

import argparse
import csv
import json
import os
import re
import zlib

import anthropic
import numpy as np
import pandas as pd

import annotate_news as an

NEWS = "gold_topics_news.csv"
PRICES = "gold_dxy.csv"
PRICES_LATER = "crypto_price_bd.csv"   # only for gold_delta_next after PRICES_END
NEWS_END = "2021-12-09"        # first 5 years of news are annotated (exclusive); move it to add a year
BITCOIN = re.compile(r"bitcoin|\bbtc(usdt?)?\b|\bibit\b|\bgbtc\b", re.IGNORECASE)   # IBIT, GBTC = bitcoin funds
CRYPTO = re.compile(r"(?<!not )crypto(?!graph)|\bethereum\b|\bdogecoin|stablecoin|altcoin|\bxrp\b|\bnfts?\b|\bdefi\b|"
                    r"\bbinance\b|\bcoinbase\b|\bsolana\b|\blitecoin\b|\busd[tc]\b|\btether\b", re.IGNORECASE)
GOLD = re.compile(r"\bgold\b|bullion|precious metal|\bsilver\b|\bxau|\bpaxg\b", re.IGNORECASE)
NOT_GOLD = re.compile(r"gold rush|gold coast|gold fur|gold grills|gold-i\b|bits of gold", re.IGNORECASE)   # not the metal
PRICES_END = "2021-12-09"      # prices after this date are not used (exclusive)
SCALE_END = "2020-12-09"       # volatility 0..1 is a rank among the days before this date; keep it fixed,
                               # otherwise all values already in the file change
WINDOW = 10                    # trading days
MIN_DAYS = 5                   # fewer daily changes than this -> empty value
ORIG_COLS = ["date", "news", "description", "url", "publisher", "topics"]
ANNOT_COLS = an.NEW_COLS + an.IMPACT_COLS + ["forecast", "surprise"]

FORECAST_SYSTEM = """You annotate news headlines for a dataset used to study how news moves the gold price.

For every headline return one item with:
- id: the id given in the input.
- forecast: number -1..1 — does the headline look ahead or bring an influential event (1), only report a change that already happened (0), or is it noise for the gold price (-1).

Decide in this order:
1. Noise, -1.0 to -0.5. The headline has no effect on the gold price or brings nothing new.
   -1.0 = unrelated to the gold market: sports and other medals, awards, "gold" or "golden" as a name or colour, product reviews, celebrity jewellery, local crime, dentistry, gadgets
   -0.7 = about gold, jewellery, coins or mining, but nothing new: how-to and educational articles, price quote / chart pages, fund pages, adverts, history of gold
   -0.5 = minor news of a single small company, shop or local market
2. Report of what already happened, -0.3 to 0.3. Market recaps and summaries: "gold falls on strong dollar", "gold ends the week higher", past sales, demand or reserves statistics.
   0.0 = plain recap of a price move or of past data; -0.3 = recap of a narrow or local market; 0.3 = recap that also names a driver likely to keep working or hints at what comes next
3. Forecast or influential event, 0.5 to 1.0.
   0.5 = vague or minor outlook, preview of an upcoming event ("gold steady ahead of Fed meeting"), a moderately important new event
   0.8 = clear forecast of the gold price, dollar, rates or demand; or an important new event for gold (central bank starts buying or selling gold, new import duty, rate decision)
   1.0 = explicit strong forecast from a major institution, or a major event with a strong effect on gold (war, financial crisis, emergency rate cut)

The sign is NOT the direction of the price: a forecast that gold will fall is also close to 1. An outlook about something unrelated to the gold market is noise (-1). A price move by itself is not an influential event, it is a recap (0). Use intermediate values when a headline is between two levels. Return exactly one item per input id, in the same order."""

FORECAST_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "forecast": {"type": "number"}},
                "required": ["id", "forecast"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}
PRICE_COLS = ["volatility_gold", "inertia_gold"]
PASSES = ("base", "impact", "forecast", "surprise")
TIME_COL = "published_utc"     # filled by fill_news_time.py, only kept here
DELTA_COL = "gold_delta_next"

split = an.chunks

# separate result files, so the annotation of news_bd1/news_bd2 is not touched
SURPRISE_SYSTEM = """You annotate news headlines for a dataset used to study how news moves the gold price.

Markets react not to the news itself but to how much it differs from what was expected. For every headline return one item with:
- id: the id given in the input.
- surprise: number 0..1 — how unexpected the news is for participants of the gold market at the moment of publication.

Scale:
  0.0 = no surprise: unrelated to gold and the economy (sports medals, awards, product reviews, celebrity jewellery, local crime), or nothing new (how-to articles, price quote pages, adverts, history)
  0.2 = routine or expected: ordinary daily price move, regular report, scheduled event that went as expected, preview, general opinion or a usual forecast
  0.4 = somewhat unexpected: a noticeable move or figure, a new decision that was not obvious, a forecast clearly different from the usual ones
  0.6 = clearly unexpected: data or a decision that differs from expectations ("unexpectedly", "surprise", "misses forecasts"), sharp jump or plunge, record or multi-year extreme, sudden policy change
  0.8 = strong surprise with broad effect: large unscheduled decision, sudden ban or tax, major sanctions, a very large one-day price move
  1.0 = shock nobody expected: emergency rate cut, outbreak of war, collapse of a major bank, abrupt global crisis

Rules:
- Judge only from the headline. Do not use knowledge of what happened later.
- Surprise is not importance and not direction: an important but fully expected decision is about 0.2; a surprise can be good or bad for gold.
- Sensational wording alone is not a surprise. An unusual event unrelated to gold and the economy is 0.
- Use intermediate values when a headline is between two levels. Return exactly one item per input id, in the same order."""

SURPRISE_SCHEMA = json.loads(json.dumps(FORECAST_SCHEMA).replace('"forecast"', '"surprise"'))

an.TASKS["surprise"] = (SURPRISE_SYSTEM, SURPRISE_SCHEMA, None, None)
an.TASKS["forecast"] = (FORECAST_SYSTEM, FORECAST_SCHEMA, None, None)
for _task, _name in (("base", "gold"), ("impact", "gold_impact"), ("forecast", "gold_forecast"),
                     ("surprise", "gold_surprise")):
    _sys, _schema, _, _ = an.TASKS[_task]
    an.TASKS[_task] = (_sys, _schema, os.path.join(an.WORK_DIR, f"results_{_name}.jsonl"),
                       os.path.join(an.WORK_DIR, f"batches_{_name}.json"))


def unrelated_crypto(row):
    if BITCOIN.search(row["news"]):
        return True
    text = NOT_GOLD.sub(" ", row["news"] + " " + row["description"])
    return bool(CRYPTO.search(row["news"])) and not GOLD.search(text)


def load_news():
    with open(NEWS, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if not unrelated_crypto(r)]


def news_id(row):
    """Number made from the url (unique in the file): stays the same when rows are added or removed."""
    return zlib.crc32(row["url"].encode())


def annotated_rows(rows):
    return [r for r in rows if r["date"] < NEWS_END]


def missing_chunks(rows, task):
    """{chunk id: [(news id, headline)]} for the rows that have no saved answer of this pass yet."""
    have = {k for items in an.load_done(an.TASKS[task][2]).values() for k in items}
    todo = [(news_id(r), r["news"]) for r in annotated_rows(rows) if str(news_id(r)) not in have]
    return {f"n{chunk[0][0]}": chunk for chunk in split(todo).values()}


def price_features():
    p = pd.read_csv(PRICES, parse_dates=["timestamp"]).sort_values("timestamp")
    p = p[p["timestamp"] < PRICES_END].set_index("timestamp")["gold_usd_oz"]
    step = p.diff()
    n = step.rolling(WINDOW, min_periods=MIN_DAYS).count()
    vol = np.log(p).diff().rolling(WINDOW, min_periods=MIN_DAYS).std()
    inertia = step.rolling(WINDOW, min_periods=MIN_DAYS).sum() / step.abs().rolling(WINDOW, min_periods=MIN_DAYS).sum()
    scale = np.sort(vol[vol.index < SCALE_END].dropna())
    rank = pd.Series(np.searchsorted(scale, vol) / (len(scale) - 1), vol.index).clip(0, 1).where(vol.notna())
    out = pd.DataFrame({"volatility_gold": rank,
                        "inertia_gold": inertia.clip(-1, 1)})
    return out.where(n >= MIN_DAYS).round(3).rename_axis("time").reset_index()


def news_price_features(rows):
    t = pd.to_datetime(pd.Series([r["date"] for r in rows]))
    # 07:00:00 / 08:00:00 is a "date only" stamp (midnight in California, summer / winter time):
    # both mean the start of the same day, so both get that day's 08:00 price
    t = t.where(t.dt.strftime("%H:%M:%S") != "07:00:00", t + pd.Timedelta("1h"))
    left = pd.DataFrame({"time": t.astype("datetime64[ns]"), "row": range(len(rows))}).sort_values("time", kind="stable")
    feats = price_features()
    feats["time"] = feats["time"].astype("datetime64[ns]")
    m = pd.merge_asof(left, feats, on="time", direction="backward", tolerance=pd.Timedelta("5D"))
    return m.set_index("row")[PRICE_COLS]


def next_day_moves():
    """Trading day (date) -> move of the gold price during the NEXT trading day, 08:00 to 08:00 UTC, %."""
    a = pd.read_csv(PRICES, usecols=["timestamp", "gold_usd_oz"], parse_dates=["timestamp"])
    a = a.set_index("timestamp")["gold_usd_oz"]
    b = pd.read_csv(PRICES_LATER, sep=";", usecols=["time_utc", "gold_usd_oz"], parse_dates=["time_utc"])
    b = b.set_index("time_utc")["gold_usd_oz"]
    p = pd.concat([a[a.index < PRICES_END], b[(b.index >= PRICES_END) & (b.index.weekday < 5)]]).dropna().sort_index()
    p = p[p.index - p.index.normalize() == pd.Timedelta("8h")]
    assert p.index.is_unique
    p.index = p.index.normalize()
    move = (p.shift(-1) / p - 1) * 100
    return move.shift(-1).round(3)


def news_delta_next(rows):
    stamp = pd.to_datetime(pd.Series([r["date"] for r in rows]), format="mixed")
    pub = pd.to_datetime(pd.Series([r.get(TIME_COL) or None for r in rows]))
    date_only = stamp.dt.strftime("%H:%M:%S").isin(["07:00:00", "08:00:00"]) & pub.isna()
    # with a known time the news day starts at 08:00 UTC, like the price day
    day = stamp.dt.normalize().where(date_only, (pub.fillna(stamp) - pd.Timedelta("8h")).dt.normalize())
    left = pd.DataFrame({"day": day.astype("datetime64[ns]"), "row": range(len(rows))}).sort_values("day", kind="stable")
    moves = next_day_moves().rename("move").rename_axis("day").reset_index()
    moves["day"] = moves["day"].astype("datetime64[ns]")
    m = pd.merge_asof(left, moves, on="day", direction="backward", tolerance=pd.Timedelta("5D"))
    return m.set_index("row")["move"].sort_index()


def weighted_impact(impact, forecast):
    """gold_impact scaled by how much the headline can still move the price (see the docstring above)."""
    return round(impact * ((forecast + 1) / 2) ** 2, 3) + 0.0      # + 0.0 turns -0.0 into 0.0


def save_news(rows):
    cols = ORIG_COLS + ANNOT_COLS + PRICE_COLS + [c for c in (TIME_COL, DELTA_COL) if c in rows[0]]
    tmp = NEWS + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter=";", quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, NEWS)


def write():
    rows = load_news()
    part = annotated_rows(rows)
    base, impact, forecast, surprise = ({int(k): v for items in an.load_done(an.TASKS[t][2]).values() for k, v in items.items()}
                                        for t in PASSES)
    price = news_price_features(part)
    for r in rows:
        r.update(dict.fromkeys(ANNOT_COLS + PRICE_COLS, ""))
    done = dict.fromkeys(("annotated", "impact", "forecast", "surprise"), 0)
    for n, r in enumerate(part):
        i = news_id(r)
        a, m, f, s = base.get(i), impact.get(i), forecast.get(i), surprise.get(i)
        for k, v in zip(done, (a, m, f, s)):
            done[k] += v is not None
        if a:
            r.update(globality=an.clamp(a["globality"], 0, 1), clickbait=an.clamp(a["clickbait"], 0, 1),
                     actors="|".join(dict.fromkeys(s.strip() for s in a["actors"] if s.strip())),
                     subjects="|".join(a["subjects"]), sentiment=a["sentiment"],
                     sentiment_score=an.clamp(a["sentiment_score"], -1, 1))
        if m:
            r.update({c: an.clamp(m[c], -1, 1) for c in an.IMPACT_COLS})
        if f:
            r["forecast"] = an.clamp(f["forecast"], -1, 1)
            if m:
                r["gold_impact"] = weighted_impact(r["gold_impact"], r["forecast"])
        if s:
            r["surprise"] = an.clamp(s["surprise"], 0, 1)
        for c in PRICE_COLS:
            v = price.at[n, c]
            r[c] = "" if pd.isna(v) else v
    delta = news_delta_next(rows)
    for r, v in zip(rows, delta):
        r[DELTA_COL] = "" if pd.isna(v) else v + 0.0
    save_news(rows)
    print(f"{NEWS}: {len(rows):,} rows, first 5 years {len(part):,}: "
          + ", ".join(f"{k} {v:,}" for k, v in done.items())
          + f", price features {int(price['volatility_gold'].notna().sum()):,}, {DELTA_COL} {int(delta.notna().sum()):,} (all years)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["submit", "status", "collect", "write"])
    cmd = ap.parse_args().cmd
    if cmd != "write":
        an.load_env()
        client = anthropic.Anthropic()
        an.load_rows = load_news
        an.chunks = lambda chunks: chunks         # already split by missing_chunks()
        an.write_outputs = lambda data: None      # the output file is written once, by write()
        for task in PASSES:
            an.use_task(task)
            an.all_headlines = lambda rows, task=task: missing_chunks(rows, task)
            {"submit": an.cmd_submit, "status": an.cmd_status, "collect": an.cmd_collect}[cmd](
                client, argparse.Namespace(limit=0))
    if cmd in ("collect", "write"):
        write()


if __name__ == "__main__":
    main()
