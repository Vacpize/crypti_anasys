#!/usr/bin/env python3
"""
Dataset of the gold series (FINETUNE_PLAN.md, 2.1, 2.2, 4.1, 5.1).

experiments/data/gold_days.csv - one row per trading day T: features known at 08:00 UTC of T, r (move until 08:00 of
  the next trading day, %), y_big, y_next, n_news, market (text block of variant M).
experiments/data/gold_news.csv - one row per unique headline: id, day (= T it is used for), text_a, text_m.

Time rule: a headline belongs to T if it was published between 08:00 of the previous trading day and 08:00 of T.
  Date-only stamps (07:00:00 / 08:00:00) mean "some time during that day": the headline is known only when the day
  is over, at 08:00 UTC of the next date. published_utc is used where it is filled.
Prices: gold_dxy.csv until 2021-12-08, then crypto_price_bd.csv at 08:00 UTC, weekdays only (its weekend prices
  are not from the gold market).

Run: python3 ft_gold_data.py
"""

import os

import numpy as np
import pandas as pd

from ft_common import DATA_DIR, HERE, PRICE_FILE
from ft_gold_common import BIG_MOVE, DAYS_CSV, FOLDS, NEWS_CSV, split_of

SWITCH = pd.Timestamp("2021-12-08")
H8 = pd.Timedelta("8h")
DAY = pd.Timedelta("1D")
WINDOW, MIN_DAYS = 10, 8
MEDALS = "medals_imitation_coins"


def path(name):
    return os.path.join(HERE, name)


def load_prices():
    """Gold at 08:00 UTC per trading day (index = date)."""
    g = pd.read_csv(path("gold_dxy.csv"), parse_dates=["timestamp"]).set_index("timestamp")["gold_usd_oz"]
    c = pd.read_csv(PRICE_FILE, sep=";", usecols=["time_utc", "gold_usd_oz"], parse_dates=["time_utc"])
    c = c.set_index("time_utc")["gold_usd_oz"]
    parts = []
    for s, keep in ((g, lambda i: i <= SWITCH), (c, lambda i: i > SWITCH)):
        s = s[(s.index - s.index.normalize() == H8) & (s.index.weekday < 5)].dropna()
        s.index = s.index.normalize()
        parts.append(s[keep(s.index)])
    p = pd.concat(parts)
    assert p.index.is_monotonic_increasing and p.index.is_unique
    assert p.index.to_series().diff().max() <= pd.Timedelta("5D"), "hole in prices"
    return p


def macro_table(days, next_day):
    """Macro features known at 08:00 of each day; every source row used is checked to be from the past."""
    y = pd.read_csv(path("us_yields.csv"), parse_dates=["date"]).sort_values("date")
    y[["us_2y", "us_10y_real"]] = y[["us_2y", "us_10y_real"]].ffill()
    y["d_2y"], y["d_10y"] = y["us_2y"].diff(), y["us_10y_real"].diff()
    q = pd.DataFrame({"day": days})
    out = pd.merge_asof(q, y[["date", "d_2y", "d_10y"]], left_on="day", right_on="date", allow_exact_matches=False)
    ok = out["date"].notna()
    assert (out.loc[ok, "date"] < out.loc[ok, "day"]).all(), "yield row is not older than T"

    ev = pd.read_csv(path("macro_events.csv"), parse_dates=["datetime_utc"]).sort_values("datetime_utc")
    fed = ev[ev["event"] == "fed_rate"].assign(abs_fed_surprise=lambda d: d["surprise_broad"].abs())
    q8 = pd.DataFrame({"now": days + H8})
    f = pd.merge_asof(q8, fed[["datetime_utc", "abs_fed_surprise"]], left_on="now", right_on="datetime_utc",
                      allow_exact_matches=False)
    ok = f["datetime_utc"].notna()
    assert (f.loc[ok, "datetime_utc"] < f.loc[ok, "now"]).all(), "Fed event is not in the past"
    out["abs_fed_surprise"] = f["abs_fed_surprise"]

    planned = ev[ev["unscheduled"] == 0]                      # only the fact that a planned event takes place
    for name, kind in (("fed_next", ["fed_rate"]), ("cpi_next", ["cpi", "core_cpi"])):
        t = np.sort(planned.loc[planned["event"].isin(kind), "datetime_utc"].to_numpy())
        a = np.searchsorted(t, (days + H8).to_numpy(), side="left")
        b = np.searchsorted(t, (next_day + H8).to_numpy(), side="left")
        out[name] = (b > a).astype(int)
    out["abs_d_2y"], out["abs_d_10y"] = out["d_2y"].abs(), out["d_10y"].abs()
    return out.drop(columns=["date", "day"])


def day_table():
    p = load_prices()
    lr = np.log(p).diff() * 100
    step = p.diff()
    d = pd.DataFrame({"day": p.index, "gold": p.to_numpy()})
    d["next_day"] = d["day"].shift(-1)
    d["vol10"] = lr.rolling(WINDOW, min_periods=MIN_DAYS).std().to_numpy()
    d["inertia10"] = (step.rolling(WINDOW, min_periods=MIN_DAYS).sum()
                      / step.abs().rolling(WINDOW, min_periods=MIN_DAYS).sum()).clip(-1, 1).to_numpy()
    d["last"] = (p.pct_change() * 100).to_numpy()
    d["abs_last"] = d["last"].abs()
    d["r"] = ((p.shift(-1) / p - 1) * 100).to_numpy()
    d = d[d["next_day"].notna()].reset_index(drop=True)
    d = pd.concat([d, macro_table(d["day"], d["next_day"])], axis=1)
    d["y_big"] = (d["r"].abs() >= BIG_MOVE).astype(int)
    d["y_next"] = (d["r"] > 0).astype(int)
    d["event_day"] = ((d["fed_next"] == 1) | (d["cpi_next"] == 1)).astype(int)
    return d


def market_text(r):
    def f(v, fmt):
        return "n/a" if pd.isna(v) else format(v, fmt)
    return (f"gold: volatility 10d {f(r['vol10'], '.2f')} %/day, inertia {f(r['inertia10'], '+.2f')}, "
            f"last day {f(r['last'], '+.2f')} %; US 2y yield {f(r['d_2y'], '+.2f')}, real 10y {f(r['d_10y'], '+.2f')}; "
            f"last Fed surprise {f(r['abs_fed_surprise'], '.2f')}; "
            f"Fed meeting: {'yes' if r['fed_next'] else 'no'}; CPI: {'yes' if r['cpi_next'] else 'no'}")


def news_table(days):
    n = pd.read_csv(path("gold_topics_news.csv"), sep=";", encoding="utf-8-sig", low_memory=False,
                    usecols=["date", "news", "topics", "published_utc"])
    total = len(n)
    n["id"] = np.arange(total)                                # row number in gold_topics_news.csv
    topics = n["topics"].fillna("").str.split("|").map(lambda x: {t.strip() for t in x if t.strip()})
    n = n[topics.map(lambda s: s != {MEDALS})].copy()
    no_medals = len(n)

    stamp = pd.to_datetime(n["date"], format="mixed")
    pub = pd.to_datetime(n["published_utc"], errors="coerce")
    date_only = stamp.dt.strftime("%H:%M:%S").isin(["07:00:00", "08:00:00"]) & pub.isna()
    exact = pub.fillna(stamp)
    # known_at: exact time, or the end of the stamped day (08:00 UTC of the next date)
    n["known_at"] = exact.where(~date_only, stamp.dt.normalize() + DAY + H8)
    n["key"] = n["news"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    n = n.sort_values(["known_at", "id"]).drop_duplicates("key")
    unique = len(n)

    # first trading day whose 08:00 is not earlier than known_at
    t8 = days[["day"]].assign(t8=days["day"] + H8)
    n = pd.merge_asof(n, t8, left_on="known_at", right_on="t8", direction="forward")
    n = n[n["day"].notna()].copy()
    prev = n["day"].map(dict(zip(days["day"], days["day"].shift(1))))
    n = n[prev.notna()].copy()                                # headlines before the first price window
    prev = prev[prev.notna()]
    assert (n["known_at"] <= n["day"] + H8).all(), "headline from the future"
    assert (n["known_at"] > prev + H8).all(), "headline is older than the previous trading day"
    print(f"headlines {total:,} -> without medals-only {no_medals:,} -> unique {unique:,} -> in price range {len(n):,}")
    return n


def main():
    days = day_table()
    news = news_table(days)
    cnt = news.groupby("day").size()
    days["n_news"] = days["day"].map(cnt).fillna(0).astype(int)
    # headlines per calendar day of the window (a Monday covers three days), relative to the previous 30 days
    per_day = days["n_news"] / (days["day"] - days["day"].shift(1)).dt.days
    base = per_day.shift(1).rolling(30, min_periods=15).mean()
    days["rel_news"] = np.log((per_day + 0.5) / (base + 0.5))
    days["market"] = days.apply(market_text, axis=1)
    news["text_a"] = news["news"].str.strip()
    news["text_m"] = days.set_index("day")["market"].reindex(news["day"]).to_numpy() + "\n" + news["text_a"]

    # features must not change when all later prices are removed
    p = load_prices()
    for t in days["day"].iloc[[300, 1300, 2300]]:
        past = np.log(p[:t]).diff().iloc[-WINDOW:].std() * 100
        assert abs(past - days.loc[days["day"] == t, "vol10"].iloc[0]) < 1e-9
    for name in FOLDS:
        s = pd.Series(split_of(days["day"], name))
        for a, b in (("train", "val"), ("val", "test")):
            assert days.loc[s == a, "next_day"].max() <= days.loc[s == b, "day"].min(), f"{name}: {a} label reaches {b}"
        print(f"fold {name:<5} " + "  ".join(
            f"{k}: {(s == k).sum()} days, big {days.loc[s == k, 'y_big'].mean():.0%}, no news "
            f"{(days.loc[s == k, 'n_news'] == 0).sum()}, headlines {days.loc[s == k, 'n_news'].sum():,}"
            for k in ("train", "val", "test")))

    os.makedirs(DATA_DIR, exist_ok=True)
    days.to_csv(DAYS_CSV, sep=";", index=False)
    news[["id", "day", "text_a", "text_m"]].to_csv(NEWS_CSV, sep=";", index=False, encoding="utf-8-sig")
    print(f"saved {DAYS_CSV} ({len(days):,} days) and {NEWS_CSV}\nexample:\n{news['text_m'].iloc[-1]}")


if __name__ == "__main__":
    main()
