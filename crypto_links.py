#!/usr/bin/env python3
"""
How are BTC and ETH linked to the news scored by the LLM, to past volatility and to US yields? One day = one point.
Day of the news: America/Los_Angeles, because three quarters of the headlines have only a date (see METHODS.md, 2).

  prev / same / next - move of the price over the day before the news, the day of the news and the day after it.
Significance: circular shift of one series against the other, all shifts from 30 days on. It keeps the memory of both
series, unlike plain shuffling. Yields: price window 08:00-08:00 UTC, as in fetch_macro_data.py.

Writes experiments/2026-12-23_crypto-links/results.json, takes about 10 seconds.

  python3 crypto_links.py
"""

import glob
import json
import os
from math import erfc, sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", "2026-12-23_crypto-links")
ASSETS = {"btc": "btc_usd", "eth": "eth_usd"}
MIN_NEWS = 3                                                 # crypto headlines a day; 1 and 5 are shown as a check


def load_prices():
    p = pd.read_csv(os.path.join(HERE, "crypto_price_bd.csv"), sep=";", usecols=["time_utc", *ASSETS.values()], parse_dates=["time_utc"])
    return p.sort_values("time_utc").drop_duplicates("time_utc").set_index("time_utc")


def load_news():
    files = sorted(glob.glob(os.path.join(HERE, "news_bd*_annotated.csv")))
    cols = ["date", "news", "subjects", "sentiment_score"]
    n = pd.concat([pd.read_csv(f, sep=";", encoding="utf-8-sig", usecols=cols, low_memory=False) for f in files])
    n["t"] = pd.to_datetime(n["date"], format="mixed")
    n["key"] = n["news"].str.lower().str.split().str.join(" ")
    n = n.sort_values("t", kind="stable").drop_duplicates("key").dropna(subset=["sentiment_score"])
    n["day"] = n["t"].dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles").dt.tz_localize(None).dt.floor("D")
    n["crypto"] = n["subjects"].fillna("").str.contains("crypto")
    return n


def at(s, times):
    """First price not earlier than the moment, within 2 hours."""
    q = pd.DataFrame({"t": pd.DatetimeIndex(times)})
    return pd.merge_asof(q, s.dropna().rename("v").reset_index(), left_on="t", right_on="time_utc", direction="forward",
                         tolerance=pd.Timedelta("2h"))["v"].to_numpy()


def link(x, y):
    """Spearman's rho and p from circular shifts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = ~(np.isnan(x) | np.isnan(y))
    a, b = (pd.Series(v[k]).rank().to_numpy() for v in (x, y))
    a, b, n = (a - a.mean()) / a.std(), (b - b.mean()) / b.std(), int(k.sum())
    r = float((a * b).mean())
    s = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n)[30:n - 30] / n
    return {"n": n, "rho": round(r, 3), "p": round(float((np.sum(np.abs(s) >= abs(r)) + 1) / (len(s) + 1)), 4)}


def by_year(x, y):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    return {int(t): {"n": len(g), "rho": round(float(g["x"].rank().corr(g["y"].rank())), 2)}
            for t, g in d.groupby(d.index.year) if len(g) >= 30}


def direction(score, r):
    """Sign of the mean score of the day -> direction of the next day."""
    d = pd.DataFrame({"s": score, "r": r}).dropna()
    d = d[(d["s"] != 0) & (d["r"] != 0)]
    up = d["r"] > 0
    k, n = int(((d["s"] > 0) == up).sum()), len(d)
    z = (k - 0.5 - n / 2) / sqrt(n / 4)
    return {"days": n, "correct": k, "accuracy": round(100 * k / n, 1), "p_vs_50": round(0.5 * erfc(z / sqrt(2)), 3),
            "always_up": int(up.sum()), "always_down": int((~up).sum()), "score_positive_share": round(100 * float((d["s"] > 0).mean()), 1)}


def main():
    p, n = load_prices(), load_news()
    days = pd.date_range(n["day"].min(), n["day"].max())
    start = days.tz_localize("America/Los_Angeles").tz_convert("UTC").tz_localize(None)
    c = n[n["crypto"]]
    mean, count = c.groupby("day")["sentiment_score"].mean().reindex(days), c.groupby("day").size().reindex(days).fillna(0)
    timed = c[~(c["t"].dt.hour.isin([0, 7, 8]) & (c["t"].dt.minute == 0))].sort_values("t")
    res = {"news": len(n), "crypto_news": len(c), "crypto_news_with_time": len(timed), "min_news": MIN_NEWS, "assets": {}}
    y = pd.read_csv(os.path.join(HERE, "us_yields.csv"), parse_dates=["date"]).sort_values("date")
    for a, col in ASSETS.items():
        v = pd.Series(at(p[col], start), days)
        r = (v.shift(-1) / v - 1) * 100
        move = {"prev": r.shift(1), "same": r, "next": r.shift(-1)}
        out = {"sentiment": {h: link(mean.where(count >= MIN_NEWS), m) for h, m in move.items()}}
        out["sentiment_other_min_news"] = {k: {h: link(mean.where(count >= k), m) for h, m in move.items()} for k in (1, 5)}
        out["sentiment_by_year"] = {h: by_year(mean.where(count >= MIN_NEWS), m) for h, m in move.items()}
        out["direction_next"] = direction(mean.where(count >= MIN_NEWS), move["next"])
        base, hours = at(p[col], timed["t"]), {}
        for h in (1, 4, 24):
            q = pd.DataFrame({"d": timed["day"].to_numpy(), "s": timed["sentiment_score"].to_numpy(),
                              "r": (at(p[col], timed["t"] + pd.Timedelta(hours=h)) / base - 1) * 100}).dropna().groupby("d").mean()
            hours[f"{h}h"] = link(q["s"], q["r"])
        out["timed_news"] = hours
        g = np.log(p[col].dropna()).diff().rolling("7D").std() * sqrt(48) * 100
        vol = pd.merge_asof(pd.DataFrame({"t": start}), g.rename("x").reset_index(), left_on="t", right_on="time_utc")["x"]
        vol = pd.Series(vol.to_numpy(), days)                # only prices before the day
        out["vol7_vs_size"] = {**link(vol, r.abs()), "by_year": by_year(vol, r.abs())}
        t8 = pd.date_range("2017-08-18", "2026-11-17") + pd.Timedelta("8h")
        w = pd.Series(at(p[col], t8), t8)
        w = (w.shift(-1) / w - 1) * 100
        for name in ("us_2y", "us_10y_real"):
            z = y[["date", name]].dropna()
            z = pd.Series(z[name].diff().to_numpy(), z["date"] + pd.Timedelta("8h"))
            j = pd.concat([z.rename("z"), w.rename("same"), w.shift(-1).rename("next")], axis=1, join="inner").dropna()
            out[name] = {h: link(j["z"], j[h]) for h in ("same", "next")}
        res["assets"][a] = out
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
