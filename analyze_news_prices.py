#!/usr/bin/env python3
"""
Joins annotated news with BTC / ETH / gold prices and shows how prices moved after the news.

For every headline: price at publication time and 1h / 4h / 24h later -> return in %.
With inertia columns (add_price_features.py): does the trend continue, and does news confirming / opposing it matter.
Then average return and average absolute move grouped by sentiment, subject, globality, clickbait.

Install: python3 -m pip install --user --break-system-packages pandas
Run:  python3 analyze_news_prices.py                # uses *_annotated.csv
      python3 analyze_news_prices.py --save joined.csv   # also saves the per-headline table
"""

import argparse
import glob

import pandas as pd

ASSETS = {"btc": "btc_usd", "eth": "eth_usd", "gold": "gold_usd_oz"}
HORIZONS = {"1h": "1h", "4h": "4h", "24h": "24h"}
IMPACT_COLS = ["gold_impact", "economy_impact"]   # crypto_impact removed from the data
INERTIA_COLS = {a: f"inertia_{a}" for a in ASSETS}           # from add_price_features.py
VOL_COLS = [f"volatility_{a}{w}" for a in ASSETS for w in ("", "_7d")]   # from add_price_features.py
NEWS_FOR = {"gold": "gold_impact"}   # no crypto_impact any more, so news-vs-trend is gold only
INERTIA_BINS = [-1.01, -0.3, -0.1, 0.1, 0.3, 1.0]
INERTIA_LABELS = ["fall strong <=-0.3", "fall -0.3..-0.1", "flat -0.1..0.1", "rise 0.1..0.3", "rise strong >0.3"]


def load_news(paths):
    df = pd.concat([pd.read_csv(p, sep=";", index_col=0, encoding="utf-8-sig") for p in paths])
    df["time"] = pd.to_datetime(df["date"], format="mixed")
    return df.sort_values("time").reset_index(drop=True)


def load_prices(path):
    p = pd.read_csv(path, sep=";", usecols=["time_utc"] + list(ASSETS.values()))
    p["time"] = pd.to_datetime(p["time_utc"])
    return p.drop(columns="time_utc").sort_values("time").reset_index(drop=True)


def add_returns(news, prices):
    """Adds ret_<asset>_<h> (%) = price(t+h) / price(t) - 1, price taken at the first candle >= t."""
    base = pd.merge_asof(news[["time"]], prices, on="time", direction="forward",
                         tolerance=pd.Timedelta("2h"))
    for h, delta in HORIZONS.items():
        later = news[["time"]].copy()
        later["time"] += pd.Timedelta(delta)
        fut = pd.merge_asof(later, prices, on="time", direction="forward",
                            tolerance=pd.Timedelta("2h"))
        for a, col in ASSETS.items():
            news[f"ret_{a}_{h}"] = (fut[col] / base[col] - 1) * 100
    return news


def table(df, key, h, min_n=200):
    cols = [f"ret_{a}_{h}" for a in ASSETS]
    g = df.groupby(key, observed=True)
    out = g[cols].mean().round(3)
    out.columns = [f"{a}_mean%" for a in ASSETS]
    absm = g[cols].agg(lambda s: s.abs().mean()).round(3)
    absm.columns = [f"{a}_|move|%" for a in ASSETS]
    out = out.join(absm)
    out.insert(0, "n", g.size())
    return out[out["n"] >= min_n].sort_values("n", ascending=False)


def inertia_tables(news, h):
    """Does the price keep its direction after the news? Uses one row per publication time,
    because all headlines with the same timestamp share the same inertia and the same return."""
    out = []
    u = news.drop_duplicates("time")
    for a, c in INERTIA_COLS.items():
        if c not in u:
            continue
        x = u.dropna(subset=[c, f"ret_{a}_{h}"]).copy()
        r = x[f"ret_{a}_{h}"]
        x["bin"] = pd.cut(x[c], INERTIA_BINS, labels=INERTIA_LABELS)
        x["kept"] = (r * x[c] > 0)          # moved further in the same direction
        g = x.groupby("bin", observed=True)
        t = pd.DataFrame({"n": g.size(), f"{a}_mean%": g[f"ret_{a}_{h}"].mean().round(3),
                          "kept_direction": g["kept"].mean().round(3)})
        corr = round(x[c].rank().corr(r.rank()), 3)
        out.append((a, t, corr, len(x)))
    return out


def news_vs_trend(a_df, h, min_abs=0.1):
    """Headline impact relative to the current trend: confirms it, goes against it, or no clear signal."""
    out = []
    for a, c in INERTIA_COLS.items():
        imp = NEWS_FOR.get(a)
        if imp is None or c not in a_df or imp not in a_df:
            continue
        x = a_df.dropna(subset=[c, imp, f"ret_{a}_{h}"]).copy()
        strong = (x[imp].abs() >= min_abs) & (x[c].abs() >= min_abs)
        same = x[imp] * x[c] > 0
        x["case"] = "no clear news/trend"
        x.loc[strong & same, "case"] = "news confirms trend"
        x.loc[strong & ~same, "case"] = "news against trend"
        x["follows_news"] = (x[f"ret_{a}_{h}"] * x[imp] > 0).where(strong)   # undefined without a news signal
        x["kept"] = x[f"ret_{a}_{h}"] * x[c] > 0
        g = x.groupby("case")
        t = pd.DataFrame({"n": g.size(), f"{a}_mean%": g[f"ret_{a}_{h}"].mean().round(3),
                          "price_follows_news": g["follows_news"].mean().round(3),
                          "trend_kept": g["kept"].mean().round(3)})
        out.append((a, imp, t))
    return out


def daily_table(news, prices):
    """Day-level view: news features of day D vs price change the day before, the same day, the next day.

    Most headlines only have a date (time is always 07:00), and all headlines of one day share the same
    price move, so the day is the honest unit of analysis. Values are Spearman rank correlations.
    """
    n = news.dropna(subset=["globality"]).copy()
    n["day"] = n["time"].dt.floor("D")
    n["neg"] = n["sentiment"] == "negative"
    n["hi"] = n["globality"] >= 0.6
    n["ws"] = n["sentiment_score"] * n["globality"]
    g = n.groupby("day")
    d = pd.DataFrame({
        "n": g.size(),
        "sentiment": g["sentiment_score"].mean(),
        "sentiment_x_globality": g["ws"].sum() / g["globality"].sum().clip(lower=1e-9),
        "crypto_sentiment": n[n["subjects"].str.contains("crypto")].groupby("day")["sentiment_score"].mean(),
        "share_negative": g["neg"].mean(),
        "globality": g["globality"].mean(),
        "share_global>=0.6": g["hi"].mean(),
        "clickbait": g["clickbait"].mean(),
    })
    for c in IMPACT_COLS:
        if c in n:   # sum, not mean: a day with many strong signals should weigh more
            d[f"{c}_sum"] = g[c].sum()
    for a, c in INERTIA_COLS.items():
        if c in n:   # trend of the last 24h before the day's news (same value for most headlines of a day)
            d[c] = g[c].mean()
    for c in VOL_COLS:
        if c in n:
            d[c] = g[c].mean()
    px = prices.set_index("time").resample("1D").first()
    for a, col in ASSETS.items():
        r = (px[col].shift(-1) / px[col] - 1) * 100
        d[f"{a}_prev"], d[f"{a}_same"], d[f"{a}_next"] = r.shift(1), r, r.shift(-1)
        d[f"{a}_|same|"], d[f"{a}_|next|"] = r.abs(), r.shift(-1).abs()
    d = d[d["n"] >= 5]

    def rank_corr(x, y):
        m = x.notna() & y.notna()
        return round(x[m].rank().corr(y[m].rank()), 3)

    targets = [f"{a}_{t}" for a in ASSETS for t in ("prev", "same", "next", "|same|", "|next|")]
    feats = [c for c in d.columns if c != "n" and c not in targets]
    out = pd.DataFrame({t: {f: rank_corr(d[f], d[t]) for f in feats} for t in targets})
    return out, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--news", nargs="*", default=sorted(glob.glob("news_bd*_annotated.csv")))
    ap.add_argument("--prices", default="crypto_price_bd.csv")
    ap.add_argument("--horizon", default="24h", choices=HORIZONS)
    ap.add_argument("--save", help="write the joined per-headline table to this CSV")
    args = ap.parse_args()
    if not args.news:
        raise SystemExit("No *_annotated.csv files found. Run annotate_news.py first.")

    prices = load_prices(args.prices)
    news = add_returns(load_news(args.news), prices)
    h = args.horizon
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"{len(news):,} headlines, {news['time'].min()} .. {news['time'].max()}, horizon {h}")
    base_abs = {a: news[f"ret_{a}_{h}"].abs().mean() for a in ASSETS}
    print("baseline |move| %:", {a: round(v, 3) for a, v in base_abs.items()})

    print("\n== by topic ==")
    print(table(news, "topic", h))

    annotated = news.dropna(subset=["globality"]) if "globality" in news else news.iloc[0:0]
    if annotated.empty:
        print("\n(no annotation columns filled yet)")
    else:
        a = annotated.copy()
        print(f"\nannotated rows: {len(a):,}")
        print("\n== by sentiment ==")
        print(table(a, "sentiment", h))
        a["globality_bin"] = pd.cut(a["globality"], [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0])
        print("\n== by globality ==")
        print(table(a, "globality_bin", h, min_n=50))
        a["clickbait_bin"] = pd.cut(a["clickbait"], [-0.01, 0.2, 0.4, 0.6, 1.0])
        print("\n== by clickbait ==")
        print(table(a, "clickbait_bin", h, min_n=50))
        a["subject"] = a["subjects"].fillna("").str.split("|").str[0]
        print("\n== by main subject ==")
        print(table(a, "subject", h))
        print("\n== main subject x sentiment (BTC) ==")
        piv = a.pivot_table(index="subject", columns="sentiment", values=f"ret_btc_{h}",
                            aggfunc="mean").round(3)
        print(piv)
        print("\n== correlation of sentiment_score with returns ==")
        for scope, part in [("all", a), ("globality>=0.6", a[a["globality"] >= 0.6])]:
            c = {x: round(part["sentiment_score"].corr(part[f"ret_{x}_{h}"]), 4) for x in ASSETS}
            print(f"  {scope} (n={len(part):,}): {c}")
        for c in IMPACT_COLS:
            if c in a:
                a[f"{c}_bin"] = pd.cut(a[c], [-1.01, -0.3, -0.1, -0.001, 0.001, 0.1, 0.3, 1.0],
                                       labels=["<=-0.3", "-0.3..-0.1", "-0.1..0", "0", "0..0.1", "0.1..0.3", ">0.3"])
                print(f"\n== by {c} ==")
                print(table(a, f"{c}_bin", h, min_n=30).sort_index())
        if all(c in a for c in INERTIA_COLS.values()):
            print(f"\n== news vs trend (|impact| and |inertia| >= 0.1), horizon {h} ==")
            print("   price_follows_news / trend_kept = share of cases where the price then moved that way")
            for asset, imp, t in news_vs_trend(a, h):
                print(f"-- {asset} ({imp} vs inertia_{asset}) --")
                print(t)
        actors = a["actors"].fillna("").str.split("|").explode()
        print("\n== top 25 actors ==")
        print(actors[actors != ""].value_counts().head(25))

    if any(c in news for c in INERTIA_COLS.values()):
        print(f"\n== inertia: does the price keep its direction over the next {h}? ==")
        print("   one row per publication time; inertia = direction of the last 24h (add_price_features.py)")
        for a, t, corr, n in inertia_tables(news, h):
            print(f"-- {a}: rank corr(inertia, next {h} return) = {corr}  (n={n:,}, noise +-{2 / n ** 0.5:.3f})")
            print(t)

    if not annotated.empty:
        corr, n_days = daily_table(news, prices)
        print(f"\n== day level: rank correlation of news features with price change ({n_days:,} days) ==")
        print("   prev = day before the news, same = news day, next = day after, |same| = size of the move")
        print(f"   values within +-{2 / n_days ** 0.5:.3f} are noise")
        print(corr.to_string())

    if args.save:
        news.to_csv(args.save, sep=";", encoding="utf-8-sig")
        print(f"\nsaved {args.save}")


if __name__ == "__main__":
    main()
