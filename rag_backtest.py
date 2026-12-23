#!/usr/bin/env python3
"""
Forecast from similar moments of the past (RAG search, nothing is trained). Rules, periods and the success criterion
were fixed before the first run: experiments/2026-12-23_rag-analogs/PLAN.md.

For every day T of the check period: find similar headlines and similar price trends in the frozen base, forecast =
what the price did after those moments. Time of the forecast: 08:00 UTC of T, target: move until 08:00 UTC of the next
day (gold: next trading day).

Vectors, prices and trends come from the vector database (vector_db/, container crypti-vector-db). They are copied once
to experiments/data/rag/ (not in git), nothing in the database is changed. The search itself is exact, over all vectors.

  python3 rag_backtest.py export        # database -> experiments/data/rag/
  python3 rag_backtest.py run
  python3 rag_backtest.py long          # the same method on 16 windows of 2 months, 2022-02 .. 2024-10 (PLAN.md, last part)
  python3 rag_backtest.py calm          # the same, but only calm periods in the base and in the check (after `long`)
  python3 rag_backtest.py gold-rule     # "the weekly trend goes on" for calm gold, days after 2024-10-05
  python3 rag_backtest.py long signal   # controls: planted signal; "long noise" - random vectors
  python3 rag_backtest.py check signal  # "check future", "check calm": the search finds a planted signal and does not see the future
  python3 rag_backtest.py smoke         # fake vectors and an older period: checks the code, never touches the check period
"""

import argparse
import json
import os
import subprocess
import zlib

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")                          # three assets are counted at the same time
from concurrent.futures import ProcessPoolExecutor
from math import comb
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", "2026-12-23_rag-analogs")
WORK = os.path.join(HERE, "experiments", "data", "rag")
DB = ["docker", "exec", "-i", "crypti-vector-db", "psql", "-U", "crypti", "-d", "crypti", "-v", "ON_ERROR_STOP=1", "-Atc"]
H8, DAY = pd.Timedelta("8h"), pd.Timedelta("1D")
ARRIVALS = {"election": "2024-11-05", "inauguration": "2025-01-20"}      # the first one is the main one
BASES = {"all": "2016-12-01", "after_first_term": "2021-01-20"}
ASSETS = ["btc", "eth", "gold"]
SPANS = {"3m": "3 months", "1m": "1 month", "1w": "7 days", "3d": "3 days", "1d": "1 day"}      # as in vector_db/vdb.py
TRENDS = [f"trend_{s}" for s in SPANS]
METHODS = ["trend", "news_day", "news_day_trend", "headline", "headline_trend"]
MAIN = "headline_trend"
KS, POOL, RANDOM_RUNS = [10, 25, 50], 200, 1000


def periods(arrival):
    """validation start, check start, check end (exclusive)."""
    a = pd.Timestamp(arrival)
    start = a - pd.DateOffset(months=3)
    return start - pd.DateOffset(months=12), start, a - pd.DateOffset(months=1)


# ----------------------------- DATA ----------------------------------------


def norm_key(s):
    return s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def export():
    """Nothing later than the last arrival date leaves the database."""
    os.makedirs(WORK, exist_ok=True)
    end = max(ARRIVALS.values())
    left = subprocess.run(DB + [f"SELECT count(*) FROM news WHERE embedding IS NULL AND market_time < '{end}'"],
                          check=True, capture_output=True, text=True).stdout.strip()
    assert left == "0", f"{left} news have no vector yet: the database is still being filled"
    export_days(end)
    # binary COPY with ids of a fixed length = an array of equal records
    raw = subprocess.run(DB + [f"COPY (SELECT rpad(id, 24), embedding FROM news WHERE market_time < '{end}') "
                               "TO STDOUT (FORMAT binary)"], check=True, capture_output=True).stdout
    dim = int.from_bytes(raw[19 + 34:19 + 36], "big")
    rec = np.dtype([("n", ">i2"), ("l1", ">i4"), ("id", "S24"), ("l2", ">i4"), ("dim", ">i2"), ("x", ">i2"), ("v", ">f4", dim)])
    a = np.frombuffer(raw, rec, offset=19, count=(len(raw) - 21) // rec.itemsize)
    assert (a["dim"] == dim).all() and (a["l1"] == 24).all() and 19 + a.nbytes + 2 == len(raw)
    np.savez(os.path.join(WORK, "vectors.npz"), id=np.char.strip(a["id"].astype("U24")), vec=a["v"].astype(np.float32))
    print(f"exported {len(a):,} vectors of {dim} numbers")


def export_days(end):
    trends = ", ".join(f"trend(a.asset, t.t, '{w}') AS trend_{s}" for s, w in SPANS.items())
    # gold: only days with a price of exactly 08:00, otherwise it is a weekend or a holiday
    sql = (f"COPY (SELECT a.asset, t.t::date AS day, p.price, {trends} "
           f"FROM unnest(ARRAY['btc','eth','gold']) a(asset), generate_series(timestamp '2016-12-01 08:00', '{end} 08:00', "
           "interval '1 day') t(t), LATERAL price_at(a.asset, t.t) p WHERE p.price IS NOT NULL "
           "AND (a.asset <> 'gold' OR p.at = t.t) ORDER BY 1, 2) TO STDOUT (FORMAT csv, HEADER)")
    with open(os.path.join(WORK, "days.csv"), "w") as f:
        subprocess.run(DB + [sql], check=True, stdout=f)
    n = pd.read_csv(os.path.join(WORK, "days.csv"))["asset"].value_counts()
    assert all(n.get(a, 0) > 2000 for a in ASSETS), f"prices are missing (is `load` running now?): {n.to_dict()}"


def load_days(asset):
    """One row per forecast day T: trends known at 08:00 of T, r = move until 08:00 of the next day, %."""
    d = pd.read_csv(os.path.join(WORK, "days.csv"), parse_dates=["day"])
    d = d[d["asset"] == asset].drop(columns="asset").reset_index(drop=True)
    d["day"] = d["day"].astype("datetime64[ns]")
    d["next_day"] = d["day"].shift(-1)
    d["r"] = (d["price"].shift(-1) / d["price"] - 1) * 100
    d["vol10"] = (np.log(d["price"]).diff() * 100).rolling(10, min_periods=8).std()
    # a hole in the prices would turn "next day" into several days
    d = d[(d["next_day"] - d["day"]) <= pd.Timedelta("5D" if asset == "gold" else "1D")]
    return d.dropna().reset_index(drop=True)


def load_news():
    """All unique headlines with the moment when each of them is surely known."""
    parts = []
    for name, src in (("news_bd1.csv", "macro"), ("news_bd2.csv", "macro"), ("gold_topics_news.csv", "gold")):
        n = pd.read_csv(os.path.join(HERE, name), sep=";", encoding="utf-8-sig", low_memory=False)
        n["id"] = ("market-" + n.iloc[:, 0].astype(str) if src == "macro" else      # ids of vector_db/vdb.py
                   n["url"].map(lambda u: f"gold-{zlib.crc32(u.encode())}"))
        n = n[n["news"].notna()]
        if src == "gold":
            n = n[n["topics"].fillna("") != "medals_imitation_coins"]
        stamp = pd.to_datetime(n["date"], format="mixed")
        pub = pd.to_datetime(n["published_utc"], errors="coerce") if src == "gold" else pd.Series(pd.NaT, n.index)
        date_only = stamp.dt.strftime("%H:%M:%S").isin(["00:00:00", "07:00:00", "08:00:00"]) & pub.isna()
        known = pub.fillna(stamp).where(~date_only, stamp.dt.normalize() + DAY + H8)
        parts.append(pd.DataFrame({"id": n["id"], "news": n["news"].str.strip(), "known_at": known.astype("datetime64[ns]"), "src": src}))
    n = pd.concat(parts, ignore_index=True)
    n["key"] = norm_key(n["news"])
    n["in_macro"] = n["key"].isin(n.loc[n["src"] == "macro", "key"])
    return n.sort_values("known_at", kind="stable").drop_duplicates("key").reset_index(drop=True)


def attach(news, days, asset):
    """Headline -> first forecast day T whose 08:00 is not earlier than known_at (at most 4 days later)."""
    n = news if asset == "gold" else news[news["in_macro"]]
    t = pd.DataFrame({"t8": days["day"] + H8, "di": np.arange(len(days))})
    n = pd.merge_asof(n.reset_index(names="ni"), t, left_on="known_at", right_on="t8", direction="forward",
                      tolerance=pd.Timedelta("4D"))
    n = n[n["di"].notna()].astype({"di": int})
    assert (n["known_at"] <= n["t8"]).all(), "headline from the future"
    return n


def load_vectors(news):
    z = np.load(os.path.join(WORK, "vectors.npz"))
    news = news[news["known_at"] < pd.Timestamp(max(ARRIVALS.values()))].reset_index(drop=True)
    pos = pd.Series(np.arange(len(z["id"])), index=z["id"]).reindex(news["id"])
    assert pos.notna().all(), f"{pos.isna().sum()} headlines are not in the database"
    v = z["vec"][pos.astype(int).to_numpy()]
    return news, v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def fake_vectors(news, dim=256):
    """Hashed words: enough to check the code."""
    v = np.zeros((len(news), dim), np.float32)
    for i, k in enumerate(news["key"]):
        for w in k.split():
            h = zlib.crc32(w.encode())
            v[i, h % dim] += 1 if h >> 16 & 1 else -1
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


# ----------------------------- SEARCH --------------------------------------


def zrows(a):
    """Each query row to mean 0, std 1, so that two similarities weigh the same."""
    s = a.std(1, keepdims=True)
    return (a - a.mean(1, keepdims=True)) / np.where(s > 0, s, 1)


def top(a, k):
    k = min(k, a.shape[1])
    i = np.argpartition(-a, k - 1, axis=1)[:, :k]
    return np.take_along_axis(i, np.argsort(-np.take_along_axis(a, i, 1), axis=1, kind="stable"), 1)


def search(days, links, vec, base, query, ks):
    """base, query: row numbers of days. Returns {(method, k): (forecast of r, forecast of |r|)} and, for the
    main method, the found moments. Everything that is estimated (scales, means) comes from the base only."""
    assert days["next_day"].to_numpy()[base].max() <= days["day"].to_numpy()[query].min(), "base knows the check period"
    r = days["r"].to_numpy()
    tr = days[TRENDS].to_numpy()
    mu, sd = tr[base].mean(0), tr[base].std(0)
    zt = (tr - mu) / sd
    sim_t = -np.sqrt(((zt[query][:, None] - zt[base][None]) ** 2).mean(2))
    res = {}

    def day_level(name, sim, ok):
        for k in ks:
            f = np.full((len(query), 2), np.nan)
            nb = base[ok[1]][top(sim, k)]
            f[ok[0]] = np.c_[r[nb].mean(1), np.abs(r[nb]).mean(1)]
            res[name, k] = f

    day_level("trend", sim_t, (np.ones(len(query), bool), np.ones(len(base), bool)))

    lb, lq = links[links["di"].isin(base)], links[links["di"].isin(query)]
    vb, vq = vec[lb["ni"]], vec[lq["ni"]]
    center = vb.mean(0)                                      # the common part of all headlines says nothing
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    vb, vq = unit(vb - center), unit(vq - center)

    def day_vectors(l, v, rows):
        m = np.zeros((len(rows), v.shape[1]), np.float32)
        np.add.at(m, np.searchsorted(rows, l["di"]), v)
        ok = np.isin(rows, l["di"])
        return unit(m[ok]), ok
    db, okb = day_vectors(lb, vb, base)
    dq, okq = day_vectors(lq, vq, query)
    sim_n = dq @ db.T
    day_level("news_day", sim_n, (okq, okb))
    day_level("news_day_trend", zrows(sim_n) + zrows(sim_t[okq][:, okb]), (okq, okb))

    bi = np.searchsorted(base, lb["di"])                     # headline -> column of sim_t
    qi = np.searchsorted(query, lq["di"].to_numpy())
    f = {key: [] for key in [(m, k) for m in ("headline", "headline_trend") for k in ks]}
    found = []
    for a in range(0, len(lq), 1000):
        s = vq[a:a + 1000] @ vb.T
        pool = top(s, POOL)
        st = sim_t[qi[a:a + 1000][:, None], bi[pool]]
        rr = np.take_along_axis(pool, np.argsort(-st, axis=1, kind="stable"), 1)
        for m, idx in (("headline", pool), ("headline_trend", rr)):
            y = r[lb["di"].to_numpy()[idx]]
            for k in ks:
                f[m, k].append(np.c_[y[:, :k].mean(1), np.abs(y[:, :k]).mean(1)])
        found.append(np.c_[rr[:, :3], np.take_along_axis(s, rr[:, :3], 1)])
    for key, x in f.items():
        x = pd.DataFrame(np.concatenate(x)).groupby(qi).mean()
        res[key] = x.reindex(range(len(query))).to_numpy()
    return res, (lq, lb, np.concatenate(found))


# ----------------------------- METRICS -------------------------------------


def binom_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else float("nan")


def ranks(x):
    """Average ranks, ties share one rank."""
    _, inv, cnt = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    a, b = a - a.mean(), b - b.mean()
    s = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / s) if s > 0 else float("nan")


def ci_spearman(day, x, y, n=2000, seed=42):
    """95 % interval, whole weeks are resampled."""
    week = pd.DatetimeIndex(day).to_period("W").asi8
    g = [np.where(week == w)[0] for w in np.unique(week)]
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    v = [spearman(x[i], y[i]) for i in (np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]) for _ in range(n))]
    return [round(float(q), 3) for q in np.nanpercentile(v, [2.5, 97.5])]


def score(up, r):
    """up: True / False per day; days without a price move are not counted."""
    m = r != 0
    k, n = int((up[m] == (r[m] > 0)).sum()), int(m.sum())
    return {"days": n, "correct": k, "accuracy": round(k / n, 3), "p": round(binom_p(k, n), 4)}


def run_one(asset, days, links, vec, arrival, base_from):
    val0, t0, t1 = periods(arrival)
    d, nx = days["day"], days["next_day"]
    since = d >= pd.Timestamp(base_from)
    rows = lambda m: np.where(m)[0]
    # k is chosen on the year before the check period, searching only in older data
    vb, vq = rows(since & (nx <= val0)), rows((d >= val0) & (nx <= t0))
    val, _ = search(days, links, vec, vb, vq, KS)
    r = days["r"].to_numpy()
    best = {}
    for m in METHODS:
        c = {k: spearman(val[m, k][:, 0], r[vq]) for k in KS}
        best[m] = max(c, key=lambda k: -9 if np.isnan(c[k]) else c[k]), c
    base, query = rows(since & (nx <= t0)), rows((d >= t0) & (d < t1))
    res, found = search(days, links, vec, base, query, sorted({b[0] for b in best.values()}))
    y, mean = r[query], r[base].mean()
    lines, pred = [], []
    for m in METHODS:
        k = best[m][0]
        f = np.where(np.isnan(res[m, k]), [mean, np.abs(r[base]).mean()], res[m, k])
        lines.append({"method": m, "k": k, "val_spearman": round(best[m][1][k], 3), **score(f[:, 0] > mean, y),
                      "spearman": round(spearman(f[:, 0], y), 3), "ci95": ci_spearman(d[query], f[:, 0], y),
                      "size_spearman": round(spearman(f[:, 1], np.abs(y)), 3)})
        pred.append(pd.DataFrame({"day": d[query], "method": m, "k": k, "forecast": f[:, 0], "forecast_size": f[:, 1],
                                  "base_mean": mean, "fact": y}))
    q = days.iloc[query]
    rng = np.random.default_rng(42)
    k = best[MAIN][0]
    rnd = [((r[rng.choice(base, (len(query), k))].mean(1) > mean) == (y > 0))[y != 0].mean() for _ in range(RANDOM_RUNS)]
    simple = {"always_up": score(np.ones(len(y), bool), y), "always_down": score(np.zeros(len(y), bool), y),
              "trend_1w_goes_on": score(q["trend_1w"].to_numpy() > 0, y)}
    info = {"base_days": len(base), "base_last_outcome": str(nx[base].max().date()), "check_days": len(query),
            "check": [str(d[query].min().date()), str(d[query].max().date())],
            "headlines_base": int(links["di"].isin(base).sum()), "headlines_check": int(links["di"].isin(query).sum()),
            "methods": lines, "simple_rules": simple,
            "random_moments_accuracy": [round(float(x), 3) for x in np.percentile(rnd, [2.5, 50, 97.5])],
            "vol10_size_spearman": round(spearman(q["vol10"], np.abs(y)), 3)}
    return info, pd.concat(pred), examples(days, found)


def examples(days, found):
    """For the report: each headline of the check period with its closest moment, trends then and now."""
    lq, lb, x = found
    tcols = TRENDS
    out = []
    for rank in range(3):
        b = lb.iloc[x[:, rank].astype(int)]
        now, then = days.iloc[lq["di"]], days.iloc[b["di"]]
        e = pd.DataFrame({"day": now["day"].to_numpy(), "news": lq["news"].to_numpy(), "rank": rank + 1,
                          "similarity": x[:, 3 + rank].round(3), "past_day": then["day"].to_numpy(),
                          "past_news": b["news"].to_numpy()})
        for c in tcols:
            e[f"{c}_now"], e[f"{c}_then"] = now[c].round(2).to_numpy(), then[c].round(2).to_numpy()
        e["past_next_move"], e["fact"] = then["r"].round(3).to_numpy(), now["r"].round(3).to_numpy()
        out.append(e)
    return pd.concat(out).sort_values(["day", "news", "rank"])


def verdicts(res):
    """Success criterion of PLAN.md: the main method with the full base, Holm correction over the assets."""
    out = {}
    for n, arr in enumerate(dict.fromkeys(k[0] for k in res)):
        main = {a: next(m for m in res[arr, "all", a]["methods"] if m["method"] == MAIN) for a in ASSETS}
        run = 0
        for i, a in enumerate(sorted(ASSETS, key=lambda a: main[a]["p"])):
            run = max(run, min(1, main[a]["p"] * (len(ASSETS) - i)))
            rule = max(s["correct"] for s in res[arr, "all", a]["simple_rules"].values())
            out[f"{arr}/{a}"] = {"main": n == 0, "p_holm": round(run, 4), "correct": main[a]["correct"], "best_simple_rule": rule,
                                 "spearman": main[a]["spearman"],
                                 "success": bool(run < 0.05 and main[a]["correct"] > rule and main[a]["spearman"] > 0)}
    return out


def table(res):
    t = []
    for (arr, base, a), i in res.items():
        t += [f"\n### {arr} · основа {base} · {a}\n",
              f"Перевірка {i['check'][0]} – {i['check'][1]}, днів у основі {i['base_days']}, новин у пошуку "
              f"{i['headlines_base']:,}.\n",
              "| Спосіб | k | Вгадано | p | Спірмен | 95 % | Розмір руху |", "|---|---|---|---|---|---|---|"]
        t += [f"| {m['method']} | {m['k']} | {m['correct']}/{m['days']} | {m['p']:.3f} | {m['spearman']:.2f} | "
              f"{m['ci95'][0]:.2f}…{m['ci95'][1]:.2f} | {m['size_spearman']:.2f} |" for m in i["methods"]]
        t += [f"| *{n}* | | {s['correct']}/{s['days']} | {s['p']:.3f} | | | |" for n, s in i["simple_rules"].items()]
        t += [f"| *vol10* | | | | | | {i['vol10_size_spearman']:.2f} |"]
    return "\n".join(t) + "\n"


def run_asset(a, news, vec, arrivals, out):
    days = load_days(a)
    links = attach(news, days, a)
    res, pred = {}, []
    for arr, date in arrivals.items():
        for base, since in BASES.items():
            info, p, ex = run_one(a, days, links, vec, date, since)
            res[arr, base, a] = info
            pred.append(p.assign(asset=a, arrival=arr, base=base))
            if base == "all":
                ex.to_csv(os.path.join(out, f"analogs_{arr}_{a}.csv"), sep=";", index=False, encoding="utf-8-sig")
    return res, pd.concat(pred)


def run(real, out, arrivals):
    news = load_news()
    if real:
        news, vec = load_vectors(news)
    else:
        vec = fake_vectors(news)
    os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(len(ASSETS), mp_context=get_context("spawn")) as pool:
        parts = [f.result() for f in [pool.submit(run_asset, a, news, vec, arrivals, out) for a in ASSETS]]
    res = {k: i for part, _ in parts for k, i in part.items()}
    num = ["forecast", "forecast_size", "base_mean", "fact"]
    pred = pd.concat([p for _, p in parts])
    pred.round({c: 4 for c in num}).to_csv(os.path.join(out, "predictions.csv"), sep=";", index=False)
    v = verdicts(res)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({"verdict": v, "runs": {"/".join(k): i for k, i in res.items()}}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write(table(res))
    print(table(res), json.dumps(v, indent=1), sep="\n")
    return res


def check(which):
    """Checks of the method on an older period.
    signal - vectors that contain the next move: the search must find it (if not, a negative result means nothing).
    future - all prices and headlines after the check period are spoiled: forecasts must not change."""
    if which == "calm":                                      # the calm flag of a day must not change when later prices are cut
        for a in ASSETS:
            days = load_days(a)
            for lv in ("wide", "middle", "narrow"):
                full = calm(days, a, lv)
                for i in range(400, len(days), 97):
                    assert (calm(days.iloc[:i + 1], a, lv) == full[:i + 1]).all(), "calm flag sees the future"
        print("check calm: OK")
        return
    a, arrival = "btc", "2023-06-01"
    _, t0, t1 = periods(arrival)
    news, days = load_news(), load_days(a)
    links = attach(news, days, a)
    rng = np.random.default_rng(0)
    if which == "signal":
        vec = rng.normal(size=(len(news), 64)).astype(np.float32)
        vec[links["ni"], 0] += 4 * np.sign(days["r"].to_numpy()[links["di"]])
        info, _, _ = run_one(a, days, links, vec, arrival, BASES["all"])
        got = {m["method"]: m["accuracy"] for m in info["methods"]}
        assert min(got[m] for m in METHODS if m != "trend") > 0.9, got
    else:
        vec = fake_vectors(news)
        one = run_one(a, days, links, vec, arrival, BASES["all"])[1]
        late = (days["day"] >= t1).to_numpy()
        spoiled = days.copy()
        cols = [c for c in days if c not in ("day", "next_day")]
        spoiled.loc[late, cols] = rng.normal(size=(late.sum(), len(cols))) * 50
        # answers of the check days themselves must not matter for the forecast either
        test = ((days["day"] >= t0) & (days["day"] < t1)).to_numpy()
        spoiled.loc[test, "r"] = rng.normal(size=test.sum())
        v2 = vec.copy()
        v2[(news["known_at"] >= t1 + H8).to_numpy()] = rng.normal(size=vec.shape[1])
        two = run_one(a, spoiled, links, v2, arrival, BASES["all"])[1]
        assert np.allclose(one[["forecast", "forecast_size"]], two[["forecast", "forecast_size"]]), "future leaks"
        got = f"{len(one)} forecasts unchanged"
    print(f"check {which}: OK", got)


# ----------------------------- LONG CHECK ----------------------------------

LONG_END, LONG_WINDOWS, K_WINDOWS = pd.Timestamp("2024-10-05"), {"all": 16, "after_first_term": 10}, 6


def calm(days, asset, level="middle"):
    """True for days that end a calm month (plateau or slow growth, no sharp falls). Only prices up to 08:00 of the day."""
    fall, worst = {"wide": (1.0, 3.0), "middle": (0.8, 2.5), "narrow": (0.6, 2.0)}[level]
    d = days.set_index("day")
    lr = np.log(d["price"]).diff() * 100
    sd = lr.shift(1).rolling("365D", min_periods=200).std()
    month = sd * np.sqrt(21 if asset == "gold" else 30)      # a usual move in a month, %
    drop = ((d["price"] / d["price"].rolling("30D").max() - 1) * 100).rolling("30D").min()
    ok = d["trend_1m"].between(-0.5 * month, 1.5 * month) & (drop > -fall * month) & ((lr / sd).rolling("30D").min() > -worst)
    return (ok & sd.notna()).to_numpy()


def long_asset(a, news, vec, only_all=False, level=None):
    """Forecasts of all windows. k of a window is chosen on the 6 windows before it, which are forecast the same way."""
    days = load_days(a)
    links = attach(news, days, a)
    d, nx, r = days["day"], days["next_day"], days["r"].to_numpy()
    keep = calm(days, a, level) if level else np.ones(len(days), bool)
    out, chosen = [], []
    for name, since in BASES.items():
        if only_all and name != "all":
            continue
        n = LONG_WINDOWS[name]
        starts = [LONG_END - pd.DateOffset(months=2 * i) for i in range(n + K_WINDOWS, 0, -1)]
        done = []
        for w, t0 in enumerate(starts):
            t1 = t0 + pd.DateOffset(months=2)
            base = np.where((d >= pd.Timestamp(since)) & (nx <= t0) & keep)[0]
            query = np.where((d >= t0) & (d < t1) & keep)[0]
            if not len(query):
                done.append((query, {(m, k): np.zeros((0, 2)) for m in METHODS for k in KS}))
                continue
            res, _ = search(days, links, vec, base, query, KS)
            mean = r[base].mean(), np.abs(r[base]).mean()
            res = {key: np.where(np.isnan(f), mean, f) - [mean[0], 0] for key, f in res.items()}
            if w >= K_WINDOWS:
                past = done[-K_WINDOWS:]
                assert not (d[np.concatenate([q for q, _ in past])] >= t0).any(), "k is chosen on the window itself"
                for m in METHODS:
                    c = {k: spearman(np.concatenate([f[m, k][:, 0] for _, f in past]),
                                     r[np.concatenate([q for q, _ in past])]) for k in KS}
                    k = max(c, key=lambda k: -9 if np.isnan(c[k]) else c[k])
                    chosen.append({"base": name, "window": str(t0.date()), "method": m, "k": k})
                    out.append(pd.DataFrame({
                        "asset": a, "base": name, "window": t0, "method": m, "day": d[query], "signal": res[m, k][:, 0],
                        "size": res[m, k][:, 1], "fact": r[query], "trend_1w": days["trend_1w"][query],
                        "vol10": days["vol10"][query]}))
            done.append((query, res))
    return pd.concat(out, ignore_index=True), pd.DataFrame(chosen).assign(asset=a)


def long_scores(p):
    y = p["fact"].to_numpy()
    return {**score(p["signal"].to_numpy() > 0, y), "spearman": round(spearman(p["signal"], y), 3),
            "ci95": ci_spearman(p["day"], p["signal"], y), "size_spearman": round(spearman(p["size"], np.abs(y)), 3)}


def calm_asset(a, news, vec, level):
    p, _ = long_asset(a, news, vec, only_all=True, level=level)
    full = pd.read_csv(os.path.join(OUT, "long", "predictions.csv"), sep=";", parse_dates=["day"])
    full = full[(full["asset"] == a) & (full["base"] == "all")]
    y1 = p[p["method"] == MAIN]
    y = y1["fact"].to_numpy()
    res = {"base_days_first_window": int((calm(load_days(a), a, level) & (load_days(a)["next_day"] <= p["window"].min())).sum()),
           "methods": {}, "full_base_same_days": {}, "simple_rules": {
               "always_up": score(np.ones(len(y), bool), y), "always_down": score(np.zeros(len(y), bool), y),
               "trend_1w_goes_on": score(y1["trend_1w"].to_numpy() > 0, y)}}
    for m in METHODS:
        g = p[p["method"] == m]
        res["methods"][m] = long_scores(g)
        f = full[(full["method"] == m) & full["day"].isin(g["day"])]
        assert len(f) == len(g)
        res["full_base_same_days"][m] = long_scores(f)
    res["by_year"] = {int(n): score(g["signal"].to_numpy() > 0, g["fact"].to_numpy())
                      for n, g in y1.groupby(y1["day"].dt.year)}
    return a, level, res, p.assign(level=level)


def calm_run():
    news, vec = load_vectors(load_news())
    levels = ["wide", "middle", "narrow"]
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        parts = [f.result() for f in [pool.submit(calm_asset, a, news, vec, lv) for lv in levels for a in ASSETS]]
    res = {(lv, a): x for a, lv, x, _ in parts}
    verdict, run_p = {}, 0
    for i, a in enumerate(sorted(ASSETS, key=lambda a: res["middle", a]["methods"][MAIN]["p"])):
        x = res["middle", a]
        m = x["methods"][MAIN]
        run_p = max(run_p, min(1, m["p"] * (len(ASSETS) - i)))
        rule = max(v["correct"] for v in x["simple_rules"].values())
        verdict[a] = {**m, "p_holm": round(run_p, 4), "best_simple_rule": rule, "by_year": x["by_year"],
                      "success": bool(run_p < 0.05 and m["correct"] > rule and m["spearman"] > 0)}
    t = []
    for lv in levels:
        for a in ASSETS:
            x = res[lv, a]
            t += [f"\n### рівень {lv} · {a}\n", f"Спокійних днів в основі першого вікна: {x['base_days_first_window']}\n",
                  "| Спосіб | Вгадано | % | p | Спірмен | 95 % | Основа без відбору, ті самі дні |", "|---|---|---|---|---|---|---|"]
            for m in METHODS:
                v, f = x["methods"][m], x["full_base_same_days"][m]
                t.append(f"| {m} | {v['correct']}/{v['days']} | {v['accuracy']:.1%} | {v['p']:.3f} | {v['spearman']:.2f} | "
                         f"{v['ci95'][0]:.2f}…{v['ci95'][1]:.2f} | {f['correct']}/{f['days']} |")
            t += [f"| *{n}* | {v['correct']}/{v['days']} | {v['accuracy']:.1%} | {v['p']:.3f} | | | |"
                  for n, v in x["simple_rules"].items()]
    out = os.path.join(OUT, "calm")
    os.makedirs(out, exist_ok=True)
    pd.concat([p for *_, p in parts]).round({c: 4 for c in ("signal", "size", "fact", "vol10")}).to_csv(
        os.path.join(out, "predictions.csv"), sep=";", index=False)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({"verdict": verdict, "runs": {"/".join(k): v for k, v in res.items()}}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(t) + "\n")
    print("\n".join(t), json.dumps(verdict, indent=1), sep="\n")


def long(control=None):
    news = load_news()
    news, vec = load_vectors(news)
    if control:                                              # btc is enough for the controls
        rng = np.random.default_rng(0)
        vec = rng.normal(size=(len(news), 64)).astype(np.float32)
        if control == "signal":
            days = load_days("btc")
            links = attach(news, days, "btc")
            vec[links["ni"], 0] += 4 * np.sign(days["r"].to_numpy()[links["di"]])
        p, _ = long_asset("btc", news, vec, only_all=True)
        print(f"control {control}:", {m: score(g["signal"].to_numpy() > 0, g["fact"].to_numpy()) for m, g in p.groupby("method")})
        return
    with ProcessPoolExecutor(len(ASSETS), mp_context=get_context("spawn")) as pool:
        parts = [f.result() for f in [pool.submit(long_asset, a, news, vec) for a in ASSETS]]
        p = pd.concat([x for x, _ in parts], ignore_index=True)
        cells = {k: g for k, g in p.groupby(["base", "asset", "method"])}
        res = dict(zip(cells, pool.map(long_scores, cells.values())))
    out = os.path.join(OUT, "long")
    os.makedirs(out, exist_ok=True)
    p.round({c: 4 for c in ("signal", "size", "fact", "vol10")}).to_csv(os.path.join(out, "predictions.csv"), sep=";", index=False)
    pd.concat([c for _, c in parts]).to_csv(os.path.join(out, "chosen_k.csv"), sep=";", index=False)

    t, simple = [], {}
    for base in BASES:
        for a in ASSETS:
            g = cells[base, a, MAIN]
            y = g["fact"].to_numpy()
            simple[base, a] = {"always_up": score(np.ones(len(y), bool), y), "always_down": score(np.zeros(len(y), bool), y),
                               "trend_1w_goes_on": score(g["trend_1w"].to_numpy() > 0, y)}
            t += [f"\n### основа {base} · {a}\n", f"{g['day'].min().date()} – {g['day'].max().date()}\n",
                  "| Спосіб | Вгадано | % | p | Спірмен | 95 % | Розмір руху |", "|---|---|---|---|---|---|---|"]
            for m in METHODS:
                x = res[base, a, m]
                t.append(f"| {m} | {x['correct']}/{x['days']} | {x['accuracy']:.1%} | {x['p']:.3f} | {x['spearman']:.3f} | "
                         f"{x['ci95'][0]:.2f}…{x['ci95'][1]:.2f} | {x['size_spearman']:.2f} |")
            t += [f"| *{n}* | {x['correct']}/{x['days']} | {x['accuracy']:.1%} | {x['p']:.3f} | | | |"
                  for n, x in simple[base, a].items()]
            t.append(f"| *vol10* | | | | | | {spearman(g['vol10'], np.abs(y)):.2f} |")
    main = {a: res["all", a, MAIN] for a in ASSETS}
    verdict, run_p = {}, 0
    for i, a in enumerate(sorted(ASSETS, key=lambda a: main[a]["p"])):
        run_p = max(run_p, min(1, main[a]["p"] * (len(ASSETS) - i)))
        rule = max(x["correct"] for x in simple["all", a].values())
        g = cells["all", a, MAIN]
        part = lambda m: score(g["signal"].to_numpy()[m] > 0, g["fact"].to_numpy()[m])
        verdict[a] = {**main[a], "p_holm": round(run_p, 4), "best_simple_rule": rule,
                      "success": bool(run_p < 0.05 and main[a]["correct"] > rule and main[a]["spearman"] > 0),
                      "without_last_window": part((g["window"] < g["window"].max()).to_numpy()),
                      "by_year": {int(y): part((g["day"].dt.year == y).to_numpy()) for y in g["day"].dt.year.unique()}}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({"verdict": verdict, "methods": {"/".join(k): v for k, v in res.items()},
                   "simple_rules": {"/".join(k): v for k, v in simple.items()}}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(t) + "\n")
    print("\n".join(t), json.dumps(verdict, indent=1), sep="\n")


def gold_rule(end="2026-11-18"):
    """The rule found in the calm check, unchanged, on the days that were never used (PLAN.md, last part)."""
    global WORK
    WORK = os.path.join(WORK, "after_2024-10")               # the main days.csv must stay without this period
    os.makedirs(WORK, exist_ok=True)
    export_days(end)
    d = load_days("gold")
    new = d["day"] >= LONG_END
    print(f"trading days {d.loc[new, 'day'].min().date()} - {d.loc[new, 'day'].max().date()}: {new.sum()}")
    out = {}
    for lv in ("narrow", "middle", "wide"):
        g = d[calm(d, "gold", lv) & new]
        y, up = g["r"].to_numpy(), g["trend_1w"].to_numpy() > 0
        if not len(g):
            out[lv] = {"days": 0}
            continue
        out[lv] = {"rule": score(up, y), "always_up": score(np.ones(len(y), bool), y), "trend_up_share": round(up.mean(), 3),
                   "episodes": int((np.diff(g.index) > 1).sum() + 1),
                   "by_year": {int(n): score(x["trend_1w"].to_numpy() > 0, x["r"].to_numpy())
                               for n, x in g.groupby(g["day"].dt.year)}}
    m = out["narrow"]
    out["success"] = bool(m.get("rule") and m["rule"]["days"] >= 30 and m["rule"]["p"] < 0.05
                          and m["rule"]["correct"] > m["always_up"]["correct"])
    with open(os.path.join(OUT, "calm", "gold_rule_after_2024-10.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "run", "long", "calm", "gold-rule", "smoke", "check"])
    ap.add_argument("which", nargs="?", choices=["signal", "future", "noise", "calm"])
    a = ap.parse_args()
    if a.cmd == "run":
        run(True, OUT, ARRIVALS)
    elif a.cmd == "export":
        export()
    elif a.cmd == "gold-rule":
        gold_rule()
    elif a.cmd == "calm":
        calm_run()
    elif a.cmd == "long":
        long(a.which)
    elif a.cmd == "check":
        check(a.which or "future")
    else:
        run(None, os.path.join(OUT, "_smoke"), {"older_period": "2023-06-01"})
