#!/usr/bin/env python3
"""
Will the next day's move be stronger than usual (size only, not direction), and do news or the event calendar add
anything to plain volatility? Rules, the main models and the success criteria were fixed before the first run:
experiments/2026-12-23_move-strength/PLAN.md.

Forecast at 08:00 UTC of day T, target: |move until 08:00 of the next day| > median |move| of the previous 365 days.
Logistic regression with L2, retrained for each of 16 windows of 2 months on earlier days only.
Needs experiments/data/rag/ (python3 rag_backtest.py export). Runs the check and the controls, about a minute.

  python3 strength_backtest.py
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import rag_backtest as rb                                    # first: it limits the number of BLAS threads
import numpy as np
import pandas as pd

OUT = os.path.join(rb.HERE, "experiments", "2026-12-23_move-strength")
END, WINDOWS = rb.LONG_END, 16                               # nothing from END on is used
STARTS = [END - pd.DateOffset(months=2 * i) for i in range(35, 0, -1)]      # 2018-12-05 .. 2024-08-05
CHECK = STARTS[-WINDOWS]                                     # 2022-02-05
SIZE_K, L2, SURE, BOOT, YEAR = 50, 10.0, 0.60, 5000, "365D"
FUTURE_CUT = pd.Timestamp("2022-06-20")

PRICE = ["vol5", "vol10", "vol30", "move1"]                  # + weekday
CALENDAR, COUNT, SIZE = ["fed", "cpi"], ["news_count"], ["size"]
MODELS = {"price": [], "price_calendar": CALENDAR, "price_count": COUNT, "price_size": SIZE, "price_news": COUNT + SIZE}
PAIRS = [("price", "const"), ("price", "vol10_rule"), ("price_news", "price"), ("price_calendar", "price"),
         ("price_count", "price"), ("price_size", "price"), ("price_news", "vol10_rule")]


# ----------------------------- FEATURES ------------------------------------


def size_feature(days, links, vec, until):
    """Mean |move| after 50 similar moments; the base of every window ends before the window."""
    out = np.full(len(days), np.nan)
    for t0 in (t for t in STARTS if t <= until):
        base = np.where(days["next_day"] <= t0)[0]
        query = np.where((days["day"] >= t0) & (days["day"] < t0 + pd.DateOffset(months=2)))[0]
        f = rb.search(days, links, vec, base, query, [SIZE_K])[0][rb.MAIN, SIZE_K][:, 1]
        out[query] = np.where(np.isnan(f), days["r"].abs().to_numpy()[base].mean(), f)
    return out


def events():
    """Only the dates of planned events; the published values are not even read."""
    e = pd.read_csv(os.path.join(rb.HERE, "macro_events.csv"), usecols=["datetime_utc", "event", "unscheduled"],
                    parse_dates=["datetime_utc"])
    e = e[e["unscheduled"] == 0]
    return {n: np.sort(e.loc[e["event"] == k, "datetime_utc"].to_numpy("datetime64[ns]"))
            for n, k in (("fed", "fed_rate"), ("cpi", "cpi"))}


def features(days, links, size):
    s = days.set_index("day")
    past = lambda x: x.rolling(YEAR, closed="left").median()                # days before T: their outcomes are known
    med = past(s["r"].abs())
    known = s["r"].shift(1)                                  # the move that ended at 08:00 of T (or before a hole)
    x = pd.DataFrame({"r": s["r"], "next_day": s["next_day"], "y": (s["r"].abs() > med).astype(float)})
    for n, v in (("vol5", known.rolling(5).std()), ("vol10", s["vol10"]), ("vol30", known.rolling(30).std())):
        x[n] = np.log(v / past(v))
    x["move1"] = np.log(0.1 + known.abs() / med)             # 0.1: a zero move has no logarithm
    x["size"] = np.log(size / med.to_numpy())
    n = pd.Series(np.bincount(links["di"], minlength=len(days)).astype(float), s.index)
    x["news_count"] = np.log((n + 1) / (n.shift(1).rolling(30).mean() + 1))
    a, b = (s.index + rb.H8).to_numpy(), (s["next_day"] + rb.H8).to_numpy()
    for name, t in events().items():                         # is there an event in (08:00 of T, 08:00 of the next day]
        x[name] = (np.searchsorted(t, b, "right") > np.searchsorted(t, a, "right")).astype(float)
    for w in sorted(s.index.day_of_week.unique()):
        x[f"wd{w}"] = (s.index.day_of_week == w).astype(float)
    x = x[x.index >= STARTS[0]]
    assert x.notna().all().all(), x.isna().sum().to_dict()
    return x


# ----------------------------- MODEL ---------------------------------------


def fit_predict(x, y, q):
    """Logistic regression, L2 on everything but the intercept, Newton steps; scales come from the training days."""
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 0, sd, 1)
    a, b = (np.c_[np.ones(len(m)), (m - mu) / sd] for m in (x, q))
    w, pen = np.zeros(a.shape[1]), np.r_[0, np.full(x.shape[1], L2)]
    for _ in range(50):
        p = 1 / (1 + np.exp(-a @ w))
        step = np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a + np.diag(pen), a.T @ (y - p) - pen * w)
        w += step
        if np.abs(step).max() < 1e-8:
            return 1 / (1 + np.exp(-b @ w))
    raise RuntimeError("logistic regression did not converge")


def weekdays(x):
    return [c for c in x if c.startswith("wd")]


def walk(x, models=MODELS, y=None, base=None):
    """Probability of "stronger" for every check day; a window is forecast by a model trained before it."""
    y = x["y"].to_numpy() if y is None else y
    out = {m: np.full(len(x), np.nan) for m in models}
    base = PRICE + weekdays(x) if base is None else base
    for t0 in STARTS[-WINDOWS:]:
        train = (x["next_day"] <= t0).to_numpy()
        query = ((x.index >= t0) & (x.index < t0 + pd.DateOffset(months=2)))
        for m, extra in models.items():
            z = x[base + extra].to_numpy()
            out[m][query] = fit_predict(z[train], y[train], z[query])
    return pd.DataFrame(out, index=x.index)[x.index >= CHECK]


# ----------------------------- METRICS -------------------------------------


def auc(score, y):
    n1 = y.sum()
    n0 = len(y) - n1
    return (rb.ranks(score)[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def weeks(index, n, seed=42):
    """Bootstrap by whole weeks: how many times each day is taken, one row per resample."""
    _, week = np.unique(index.to_period("W").asi8, return_inverse=True)
    g = week.max() + 1
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.integers(0, g, g), minlength=g) for _ in range(n)], float)[:, week]


def boot_auc(score, y, w):
    """auc() of every resample at once: pairs (stronger day, weaker day with a lower score), ties count as half."""
    o = np.argsort(score, kind="stable")
    s, pos, w = score[o], y[o] > 0, w[:, o]
    below = np.c_[np.zeros(len(w)), np.cumsum(w * ~pos, axis=1)]
    wins = (below[:, np.searchsorted(s, s[pos], "left")] + below[:, np.searchsorted(s, s[pos], "right")]) / 2
    return (w[:, pos] * wins).sum(1) / (w[:, pos].sum(1) * below[:, -1])


def boot_mean(v, w):
    return w @ v / w.sum(1)


def evaluate(x, p):
    """All numbers of one asset. Differences are counted on the same resampled weeks."""
    c = x[x.index >= CHECK]
    y = c["y"].to_numpy()
    always = float(y.mean() > 0.5)                           # the better constant answer, known only afterwards
    score = {"const": np.full(len(y), 0.5), "vol10_rule": c["vol10"].to_numpy(), **{m: p[m].to_numpy() for m in p}}
    hit = {m: (y == always) if m == "const" else ((s > (0 if m == "vol10_rule" else 0.5)) == (y > 0))
           for m, s in score.items()}
    hit = {m: h.astype(float) for m, h in hit.items()}
    boot = weeks(c.index, BOOT)
    b_acc = {m: boot_mean(h, boot) for m, h in hit.items()}
    b_auc = {m: boot_auc(s, y, boot) for m, s in score.items() if m != "const"}
    b_auc["const"] = np.full(BOOT, 0.5)
    q = lambda v, a: [round(float(t), 4) for t in np.nanpercentile(v, [50 - a / 2, 50 + a / 2])]
    res = {"days": len(y), "stronger_share": round(float(y.mean()), 4), "models": {}, "differences": {}}
    for m, s in score.items():
        r = {"correct": int(hit[m].sum()), "accuracy": round(hit[m].mean(), 4), "accuracy_ci95": q(b_acc[m], 95),
             "auc": round(auc(s, y), 4), "auc_ci95": q(b_auc[m], 95),
             "by_year": {int(t): {"days": int(k.sum()), "accuracy": round(hit[m][k].mean(), 4), "auc": round(auc(s[k], y[k]), 4)}
                         for t in np.unique(c.index.year) for k in [c.index.year == t]}}
        if m in p:
            sure = np.maximum(s, 1 - s) >= SURE
            r["sure"] = {"share": round(sure.mean(), 4), "days": int(sure.sum()), "correct": int(hit[m][sure].sum()),
                         "accuracy": round(hit[m][sure].mean(), 4),
                         "accuracy_ci95": q(boot_mean(hit[m][sure], boot[:, sure]), 95),
                         "always_one_answer": round(max(y[sure].mean(), 1 - y[sure].mean()), 4)}
        res["models"][m] = r
    for a, b in PAIRS:
        d = {}
        for name, v, one in (("accuracy", b_acc, hit), ("auc", b_auc, None)):
            pt = one[a].mean() - one[b].mean() if one else res["models"][a]["auc"] - res["models"][b]["auc"]
            d[name] = {"diff": round(float(pt), 4), "ci95": q(v[a] - v[b], 95), "ci97.5": q(v[a] - v[b], 97.5)}
        res["differences"][f"{a} - {b}"] = d
    d, m = res["differences"], res["models"]
    best = max(("price", "price_news"), key=lambda k: m[k]["accuracy"])
    res["verdict"] = {"strength_predicted": d["price - const"]["accuracy"]["ci97.5"][0] > 0,
                      "better_than_rule": d["price - vol10_rule"]["accuracy"]["ci97.5"][0] > 0,
                      "news_help": d["price_news - price"]["auc"]["ci97.5"][0] > 0 and d["price_news - price"]["accuracy"]["diff"] >= 0,
                      "accuracy_60": bool(m[best]["accuracy"] >= 0.6), "accuracy_60_confirmed": m[best]["accuracy_ci95"][0] > 0.6}
    return res


def explain(x, p):
    """Added after the results were seen, not a part of the plan: where does the price model get its accuracy from?"""
    c = x[x.index >= CHECK]
    y = c["y"].to_numpy()
    parts = {"price": p["price"].to_numpy(),
             "weekday_only": walk(x, {"m": []}, base=weekdays(x))["m"].to_numpy(),
             "volatility_only": walk(x, {"m": []}, base=PRICE)["m"].to_numpy()}
    wd = c.index.day_of_week
    groups = {"all": wd >= 0, "without_saturday": wd != 5, "saturday": wd == 5}      # gold has no Saturdays
    hit, rule = (parts["price"] > 0.5) == (y > 0), (c["vol10"].to_numpy() > 0) == (y > 0)
    sure = np.maximum(parts["price"], 1 - parts["price"]) >= SURE

    def ranges(k):
        w = weeks(c.index[k], BOOT)
        q = lambda v: [round(float(t), 4) for t in np.percentile(boot_mean(v[k].astype(float), w), [2.5, 97.5])]
        d = hit.astype(float) - rule
        return {"price_ci95": q(hit), "price_minus_rule": round(float(d[k].mean()), 4), "price_minus_rule_ci95": q(d),
                "sure_days": int((k & sure).sum()), "sure_accuracy": round(float(hit[k & sure].mean()), 4)}

    return {"stronger_share_by_weekday": {int(w): round(float(y[wd == w].mean()), 3) for w in np.unique(wd)},
            "parts": {g: {"days": int(k.sum()), "const": round(float(max(y[k].mean(), 1 - y[k].mean())), 4),
                          "vol10_rule": round(float(((c["vol10"].to_numpy()[k] > 0) == (y[k] > 0)).mean()), 4),
                          **{m: {"accuracy": round(float(((s[k] > 0.5) == (y[k] > 0)).mean()), 4), "auc": round(float(auc(s[k], y[k])), 4)}
                             for m, s in parts.items()}, **ranges(k)} for g, k in groups.items() if k.any()}}


# ----------------------------- RUN AND CONTROLS ----------------------------


def data(a, news):
    days = rb.load_days(a)
    days = days[days["day"] < END].reset_index(drop=True)
    return days, rb.attach(news, days, a)


def same_as_long(a, days, size):
    """Where the long check of rag_backtest.py also took k = 50, its numbers must be the same."""
    d = os.path.join(rb.OUT, "long")
    main = lambda f: f[(f["asset"] == a) & (f["base"] == "all") & (f["method"] == rb.MAIN)]
    k = main(pd.read_csv(os.path.join(d, "chosen_k.csv"), sep=";"))
    p = main(pd.read_csv(os.path.join(d, "predictions.csv"), sep=";", parse_dates=["day"]))
    p = p[p["window"].isin(k.loc[k["k"] == SIZE_K, "window"])]
    mine = pd.Series(size, days["day"]).reindex(p["day"]).to_numpy()
    assert np.allclose(mine, p["size"], atol=2e-3), f"{a}: size differs by {np.abs(mine - p['size']).max()}"
    return len(p)


def run_asset(a, news, vec):
    days, links = data(a, news)
    size = size_feature(days, links, vec, STARTS[-1])
    same = same_as_long(a, days, size) if a != "gold" else None              # gold there almost never took k = 50
    x = features(days, links, size)
    p = walk(x)
    res = {**evaluate(x, p), "size_checked_days": same, "explain_after_results": explain(x, p)}
    keep = x[x.index >= CHECK][["r", "y", *PRICE, *CALENDAR, *COUNT, *SIZE]]
    return a, res, keep.join(p.add_prefix("p_")).round(4).reset_index().assign(asset=a), x, size


def control_future(a, news, vec, size):
    """Prices, moves and headlines after the cut are spoiled: forecasts up to the cut must not change."""
    days, links = data(a, news)
    rng = np.random.default_rng(0)
    bad, v2 = days.copy(), vec.copy()
    late = (days["day"] > FUTURE_CUT).to_numpy()
    cols = [c for c in days if c not in ("day", "next_day")]
    bad.loc[late, cols] = np.abs(rng.normal(size=(late.sum(), len(cols)))) * 50 + 1
    bad.loc[days["next_day"] > FUTURE_CUT, "r"] = rng.normal(size=(days["next_day"] > FUTURE_CUT).sum()) * 50
    v2[(news["known_at"] > FUTURE_CUT + rb.H8).to_numpy()] = rng.normal(size=vec.shape[1])
    l2 = links[(links["known_at"] <= FUTURE_CUT + rb.H8) | (rng.random(len(links)) < 0.3)]
    s2 = size_feature(bad, l2, v2, FUTURE_CUT)
    s2 = np.where(np.isnan(s2), 1.0, s2)                     # windows after the cut are not compared
    one, two = walk(features(days, links, size)), walk(features(bad, l2, s2))
    early = one.index <= FUTURE_CUT
    assert np.allclose(one[early], two[early], atol=1e-9), "future leaks"
    assert not np.allclose(one[~early], two[~early], atol=1e-3), "nothing was spoiled"
    return {"asset": a, "unchanged_days": int(early.sum())}


def control_planted(x, shift, runs, seed):
    """The news count is replaced by answer * shift + noise. How often is it noticed (95 % interval above zero)?"""
    rng = np.random.default_rng(seed)
    y = x["y"].to_numpy()
    boot = weeks(x.index[x.index >= CHECK], 500)
    yc = y[x.index >= CHECK]
    gain, acc, seen = [], [], 0
    for _ in range(runs):
        p = walk(x.assign(news_count=y * shift + rng.normal(size=len(y))), {k: MODELS[k] for k in ("price", "price_count")})
        a, b = p["price_count"].to_numpy(), p["price"].to_numpy()
        gain.append(auc(a, yc) - auc(b, yc))
        acc.append(((a > 0.5) == (yc > 0)).mean() - ((b > 0.5) == (yc > 0)).mean())
        seen += int(np.percentile(boot_auc(a, yc, boot) - boot_auc(b, yc, boot), 2.5) > 0)
    return {"shift": shift, "runs": runs, "auc_gain": round(float(np.mean(gain)), 4),
            "accuracy_gain": round(float(np.mean(acc)), 4), "noticed": seen / runs}


def control_shuffle(x, runs=20):
    rng = np.random.default_rng(1)
    c = x.index >= CHECK
    aucs, accs, const = [], [], []
    for _ in range(runs):
        y = rng.permutation(x["y"].to_numpy())
        p = walk(x, {"price_news": MODELS["price_news"]}, y)["price_news"].to_numpy()
        aucs.append(auc(p, y[c]))
        accs.append(((p > 0.5) == (y[c] > 0)).mean())
        const.append(max(y[c].mean(), 1 - y[c].mean()))
    assert abs(np.mean(aucs) - 0.5) < 0.02, aucs
    return {"runs": runs, "auc_mean": round(float(np.mean(aucs)), 4), "auc_range": [round(float(f(aucs)), 4) for f in (min, max)],
            "accuracy_mean": round(float(np.mean(accs)), 4), "const_mean": round(float(np.mean(const)), 4)}


def tables(res, controls):
    pc = lambda v: f"{100 * v:.1f}"
    ci = lambda v, s=100, f=".1f": f"{s * v[0]:{f}}…{s * v[1]:{f}}"
    t = ["# Таблиці: сила руху наступного дня", "", "Створює `strength_backtest.py`. Назви моделей — у PLAN.md."]
    for a, r in res.items():
        years = list(r["models"]["price"]["by_year"])
        t += [f"\n## {a}\n", f"Днів {r['days']}, із них «сильніше» {pc(r['stronger_share'])} %.\n",
              "| Модель | Вгадано | Точність, % | 95 % | AUC | 95 % | " + " | ".join(f"{y}, %" for y in years) + " |",
              "|" + "---|" * (6 + len(years))]
        t += [f"| {m} | {v['correct']} | {pc(v['accuracy'])} | {ci(v['accuracy_ci95'])} | {v['auc']:.3f} | "
              f"{ci(v['auc_ci95'], 1, '.3f')} | " + " | ".join(pc(v["by_year"][y]["accuracy"]) for y in years) + " |"
              for m, v in r["models"].items()]
        t += ["\nAUC за роками:\n", "| Модель | " + " | ".join(map(str, years)) + " |", "|" + "---|" * (1 + len(years))]
        t += [f"| {m} | " + " | ".join(f"{v['by_year'][y]['auc']:.3f}" for y in years) + " |"
              for m, v in r["models"].items() if m != "const"]
        t += ["\n| Різниця | Точність, в. п. | 95 % | 97.5 % | AUC | 95 % | 97.5 % |", "|" + "---|" * 7]
        t += [f"| {n} | {100 * d['accuracy']['diff']:+.1f} | {ci(d['accuracy']['ci95'])} | {ci(d['accuracy']['ci97.5'])} | "
              f"{d['auc']['diff']:+.3f} | {ci(d['auc']['ci95'], 1, '.3f')} | {ci(d['auc']['ci97.5'], 1, '.3f')} |"
              for n, d in r["differences"].items()]
        t += [f"\nУпевнені дні (імовірність від {SURE:.0%}):\n",
              "| Модель | Частка днів, % | Вгадано | Точність, % | 95 % | Завжди одна відповідь на них, % |", "|" + "---|" * 6]
        t += [f"| {m} | {pc(s['share'])} | {s['correct']}/{s['days']} | {pc(s['accuracy'])} | {ci(s['accuracy_ci95'])} | "
              f"{pc(s['always_one_answer'])} |" for m, v in r["models"].items() if "sure" in v for s in [v["sure"]]]
        e = r["explain_after_results"]["parts"]
        t += ["\nЗвідки береться точність (додано після перегляду результатів; день — початок доби прогнозу, 08:00 UTC):\n",
              "| Дні | Кількість | const, % | vol10_rule, % | лише день тижня, % / AUC | лише волатильність, % / AUC | price, % / AUC | "
              "price, 95 % | price − vol10_rule, в. п. | Упевнені дні price |", "|" + "---|" * 10]
        t += [f"| {n} | {e[g]['days']} | {pc(e[g]['const'])} | {pc(e[g]['vol10_rule'])} | " + " | ".join(
              f"{pc(e[g][m]['accuracy'])} / {e[g][m]['auc']:.3f}" for m in ("weekday_only", "volatility_only", "price")) +
              f" | {ci(e[g]['price_ci95'])} | {100 * e[g]['price_minus_rule']:+.1f} ({ci(e[g]['price_minus_rule_ci95'])}) | "
              f"{pc(e[g]['sure_accuracy'])} % із {e[g]['sure_days']} |"
              for g, n in (("all", "усі"), ("without_saturday", "без субот"), ("saturday", "лише суботи")) if g in e]
    return "\n".join(t + ["\n## Контролі\n", "```json", json.dumps(controls, indent=1), "```"]) + "\n"


def main():
    news, vec = rb.load_vectors(rb.load_news())
    early = (news["known_at"] < END + rb.H8).to_numpy()
    news, vec = news[early].reset_index(drop=True), vec[early]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        jobs = {a: pool.submit(run_asset, a, news, vec) for a in rb.ASSETS}
        x, size = jobs["btc"].result()[3:]                   # btc is enough for most controls
        future = [pool.submit(control_future, "btc", news, vec, size)]
        strong = pool.submit(control_planted, x, 1.0, 1, 0)
        weak = [pool.submit(control_planted, x, s, 20, i) for i, s in enumerate((0.1, 0.2, 0.3), 1)]
        shuffle = pool.submit(control_shuffle, x)
        future.append(pool.submit(control_future, "gold", news, vec, jobs["gold"].result()[4]))
        done = [j.result() for j in jobs.values()]
        controls = {"future": [f.result() for f in future], "signal": strong.result(),
                    "weak_signal": [w.result() for w in weak], "shuffle": shuffle.result()}
    assert controls["signal"]["noticed"] == 1 and controls["signal"]["auc_gain"] > 0.1, controls["signal"]
    res = {d[0]: d[1] for d in done}
    os.makedirs(OUT, exist_ok=True)
    pd.concat([d[2] for d in done]).to_csv(os.path.join(OUT, "predictions.csv"), sep=";", index=False)
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump({"assets": res, "controls": controls}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "tables.md"), "w") as f:
        f.write(tables(res, controls))
    print(tables(res, controls), json.dumps({a: r["verdict"] for a, r in res.items()}, indent=1), sep="\n")


if __name__ == "__main__":
    main()
