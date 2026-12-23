#!/usr/bin/env python3
"""
Repeats the check of strength_backtest.py on days it has never seen: 2024-10-05 .. 2026-11-16, BTC and ETH.
Nothing is chosen here: the same features, model (`price`), penalty, threshold and 2-month windows as in
experiments/2026-12-23_move-strength/PLAN.md, retrained before every window. News features are not used (they did not
help in the main check). First the old days are counted again and must give exactly the published forecasts.

Needs the vector database (vector_db/, container crypti-vector-db); prices are copied to experiments/data/rag_new/.
Takes a few seconds, writes new_days.{json,csv} next to the results of the main check.

  python3 strength_new_days.py
"""

import json
import os

import rag_backtest as rb                                    # first: it limits the number of BLAS threads
import strength_backtest as sb
import numpy as np
import pandas as pd

LAST = "2026-11-17"                                          # the last day with prices at 08:00 for the outcome
NEW_STARTS = [sb.END + pd.DateOffset(months=2 * i) for i in range(13)]


def load():
    rb.WORK = os.path.join(rb.HERE, "experiments", "data", "rag_new")
    os.makedirs(rb.WORK, exist_ok=True)
    rb.export_days(LAST)


def features(asset):
    """sb.features() without news: their columns are filled with constants and are not used by the `price` model."""
    days = rb.load_days(asset)
    return sb.features(days, pd.DataFrame({"di": np.arange(len(days))}), np.ones(len(days)))


def walk(x, starts):
    cols, out = sb.PRICE + sb.weekdays(x), pd.Series(np.nan, x.index)
    y = x["y"].to_numpy()
    for t0 in starts:
        train = (x["next_day"] <= t0).to_numpy()
        query = (x.index >= t0) & (x.index < t0 + pd.DateOffset(months=2))
        if query.any():
            z = x[cols].to_numpy()
            out[query] = sb.fit_predict(z[train], y[train], z[query])
    return out.dropna()


def numbers(x, p):
    c = x.loc[p.index]
    y, s = c["y"].to_numpy() > 0, p.to_numpy()
    hit = ((s > 0.5) == y).astype(float)
    const = (y == (y.mean() > 0.5)).astype(float)            # the better constant answer, known only afterwards
    rule = ((c["vol10"].to_numpy() > 0) == y).astype(float)
    w = sb.weeks(c.index, sb.BOOT)
    q = lambda v, a, k=100: [round(k * float(t), 3 if k == 1 else 1) for t in np.nanpercentile(v, [50 - a / 2, 50 + a / 2])]
    sure = np.maximum(s, 1 - s) >= sb.SURE
    pc = lambda v: round(100 * float(v), 1)
    return {"days": len(y), "correct": int(hit.sum()), "accuracy": pc(hit.mean()), "ci95": q(sb.boot_mean(hit, w), 95),
            "const": pc(const.mean()), "vol10_rule": pc(rule.mean()),
            "minus_const": pc((hit - const).mean()), "minus_const_ci97.5": q(sb.boot_mean(hit - const, w), 97.5),
            "minus_rule": pc((hit - rule).mean()), "minus_rule_ci97.5": q(sb.boot_mean(hit - rule, w), 97.5),
            "auc": round(float(sb.auc(s, y)), 3), "auc_ci97.5": q(sb.boot_auc(s, y, w), 97.5, 1),
            "sure": {"days": int(sure.sum()), "share": pc(sure.mean()), "correct": int(hit[sure].sum()),
                     "accuracy": pc(hit[sure].mean()), "ci95": q(sb.boot_mean(hit[sure], w[:, sure]), 95),
                     "always_one_answer": pc(max(y[sure].mean(), 1 - y[sure].mean()))}}


def main():
    load()
    old = pd.read_csv(os.path.join(sb.OUT, "predictions.csv"), sep=";", parse_dates=["day"])
    res, rows = {}, []
    for a in ("btc", "eth"):
        x = features(a)
        p0 = walk(x, sb.STARTS[-sb.WINDOWS:])
        o = old[old["asset"] == a].set_index("day")["p_price"]
        gap = float((p0 - o).abs().max())
        assert len(p0) == len(o) and gap < 2e-4, f"{a}: the old forecasts are not reproduced, difference {gap}"
        p1 = walk(x, NEW_STARTS)
        both = pd.concat([p0, p1])
        part = {"old": p0, "new": p1, "all": both, **{f"all_{y}": g for y, g in both.groupby(both.index.year)}}
        for k in ("old", "new", "all"):
            part[k + "_without_saturday"] = part[k][part[k].index.day_of_week != 5]
        res[a] = {k: numbers(x, p) for k, p in part.items()}
        res[a]["new_period"] = [str(p1.index[i].date()) for i in (0, -1)]
        rows.append(x.loc[p1.index, ["r", "y", *sb.PRICE]].assign(p_price=p1, asset=a).round(4))
    pd.concat(rows).to_csv(os.path.join(sb.OUT, "new_days.csv"), sep=";", index_label="day")
    with open(os.path.join(sb.OUT, "new_days.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for a, r in res.items():
        for k, v in r.items():
            print(a, k, v if k == "new_period" else {i: j for i, j in v.items()})


if __name__ == "__main__":
    main()
