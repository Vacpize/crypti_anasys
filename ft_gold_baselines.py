#!/usr/bin/env python3
"""
Baselines of the gold series (FINETUNE_PLAN.md, 7.1): logistic regressions on the day level, fitted for every fold.
Regularization (and the weight of the text features) is picked on val log loss; test is only predicted.
The rule with the Claude annotation is skipped: headlines after 2021-12-08 are not annotated.

Output: experiments/<exp>/baselines/predictions.csv, choice.json, leak_check.json
Run: python3 ft_gold_baselines.py
"""

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ft_gold_common import (EXP_DIR, FOLDS, MACRO_FEATS, PRICE_FEATS, TARGETS, YEARS, auc, load_gold, log_loss_bin,
                            split_of, write_json)

RULES = {
    "const": [], "vol": ["vol10"], "prices": PRICE_FEATS, "prices_macro": PRICE_FEATS + MACRO_FEATS,
    "prices_macro_count": PRICE_FEATS + MACRO_FEATS + ["rel_news"], "prices_macro_text": PRICE_FEATS + MACRO_FEATS,
}
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TEXT_SCALE = [1.0, 3.0, 10.0]


def fit_rule(days, rule, target, fold):
    d = days.assign(split=split_of(days["day"], fold))
    tr, va, te = (d[d["split"] == s] for s in ("train", "val", "test"))
    tr = tr[tr["vol10"].notna()]
    ycol = TARGETS[target]
    share = float(tr[ycol].mean())
    info = {"train_share": round(share, 4), "val_loss_const": round(log_loss_bin(va[ycol], np.full(len(va), share)), 4)}
    if rule == "const":
        p_va, p_te = np.full(len(va), share), np.full(len(te), share)
    else:
        cols = RULES[rule] + (["last"] if target == "next" else [])      # the direction needs the sign of the last move
        med = tr[cols].median()
        sc = StandardScaler().fit(tr[cols].fillna(med))
        num = [sc.transform(x[cols].fillna(med)) for x in (tr, va, te)]
        variants = {None: num}
        if rule == "prices_macro_text":
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50_000, sublinear_tf=True)
            txt = [vec.fit_transform(tr["doc"]), vec.transform(va["doc"]), vec.transform(te["doc"])]
            variants = {s: [hstack([csr_matrix(a), b * s]).tocsr() for a, b in zip(num, txt)] for s in TEXT_SCALE}
        best = None
        for s, (xtr, xva, xte) in variants.items():
            for c in C_GRID:
                m = LogisticRegression(C=c, max_iter=3000).fit(xtr, tr[ycol])
                loss = log_loss_bin(va[ycol], m.predict_proba(xva)[:, 1])
                if best is None or loss < best[0]:
                    best = (loss, c, s, m.predict_proba(xva)[:, 1], m.predict_proba(xte)[:, 1])
        info.update(C=best[1], text_scale=best[2])
        p_va, p_te = best[3], best[4]
    info["val_loss"] = round(log_loss_bin(va[ycol], p_va), 4)
    out = pd.concat([pd.DataFrame({"day": x["day"], "split": s, "r": x["r"], "y": x[ycol], "p": p,
                                   "event_day": x["event_day"], "n_news": x["n_news"]})
                     for x, s, p in ((va, "val", p_va), (te, "test", p_te))])
    return out.assign(rule=rule, target=target, fold=fold), (f"{target}/{rule}/{fold}", info)


def leak_check(days):
    """Macro features shifted one day forward look into the forecast window: AUC must rise clearly."""
    sh = days.copy()
    # the yield change and the size of the Fed surprise of the forecast window itself
    cols = [c for c in MACRO_FEATS if c not in ("fed_next", "cpi_next")]
    sh[cols] = sh[cols].shift(-1)
    res = {}
    for name, tab in (("honest", days), ("shifted_one_day_forward", sh)):
        part = pd.concat([fit_rule(tab, "prices_macro", "big", y)[0] for y in YEARS])
        part = part[part["split"] == "test"]
        res[name] = round(auc(part["y"], part["p"]), 4)
    return res


def main():
    news, days = load_gold()
    days["doc"] = days["day"].map(news.groupby("day")["text_a"].agg(" \n ".join)).fillna("")
    jobs = [(r, t, f) for t in TARGETS for r in RULES for f in FOLDS]
    res = Parallel(n_jobs=min(8, os.cpu_count()))(delayed(fit_rule)(days, *j) for j in jobs)
    out = os.path.join(EXP_DIR, "baselines")
    os.makedirs(out, exist_ok=True)
    pred = pd.concat([r[0] for r in res], ignore_index=True)
    pred.round(5).to_csv(os.path.join(out, "predictions.csv"), index=False)
    write_json(dict(r[1] for r in res), os.path.join(out, "choice.json"))
    lk = leak_check(days)
    write_json(lk, os.path.join(out, "leak_check.json"))
    te = pred[(pred["split"] == "test") & (pred["target"] == "big")]
    print("ROC-AUC of 'big' on test:")
    tab = {r: {**{f: auc(g["y"], g["p"]) for f, g in x.groupby("fold")},
               "2022-2025": auc(*x.loc[x["fold"] != "final", ["y", "p"]].to_numpy().T)} for r, x in te.groupby("rule")}
    print(pd.DataFrame(tab).T.reindex(RULES).round(3).to_string())
    print("time rule check:", lk)


if __name__ == "__main__":
    main()
