"""
Shared pieces of the gold series (FINETUNE_PLAN.md, subsections 2.1-8.1): folds, features, metrics, bootstrap.
The first series (ft_common.py, ft_data.py, ft_baselines.py, ft_train.py, ft_report.py) is not changed by it.

Unit = trading day T (weekday). The forecast is made at 08:00 UTC of T for the move until 08:00 UTC of the
next trading day:
  big  - |r| >= 0.8 % (main target)
  next - r > 0 (control target)
"""

import os

import numpy as np
import pandas as pd

from ft_common import DATA_DIR, HERE, write_json, _plt  # noqa: F401  (re-exported for the other gold scripts)

EXP_DIR = os.path.join(HERE, "experiments", os.environ.get("GOLD_EXP", "2026-12-22_gold-big-move"))
NEWS_CSV = os.path.join(DATA_DIR, "gold_news.csv")
DAYS_CSV = os.path.join(DATA_DIR, "gold_days.csv")

BIG_MOVE = 0.8                      # %, fixed (section 4.1)
TARGETS = {"big": "y_big", "next": "y_next"}
YEARS = ["2022", "2023", "2024", "2025"]
# fold: last train day, first and last val day, first and last test day (dates of T)
FOLDS = {
    "2022": ("2021-06-30", "2021-07-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    "2023": ("2022-06-30", "2022-07-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    "2024": ("2023-06-30", "2023-07-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    "2025": ("2024-06-30", "2024-07-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    "final": ("2026-07-17", "2026-07-18", "2026-08-17", "2026-08-18", "2026-11-18"),
}

PRICE_FEATS = ["vol10", "inertia10", "abs_last"]
MACRO_FEATS = ["d_2y", "abs_d_2y", "d_10y", "abs_d_10y", "abs_fed_surprise", "fed_next", "cpi_next"]


def load_gold():
    news = pd.read_csv(NEWS_CSV, sep=";", encoding="utf-8-sig", parse_dates=["day"])
    days = pd.read_csv(DAYS_CSV, sep=";", parse_dates=["day", "next_day"])
    return news, days


def split_of(day, fold):
    """Series of dates T -> 'train' / 'val' / 'test' / '' (not used in this fold)."""
    tr_end, va0, va1, te0, te1 = [pd.Timestamp(x) for x in FOLDS[fold]]
    return np.select([day <= tr_end, (day >= va0) & (day <= va1), (day >= te0) & (day <= te1)],
                     ["train", "val", "test"], default="")


def log_loss_bin(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def auc(y, p):
    from scipy.stats import rankdata
    y = np.asarray(y) > 0.5
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics_big(d):
    """d: y, p, event_day -> metrics of the 'big' target on the day level."""
    from sklearn.metrics import average_precision_score
    y, p = d["y"].to_numpy(), d["p"].to_numpy()
    q = d[d["event_day"] == 0]
    return {"days": int(len(d)), "share_big": round(float(y.mean()), 4), "auc": round(auc(y, p), 4),
            "avg_precision": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(((p - y) ** 2).mean()), 4), "log_loss": round(log_loss_bin(y, p), 4),
            "auc_no_event_days": round(auc(q["y"], q["p"]), 4), "days_no_event": int(len(q))}


def metrics_next(d):
    from scipy.stats import binomtest, spearmanr
    y, p = d["y"].to_numpy(), d["p"].to_numpy()
    k, n = int(((p > 0.5) == (y > 0.5)).sum()), int(len(d))
    rho = float(spearmanr(p, d["r"])[0]) if np.std(p) > 0 else float("nan")
    return {"days": n, "correct": k, "accuracy": round(k / n, 4), "always_up_correct": int(y.sum()),
            "p_value_binomial": round(float(binomtest(k, n, 0.5, alternative="greater").pvalue), 4),
            "auc": round(auc(y, p), 4), "spearman": round(rho, 4)}


def bootstrap_diff(day, y, p_new, p_ref, n=4000, seed=42):
    """AUC(p_new) - AUC(p_ref) with a 95 % interval, resampling whole weeks."""
    day = pd.DatetimeIndex(day)
    week = (day - pd.to_timedelta(day.weekday, unit="D")).to_numpy()
    groups = [np.where(week == w)[0] for w in np.unique(week)]
    y, p_new, p_ref = map(np.asarray, (y, p_new, p_ref))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        diffs.append(auc(y[i], p_new[i]) - auc(y[i], p_ref[i]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": round(auc(y, p_new) - auc(y, p_ref), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "weeks": len(groups)}
