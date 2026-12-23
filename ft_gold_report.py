#!/usr/bin/env python3
"""
Summary of the gold series (FINETUNE_PLAN.md, 7.1, 8.1): tables, ROC-AUC differences with "prices + macro"
(95 % interval, bootstrap by weeks), the criterion for stage 3, loss curves and calibration.
Days without headlines get the "prices + macro" forecast.

Run: python3 ft_gold_report.py   ->  experiments/<exp>/summary.json, summary.md, plots/*.png
"""

import glob
import json
import os

import numpy as np
import pandas as pd

from ft_gold_common import (EXP_DIR, FOLDS, YEARS, _plt, bootstrap_diff, metrics_big, metrics_next,
                            write_json)

REF = "prices_macro"
COLORS = {"train": "#457b9d", "val": "#e76f51", "const": "#6c757d", "best": "#2a9d8f"}


def read_runs():
    """-> {(model, variant, target, fold): (log, metrics, daily_test)} of the finished full runs."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(EXP_DIR, "*", "*", "metrics.json"))):
        d = os.path.dirname(f)
        with open(os.path.join(d, "config.json"), encoding="utf-8") as h:
            a = json.load(h)["args"]
        if a["tag"]:
            continue
        with open(f, encoding="utf-8") as h:
            m = json.load(h)
        key = (os.path.basename(os.path.dirname(d)), a["variant"], a["target"], a["fold"])
        runs[key] = (pd.read_csv(os.path.join(d, "train_log.csv")), m,
                     pd.read_csv(os.path.join(d, "daily_test.csv"), parse_dates=["day"]))
    return runs


def draw_loss(ax, log, m):
    t = m["training"]
    ax.plot(log["step"], log["train_loss"], color=COLORS["train"], label="train loss")
    ax.plot(log["step"], log["val_loss"], color=COLORS["val"], marker="o", ms=3, label="val loss")
    ax.axhline(t["val_loss_const"], color=COLORS["const"], ls="--", lw=1.2, label="val loss of the constant probability")
    b = t["best"]
    ax.scatter([b["step"]], [b["val_loss"]], s=70, facecolors="none", edgecolors=COLORS["best"], linewidths=2, zorder=5,
               label=f"best step {b['step']}: {b['val_loss']:.4f}")
    ax.set_xlabel("step")
    ax.set_ylabel("log loss")
    ax.legend(fontsize=7)


def loss_plots(runs, out):
    plt = _plt()
    groups = {}
    for (model, var, target, fold), (log, m, _) in runs.items():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        draw_loss(ax, log, m)
        ax.set_title(f"{model} | variant {var} | target {target} | {fold}")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"loss_{model}_{var}_{target}_{fold}.png"), dpi=110)
        plt.close(fig)
        groups.setdefault(fold, []).append((f"{model} {var}", target, log, m))
    # all runs together: val loss minus the constant, because its level differs between the folds
    folds = [f for f in FOLDS if f in groups]
    if not folds:
        return
    fig, axes = plt.subplots(1, len(folds), figsize=(4.2 * len(folds), 4.4), squeeze=False, sharey=True)
    names = sorted({n for g in groups.values() for n, *_ in g})
    palette = dict(zip(names, ["#e76f51", "#8d3b72", "#457b9d", "#2a9d8f", "#e9a13b", "#264653"]))
    for ax, f in zip(axes[0], folds):
        for n, _, log, m in groups[f]:
            c = m["training"]["val_loss_const"]
            ax.plot(log["epoch"], log["val_loss"] - c, color=palette[n], marker="o", ms=3, label=n)
            b = m["training"]["best"]
            ax.scatter([b["epoch"]], [b["val_loss"] - c], s=70, facecolors="none", edgecolors=palette[n], linewidths=2)
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set_title(f"{f}")
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("val loss - val loss of the constant\n(below 0 = better than the constant)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Val loss of all runs; circles mark the best step")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "val_loss_all.png"), dpi=120)
    plt.close(fig)


def calibration_plot(tables, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    for name, d in tables.items():
        q = pd.qcut(d["p"].rank(method="first"), 8, labels=False)
        g = d.groupby(q).agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(g["p"], g["y"], marker="o", ms=4, label=name)
    ax.plot([0, 0.8], [0, 0.8], color="black", lw=0.8, ls="--")
    ax.set_xlabel("forecast probability of a big move")
    ax.set_ylabel("observed share")
    ax.set_title("Calibration, 2022-2025")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calibration.png"), dpi=110)
    plt.close(fig)


def main():
    base = pd.read_csv(os.path.join(EXP_DIR, "baselines", "predictions.csv"), parse_dates=["day"])
    base = base[base["split"] == "test"]
    runs = read_runs()
    plots = os.path.join(EXP_DIR, "plots")
    os.makedirs(plots, exist_ok=True)
    loss_plots(runs, plots)

    summary, md = {"criterion": {}, "big": {}, "next": {}, "val_loss": {}}, []
    for target in ("big", "next"):
        b = base[base["target"] == target]
        ref = b[b["rule"] == REF].set_index("day")
        tables = {r: g.set_index("day")[["fold", "r", "y", "p", "event_day"]] for r, g in b.groupby("rule", sort=False)}
        for (model, var, t, fold), (_, _, daily) in runs.items():
            if t != target:
                continue
            x = ref.loc[ref["fold"] == fold, ["fold", "r", "y", "p", "event_day"]].copy()
            p = daily.set_index("day")["p"]
            assert set(p.index) <= set(x.index)
            x.loc[p.index, "p"] = p                            # days without headlines keep the reference forecast
            name = f"{model} {var}"
            tables[name] = pd.concat([tables[name], x]) if name in tables else x
        fn = metrics_big if target == "big" else metrics_next
        for name, d in tables.items():
            d = d.sort_index()
            y4 = d[d["fold"].isin(YEARS)]
            if set(y4["fold"]) != set(YEARS):
                continue
            res = {"2022-2025": fn(y4), "by_fold": {f: fn(g) for f, g in d.groupby("fold")}}
            if name != REF:
                res["diff_vs_prices_macro"] = {}
                for part, g in [("2022-2025", y4)] + list(d.groupby("fold")):
                    r = ref.loc[g.index, "p"]
                    res["diff_vs_prices_macro"][part] = bootstrap_diff(g.index, g["y"], g["p"], r)
                if target == "big":
                    dv = res["diff_vs_prices_macro"]
                    pos = sum(dv[y]["diff"] > 0 for y in YEARS)
                    res["passes_8_1"] = bool(dv["2022-2025"]["ci95"][0] > 0 and pos >= 3)
                    res["positive_years"] = pos
                    summary["criterion"][name] = res["passes_8_1"]
            summary[target][name] = res
        if target == "big":
            cal = {n: d[d["fold"].isin(YEARS)] for n, d in tables.items() if n == REF or n not in b["rule"].unique()}
            calibration_plot(cal, plots)
            md += ["| Модель | " + " | ".join(YEARS) + " | 2022–2025 | Різниця з «ціни + макро» [95 %] | Роки з плюсом | Фінальний test |",
                   "|" + "---|" * (len(YEARS) + 5)]
            for name, s in summary["big"].items():
                f = s["by_fold"]
                dv = s.get("diff_vs_prices_macro", {}).get("2022-2025")
                md.append(f"| {name} | " + " | ".join(f"{f[y]['auc']:.3f}" for y in YEARS)
                          + f" | {s['2022-2025']['auc']:.3f} | "
                          + (f"{dv['diff']:+.3f} [{dv['ci95'][0]:+.3f}; {dv['ci95'][1]:+.3f}]" if dv else "—")
                          + f" | {s.get('positive_years', '—')} | " + (f"{f['final']['auc']:.3f}" if "final" in f else "—") + " |")
        else:
            md += ["", "| Правило (`next`) | Правильних днів | p | «Завжди зросте» | Спірмен |", "|---|---|---|---|---|"]
            for name, s in summary["next"].items():
                m = s["2022-2025"]
                md.append(f"| {name} | {m['correct']}/{m['days']} | {m['p_value_binomial']} | {m['always_up_correct']} | {m['spearman']} |")

    md += ["", "| Запуск | Найкращий val loss | Сталий прогноз | Різниця | Найкращий крок | Кроків |", "|---|---|---|---|---|---|"]
    for k, (_, m, _) in runs.items():
        t = m["training"]
        name = "/".join(k)
        summary["val_loss"][name] = {"best": round(t["best"]["val_loss"], 4), "constant": t["val_loss_const"],
                                     "step": t["best"]["step"], "steps_done": t["steps_done"]}
        md.append(f"| {name} | {t['best']['val_loss']:.4f} | {t['val_loss_const']:.4f} | "
                  f"{t['best']['val_loss'] - t['val_loss_const']:+.4f} | {t['best']['step']} | {t['steps_done']} |")
    write_json(summary, os.path.join(EXP_DIR, "summary.json"))
    with open(os.path.join(EXP_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("stage 3 criterion:", summary["criterion"])


if __name__ == "__main__":
    main()
