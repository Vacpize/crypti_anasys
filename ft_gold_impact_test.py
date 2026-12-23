#!/usr/bin/env python3
"""
Do ready models tell from a news item where gold goes next? Nothing is trained. Forecasts are compared with
gold_delta_next, the real change of gold during the next trading day (gold_topics_news.csv).

What a model sees: ALLOWED below. What it never sees: FORBIDDEN (the answer, gold_impact, and everything that tells
the date). Both lists are checked by asserts; full prompts are saved to prompt_examples.md.

Two periods, never mixed in one number, table or line:
  test - 2026-08-18 .. 2026-11-18, all models. The six models of the first series (A_next) were trained on prices up
         to 2026-07-17 and validated up to 2026-08-17; instruction models must be released before 2026-08-18.
         Claude did not annotate these news, so of the levers only volatility_gold and inertia_gold are filled.
  past - 2016-12 .. 2021-12-08, instruction models only (they can remember these years). The first-series models are
         never run here: these prices were in their training data.
Inputs: full (text and all levers) for everybody; text (headline and description) for the instruction model on the
past; native ("headline - Publisher", the format of their training) for the first-series models.

  python3 ft_gold_impact_test.py prepare        # experiments/data/gold_impact/ (not in git) + prompt_examples.md
  bash experiments/spark_run.sh ft_gold_impact_test.py instruct [--model <id> --released YYYY-MM-DD] [--limit 200]
  bash experiments/spark_run.sh ft_gold_impact_test.py trained --run experiments/2026-11-23_news-direction/finbert/A_next
  python3 ft_gold_impact_test.py report         # predictions.csv, daily.csv, metrics.json, tables.md, plots/

Rules fixed before any forecast was seen:
  - signal: instruction models - one greedy answer, the expected change in %; first-series models - P(up) - P(down)
    for gold (not %, so no absolute error for them);
  - the forecast of a trading day is the mean over the news of that day only; signal > 0 means "rises", no thresholds;
  - all runs of a period are compared on the same days: the price moved and every run gave a sign;
  - 95 % intervals: bootstrap over whole weeks, which keeps neighbouring days together;
  - p-values of the test period are corrected for the number of runs (Holm); all runs are shown, no winner is named.
"""

import argparse
import glob
import json
import os
import re
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", os.environ.get("IMPACT_EXP", "2026-12-22_gold-impact-test"))
WORK = os.environ.get("IMPACT_WORK", os.path.join(HERE, "experiments", "data", "gold_impact"))     # not in git
INPUT = os.path.join(WORK, "input.csv")
MODEL, MODEL_RELEASED = "nvidia/Qwen3.8-27B-NVFP4", "2026-08-05"
TRAINED_VAL_END = pd.Timestamp("2026-08-17")            # last val day of the first series
H8 = pd.Timedelta("8h")
PERIODS = {"test": ("2026-08-18", "2026-11-18"), "past": ("2016-12-09", "2021-12-08")}
INSTRUCT_RUNS = [("test", "full"), ("past", "full"), ("past", "text")]
NAMES = {"finbert": "FinBERT", "modernbert-large": "ModernBERT-large", "qwen3.5-4b-base": "Qwen3.5-4B",
         "qwen3.5-9b-base": "Qwen3.5-9B", "gemma-4-e4b": "Gemma 4 E4B", "gemma-4-12b": "Gemma 4 12B",
         "qwen3.8-27b-nvfp4": "Qwen3.8-27B"}

TEXT = ["news", "description", "publisher", "topics"]
LEVERS = ["globality", "clickbait", "actors", "subjects", "sentiment", "sentiment_score", "economy_impact", "forecast",
          "surprise", "volatility_gold", "inertia_gold"]
ALLOWED = {"full": TEXT + LEVERS, "text": ["news", "description"], "native": ["news", "publisher"]}
FORBIDDEN = ["gold_delta_next", "gold_impact", "date", "published_utc", "url", "day", "period", "id"]
for _cols in ALLOWED.values():
    assert not set(_cols) & set(FORBIDDEN)

TASK = """You are an analyst of the gold market. You get one news item and estimate how the price of gold (XAU/USD, %) will change during the next trading day after the news.
"""
# scales: docstrings and prompts of annotate_news.py and add_gold_news_features.py
SCALES = """
The item has these fields ("no data" = the value is not known):
- headline, description, publisher; topics: search topics by which the news was found
- globality 0..1: how much the event concerns global change; 0 = local or niche, 0.3 = national or sector level, 0.6 = major economy or large market, 1 = world-scale shock
- clickbait 0..1: how emotional or sensational the wording is; 0 = neutral, 1 = pure clickbait
- actors: countries, organisations, companies and people that act in the news
- subjects: 1-3 topic codes, most relevant first
- sentiment and sentiment_score -1..1: whether the event itself is good (1) or bad (-1); this is not the effect on gold
- economy_impact -1..1: expected effect on the global economy and stock markets; -1 = very harmful, 0 = none, 1 = very good
- forecast -1..1: 1 = a forecast or an influential event, 0 = a report about a change that already happened, -1 = noise or nothing new; it is not the direction of the price
- surprise 0..1: how unexpected the news is for the gold market; 0 = expected or unrelated, 1 = shock; it has no direction
- volatility_gold 0..1: how strongly the gold price moved during the last 10 trading days before the news; 0 = very calm, 0.5 = typical, 1 = very turbulent
- inertia_gold -1..1: whether the gold price kept its direction during the last 10 trading days before the news; 1 = steady rise, 0 = no direction, -1 = steady fall
"""
ANSWER = """
Gold is a safe haven: war, sanctions, financial crises, high inflation, rate cuts and a weak dollar usually support it; rate hikes, a strong dollar and calm markets usually press on it. On a typical day the price changes by about 0.6 % up or down. If the news says nothing about the future gold price, answer 0.
Answer with one number only: the expected change in %, with a sign, for example -0.35, 0 or +0.2."""
SYSTEM = {"full": TASK + SCALES + ANSWER, "text": TASK + ANSWER}


# ----------------------------- INPUT ---------------------------------------


def gold_prices():
    """Gold at 08:00 UTC per trading day: gold_dxy.csv, after 2021-12-08 crypto_price_bd.csv (weekdays)."""
    a = pd.read_csv(os.path.join(HERE, "gold_dxy.csv"), parse_dates=["timestamp"]).set_index("timestamp")["gold_usd_oz"]
    b = pd.read_csv(os.path.join(HERE, "crypto_price_bd.csv"), sep=";", usecols=["time_utc", "gold_usd_oz"],
                    parse_dates=["time_utc"]).set_index("time_utc")["gold_usd_oz"]
    p = pd.concat([a[a.index < "2021-12-09"], b[(b.index >= "2021-12-09") & (b.index.dayofweek < 5)]]).dropna()
    return p[p.index - p.index.normalize() == H8].sort_index()


def market_state(stamp):
    """volatility_gold and inertia_gold before each time: formulas and the fixed 2016-2020 scale of
    add_gold_news_features.py (price_features, news_price_features)."""
    p = gold_prices()
    step = p.diff()
    vol = np.log(p).diff().rolling(10, min_periods=5).std()
    ine = step.rolling(10, min_periods=5).sum() / step.abs().rolling(10, min_periods=5).sum()
    scale = np.sort(vol[vol.index < "2020-12-09"].dropna())
    rank = pd.Series(np.searchsorted(scale, vol) / (len(scale) - 1), vol.index).clip(0, 1).where(vol.notna())
    f = pd.DataFrame({"time": p.index, "volatility_gold": rank.round(3).to_numpy(),
                      "inertia_gold": ine.clip(-1, 1).round(3).to_numpy()})
    t = stamp.where(stamp.dt.strftime("%H:%M:%S") != "07:00:00", stamp + pd.Timedelta("1h"))
    q = pd.DataFrame({"time": t.to_numpy(), "row": np.arange(len(t))}).sort_values("time", kind="stable")
    m = pd.merge_asof(q.astype({"time": "datetime64[ns]"}), f.astype({"time": "datetime64[ns]"}), on="time",
                      tolerance=pd.Timedelta("5D"))
    return m.set_index("row").sort_index()[["volatility_gold", "inertia_gold"]]


def value(v, empty="no data"):
    if pd.isna(v) or not str(v).strip():
        return empty
    return f"{v:g}" if isinstance(v, float) else ", ".join(x.strip() for x in str(v).split("|") if x.strip())


def flat(v):
    return re.sub(r"\s+", " ", str(v)).strip()


def user_prompt(row, kind):
    """row holds the ALLOWED columns only."""
    assert list(row.index) == ALLOWED[kind]
    lines = [f"headline: {flat(row['news'])}",
             f"description: {flat(row['description']) if pd.notna(row['description']) else 'no description'}"]
    if kind == "full":
        annotated = pd.notna(row["globality"])
        for c in ALLOWED["full"][2:]:
            lines.append(f"{c}: {value(row[c], 'none named' if c == 'actors' and annotated else 'no data')}")
    return "\n".join(lines)


def one_line(d, kind):
    """Input of the first-series models: they are classifiers, so the same fields without instructions."""
    if kind == "full":
        return [" ; ".join(p.split("\n")) for p in prompts(d, "full")]
    x = d[ALLOWED["native"]]
    return [f"{str(h).strip()} - {str(p).strip()}" if pd.notna(p) else str(h).strip() for h, p in zip(x["news"], x["publisher"])]


def prompts(d, kind):
    x = d[ALLOWED[kind]]                                      # the answer and the dates do not get past this line
    out = [user_prompt(r, kind) for _, r in x.iterrows()]
    names = [c for c in FORBIDDEN if "_" in c]
    assert not any(c in SYSTEM[kind] for c in names)
    fields = {ln.split(":")[0] for ln in (out[0] if out else "").split("\n")}
    assert fields <= {"headline"} | set(ALLOWED[kind]), fields
    return out


def prepare():
    n = pd.read_csv(os.path.join(HERE, "gold_topics_news.csv"), sep=";", encoding="utf-8-sig", low_memory=False)
    n = n[n["topics"].fillna("").str.strip() != "medals_imitation_coins"].copy()
    n["id"] = [zlib.crc32(u.encode()) for u in n["url"]]                # same id as in add_gold_news_features.py
    assert n["id"].is_unique
    # trading day of a news item, as in news_delta_next() of add_gold_news_features.py: a date-only stamp
    # (07:00 / 08:00) is that date, a known time counts from 08:00 UTC; a weekend belongs to Friday
    stamp, pub = pd.to_datetime(n["date"], format="mixed"), pd.to_datetime(n["published_utc"])
    date_only = stamp.dt.strftime("%H:%M:%S").isin(["07:00:00", "08:00:00"]) & pub.isna()
    day = stamp.dt.normalize().where(date_only, (pub.fillna(stamp) - H8).dt.normalize())
    n["order"] = np.where(date_only, day, pub.fillna(stamp))
    n["day"] = day - pd.to_timedelta((day.dt.dayofweek - 4).clip(lower=0), unit="D")

    state = market_state(stamp).set_axis(n.index)
    old = n["volatility_gold"].notna()
    for c in state:
        assert (state.loc[old, c] - n.loc[old, c]).abs().max() < 0.0011, f"{c}: formula differs from the file"
    new = n["day"] >= PERIODS["test"][0]
    n.loc[new, list(state)] = state[new]

    parts = []
    for name, (lo, hi) in PERIODS.items():
        d = n[(n["day"] >= lo) & (n["day"] <= hi) & n["gold_delta_next"].notna()].sort_values(["day", "order"], kind="stable")
        if name == "past":
            d = d[d["globality"].notna()]
        else:
            key = d["news"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
            print(f"{name}: repeated headlines removed: {key.duplicated().sum()}")
            d = d[~key.duplicated()]
        assert (d.groupby("day")["gold_delta_next"].nunique() == 1).all(), "news of one day have different answers"
        print(f"{name}: {len(d):,} news, {d['day'].nunique()} days, {d['day'].min():%Y-%m-%d} .. {d['day'].max():%Y-%m-%d}, "
              f"with description {d['description'].notna().mean():.0%}, volatility filled {d['volatility_gold'].notna().mean():.0%}")
        parts.append(d.assign(period=name))
    d = pd.concat(parts)
    os.makedirs(WORK, exist_ok=True)
    d[["id", "period", "day", "gold_delta_next"] + ALLOWED["full"]].to_csv(INPUT, index=False)

    # examples for a check by eye: the first news item of these kinds, chosen by fixed rules, not by the result
    past, test = d[d["period"] == "past"], d[d["period"] == "test"]
    ex = [("2016–2021, усі важелі", past[(past["forecast"] >= 0.5) & past["description"].notna()].iloc[[0]], "full"),
          ("серпень–листопад 2026, важелів розмітки немає", test[test["description"].notna()].iloc[[0]], "full"),
          ("2016–2021, лише заголовок та опис", past[(past["forecast"] >= 0.5) & past["description"].notna()].iloc[[0]], "text")]
    line = one_line(ex[1][1], "full")[0], one_line(ex[1][1], "native")[0]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "prompt_examples.md"), "w", encoding="utf-8") as f:
        f.write("# Що саме отримують моделі: 3 повні приклади\n\nФайл створює `ft_gold_impact_test.py prepare` тією самою "
                "функцією, що й справжні запити.\nДля самої моделі дат, `gold_delta_next` і `gold_impact` тут немає.\n")
        for title, row, kind in ex:
            f.write(f"\n## {title}\n\n**Системний промпт**\n\n```text\n{SYSTEM[kind]}\n```\n\n**Новина**\n\n```text\n"
                    f"{prompts(row, kind)[0]}\n```\n")
        f.write("\n## Та сама новина 2026 року для навчених моделей першої серії\n\nЦе класифікатори, тому інструкцій немає."
                f"\n\n**Повний вхід**\n\n```text\n{line[0]}\n```\n\n**Рідний формат**\n\n```text\n{line[1]}\n```\n")
    print("saved", INPUT, "and prompt_examples.md")


# ----------------------------- MODEL ---------------------------------------


def parse_number(s):
    m = re.search(r"[-+]?\d*\.?\d+", s.replace("\u2212", "-").replace(",", "."))
    v = float(m.group()) if m else np.nan
    return v if abs(v) <= 20 else np.nan


def save_run(model, kind, period, inp, d, released, extra, limit):
    """d: id, value[, answer] in the order of the input table."""
    name = f"{model}__{period}__{inp}" + ("__try" if limit else "")
    d.to_csv(os.path.join(WORK, f"run_{name}.csv"), index=False)
    with open(os.path.join(WORK, f"run_{name}.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model, "kind": kind, "period": period, "input": inp, "released": released, **extra}, f, indent=2)
    v = d["value"]
    print(f"{name}: n {len(d)}, no number {v.isna().sum()}, zero {(v == 0).mean():.1%}, up {(v > 0).mean():.1%}, "
          f"mean {v.mean():+.3f}, sd {v.std():.3f}", flush=True)


def news_of(period, limit):
    d = pd.read_csv(INPUT, parse_dates=["day"])
    d = d[d["period"] == period]
    assert d["day"].is_monotonic_increasing
    return d.head(limit) if limit else d


def predict_instruct(model, released, limit, gpu_mem):
    from vllm import LLM, SamplingParams
    assert pd.Timestamp(released) < pd.Timestamp(PERIODS["test"][0]), "the model could have seen the test days"
    llm = LLM(model=model, gpu_memory_utilization=gpu_mem, max_model_len=3072, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    for period, inp in INSTRUCT_RUNS:
        d = news_of(period, limit)
        texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM[inp]}, {"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for p in prompts(d, inp)]
        outs = llm.generate(texts, SamplingParams(max_tokens=12, temperature=0.0))
        ans = [o.outputs[0].text.strip() for o in outs]
        print("common answers:", pd.Series(ans).value_counts().head(6).to_dict())
        save_run(model.split("/")[-1].lower(), "instruct", period, inp,
                 pd.DataFrame({"id": d["id"].to_numpy(), "value": [parse_number(a) for a in ans], "answer": ans}),
                 released, {"unit": "%"}, limit)


def predict_trained(run, limit, batch):
    """First-series model, only on days after its train and val data."""
    from ft_predict import load_model, predict
    with open(os.path.join(run, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["variant"] == "A" and cfg["target"] == "next"
    assert cfg["splits"]["train"] == "< 2026-07-18" and cfg["splits"]["val"] == "2026-07-18 .. < 2026-08-18", cfg["splits"]
    d = news_of("test", limit)
    assert d["day"].min() > TRAINED_VAL_END, "test days overlap with the training data"
    model, tok, _ = load_model(run, "cuda", "auto")
    for inp in ("full", "native"):
        texts = one_line(d, inp)
        max_len = 512
        lens = np.array([len(x) for x in tok(texts)["input_ids"]])
        p = predict(model, tok, texts, max_len, batch, "cuda")[:, 2]                              # gold
        print(f"{inp}: tokens max {lens.max()}, longer than {max_len}: {(lens > max_len).sum()}")
        save_run(os.path.basename(os.path.dirname(os.path.normpath(run))), "trained", "test", inp,
                 pd.DataFrame({"id": d["id"].to_numpy(), "value": (p[:, 2] - p[:, 0]).round(6), "p_down": p[:, 0].round(5),
                               "p_flat": p[:, 1].round(5), "p_up": p[:, 2].round(5)}),
                 cfg["released"], {"unit": "P(up) - P(down)", "tokens_max": int(lens.max()),
                                   "truncated": int((lens > max_len).sum())}, limit)


# ----------------------------- METRICS -------------------------------------


def boot(fn, arrays, days, n=4000, seed=42):
    """95 % interval of fn(*arrays); resamples whole weeks, the order of days inside a week is kept."""
    days = pd.DatetimeIndex(days)
    code = pd.factorize(days - pd.to_timedelta(days.dayofweek, unit="D"))[0]
    parts = np.split(np.argsort(code, kind="stable"), np.cumsum(np.bincount(code))[:-1])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = np.concatenate([parts[k] for k in rng.integers(0, len(parts), len(parts))])
        vals.append(fn(*[a[i] for a in arrays]))
    return [round(float(x), 4) for x in np.nanpercentile(vals, [2.5, 97.5])]


def rho(x, y):
    from scipy.stats import rankdata
    a, b = rankdata(x), rankdata(y)
    return float(np.corrcoef(a, b)[0, 1]) if len(x) > 2 and a.std() and b.std() else float("nan")


def acc(up, fc):
    return float((up == fc).mean())


def balanced(up, fc):
    return float((fc[up].mean() + (~fc[~up]).mean()) / 2) if up.any() and (~up).any() else float("nan")


def mae_gain(s, r):
    """Mean absolute error of the forecast minus that of the forecast 0; below 0 = the model is better."""
    return float((np.abs(s - r) - np.abs(r)).mean())


def time_group(day, period):
    day = pd.DatetimeIndex(day)
    return np.asarray(day.strftime("%Y-%m")) if period == "test" else \
        np.where(day.year <= 2017, "2016–2017", day.year.astype(str))


def day_table(d):
    assert (d.groupby("day")["gold_delta_next"].nunique() == 1).all()
    return d.groupby("day").agg(forecast=("value", "mean"), move=("gold_delta_next", "first"), n_news=("id", "size"))


def evaluate(d, g, common, meta):
    """d: news of one run, g: its day table, common: the days on which all runs of the period are compared."""
    from scipy.stats import binomtest
    x = g.loc[common]
    s, r = x["forecast"].to_numpy(), x["move"].to_numpy()
    up, fc = r > 0, s > 0
    k = int((up == fc).sum())
    res = {**meta, "news": len(d), "news_without_number": int(d["value"].isna().sum()),
           "news_zero_forecast": int((d["value"] == 0).sum()), "days_all": len(g),
           "days_without_sign": int((g["forecast"].isna() | (g["forecast"] == 0)).sum()), "days": len(x), "correct": k,
           "accuracy": round(k / len(x), 4), "accuracy_ci95": boot(acc, (up, fc), x.index),
           "p_better_than_half": round(float(binomtest(k, len(x), 0.5, alternative="greater").pvalue), 5),
           "share_forecast_up": round(float(fc.mean()), 4),
           "balanced": round(balanced(up, fc), 4), "balanced_ci95": boot(balanced, (up, fc), x.index),
           "spearman": round(rho(s, r), 4), "spearman_ci95": boot(rho, (s, r), x.index), "by_time": {}}
    if meta["unit"] == "%":
        res.update(mae=round(float(np.abs(s - r).mean()), 4), mae_of_zero=round(float(np.abs(r).mean()), 4),
                   mae_difference=round(mae_gain(s, r), 4), mae_difference_ci95=boot(mae_gain, (s, r), x.index))
    grp = time_group(x.index, meta["period"])
    for t in dict.fromkeys(grp):
        m = grp == t
        res["by_time"][t] = {"days": int(m.sum()), "accuracy": round(acc(up[m], fc[m]), 4),
                             "accuracy_ci95": boot(acc, (up[m], fc[m]), x.index[m], n=2000)}
    w = d[d["value"].notna() & (d["value"] != 0) & (d["gold_delta_next"] != 0)]
    a, b = (w["gold_delta_next"] > 0).to_numpy(), (w["value"] > 0).to_numpy()
    res["news_level"] = {"n": len(w), "accuracy": round(acc(a, b), 4), "always_up": round(float(a.mean()), 4),
                         "accuracy_ci95": boot(acc, (a, b), w["day"], n=1000)}
    return res


def holm(p):
    """Holm correction: {name: p} -> {name: corrected p}."""
    out, worst = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda t: t[1])):
        worst = max(worst, min(1.0, v * (len(p) - i)))
        out[k] = round(worst, 4)
    return out


# ----------------------------- PLOTS ---------------------------------------

COLORS = {"finbert": "#457b9d", "modernbert-large": "#2a9d8f", "qwen3.5-4b-base": "#e9a13b", "qwen3.5-9b-base": "#8d3b72",
          "gemma-4-e4b": "#6c8f3c", "gemma-4-12b": "#5b5f97", "qwen3.8-27b-nvfp4": "#e76f51"}
SPARE = ["#264653", "#b56576", "#7f5539", "#3a86ff"]
INPUT_UA = {"full": "повний вхід", "native": "рідний формат", "text": "лише заголовок та опис"}
PAST_NOTE = "2016-12 … 2021-12. Увага: модель вийшла 2026-08-05 і може пам'ятати ці роки"


def title_of(k):
    return NAMES.get(k[0], k[0])


def color_of(k):
    return COLORS.get(k[0]) or SPARE[sum(map(ord, k[0])) % len(SPARE)]


def make_plots(period, days, res, common, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    keys, first = list(res), next(iter(days.values()))
    move = first.loc[common, "move"]
    up = float((move > 0).mean())
    red = {"color": "#a4161a"} if period == "past" else {}

    def save(fig, name):
        fig.savefig(os.path.join(out, name), dpi=130)
        plt.close(fig)

    def err(v, ci):
        return [[max(0, v - ci[0]) * 100], [max(0, ci[1] - v) * 100]]

    def bars(ax):
        models = list(dict.fromkeys(k[0] for k in keys))
        pos = []
        for i, m in enumerate(models):
            mine = [k for k in keys if k[0] == m]
            for j, k in enumerate(mine):
                x, v = i + (j - (len(mine) - 1) / 2) * 0.42, res[k]
                pos.append((x, k))
                ax.bar(x, v["accuracy"] * 100, width=0.4, color=color_of(k), alpha=1 if k[1] == "full" else 0.5,
                       hatch=None if k[1] == "full" else "//", edgecolor="white")
                ax.errorbar(x, v["accuracy"] * 100, err(v["accuracy"], v["accuracy_ci95"]), color="black", capsize=4, lw=1.2)
                ax.text(x, 2, f"{v['accuracy']:.0%}\n{v['correct']}/{v['days']}", ha="center", fontsize=8, fontweight="bold",
                        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})
        ax.axhline(50, color="black", ls=":", lw=1.3, label="50 %: вгадування навмання")
        ax.axhline(up * 100, color="#d62828", ls="--", lw=1.8, label=f"правило «завжди зросте»: {up:.0%}")
        ax.set_ylim(0, 100)
        ax.set_ylabel("днів із правильним напрямом, %")
        return models, pos

    if period == "test":
        from matplotlib.patches import Patch
        fig, ax = plt.subplots(figsize=(13, 6.2), layout="constrained")
        models, _ = bars(ax)
        ax.set_xticks(range(len(models)), [title_of((m,)) + ("\n(без навчання)" if res[[k for k in keys if k[0] == m][0]]["kind"]
                                                             == "instruct" else "") for m in models])
        h, _ = ax.get_legend_handles_labels()
        ax.legend(handles=h + [Patch(facecolor="#6c757d", label="повний вхід: текст + стан ринку (розмітки за ці дні немає)"),
                               Patch(facecolor="#6c757d", alpha=0.5, hatch="//", edgecolor="white",
                                     label="рідний формат навчених моделей: «заголовок - видання»")], fontsize=9, loc="upper right")
        ax.set_title(f"Чи вгадують моделі напрям золота на наступний торговий день\n2026-08-18 … 2026-11-18, {len(common)} днів, "
                     f"яких моделі не бачили; риски — 95 % інтервал")
        save(fig, "accuracy_2026.png")

        times = list(res[keys[0]]["by_time"])
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True, layout="constrained")
        grp = time_group(common, period)
        for ax, inputs, name in ((axes[0], ("full",), "Повний вхід"), (axes[1], ("native",), "Рідний формат навчених моделей")):
            mine = [k for k in keys if k[1] in inputs]
            for i, k in enumerate(mine):
                for j, t in enumerate(times):
                    b = res[k]["by_time"][t]
                    ax.errorbar(j + (i - (len(mine) - 1) / 2) * 0.11, b["accuracy"] * 100, err(b["accuracy"], b["accuracy_ci95"]),
                                color=color_of(k), marker="o", ms=6, lw=1, label=title_of(k) if j == 0 else None)
            for j, t in enumerate(times):
                ax.plot([j - 0.42, j + 0.42], [float((move[grp == t] > 0).mean()) * 100] * 2, color="#d62828", ls="--",
                        label="«завжди зросте»" if j == 0 else None)
            ax.axhline(50, color="black", ls=":", lw=1)
            ax.set_xticks(range(len(times)), [f"{t}\n({res[keys[0]]['by_time'][t]['days']} днів)" for t in times])
            ax.set_ylim(0, 103)
            ax.set_title(name)
        axes[0].set_ylabel("днів із правильним напрямом, %")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=8, fontsize=9)
        fig.suptitle("Точність по місяцях (риски — 95 % інтервал; днів у місяці мало, тому розкид великий)")
        save(fig, "accuracy_by_month_2026.png")

        rows = [k for k in keys if k[1] == "full"]
        fig, axes = plt.subplots(len(rows), 2, figsize=(17, 2.5 * len(rows) + 0.8), sharex=True, squeeze=False, layout="constrained")
        for i, k in enumerate(rows):
            for j, inp in enumerate(("full", "native")):
                ax, q = axes[i, j], (k[0], inp)
                if q not in res:
                    ax.axis("off")
                    continue
                g = days[q]
                assert g.index.is_monotonic_increasing
                ax.bar(g.index, g["move"], width=0.8, color=np.where(g["move"] >= 0, "#2a9d8f", "#e76f51"), alpha=0.45)
                ax.axhline(0, color="black", lw=0.6)
                ax.set_ylabel("золото, %", fontsize=8)
                a = float(g["move"].abs().max()) * 1.08
                ax.set_ylim(-a, a)
                ax2 = ax.twinx()
                ax2.plot(g.index, g["forecast"], color="#1d3557", lw=1.5, marker=".", ms=4)
                b = max(float(g["forecast"].abs().max()) * 1.15, 1e-3)
                ax2.set_ylim(-b, b)
                ax2.set_ylabel("прогноз, %" if res[q]["unit"] == "%" else "P(зросте) − P(впаде)", fontsize=8, color="#1d3557")
                ax.set_title(f"{title_of(q)}, {INPUT_UA[inp]}: ρ = {res[q]['spearman']:+.2f}, точність {res[q]['accuracy']:.0%}", fontsize=10)
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
        for ax in axes.flat:
            ax.tick_params(labelbottom=True)
        fig.suptitle("Прогноз моделі (лінія) і реальна зміна золота на наступний торговий день (стовпчики), день за днем")
        save(fig, "forecast_by_day_2026.png")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True, layout="constrained", width_ratios=[1, 1.5])
    _, pos = bars(axes[0])
    axes[0].set_xticks([x for x, _ in pos], [f"{title_of(k)}\n{'текст + усі важелі' if k[1] == 'full' else INPUT_UA[k[1]]}" for _, k in pos],
                       fontsize=9, rotation=0 if len(pos) < 4 else 30)
    axes[0].legend(fontsize=8, loc="upper right")
    times, grp = list(res[keys[0]]["by_time"]), time_group(common, period)
    for i, k in enumerate(keys):
        for j, t in enumerate(times):
            b = res[k]["by_time"][t]
            axes[1].errorbar(j + (i - (len(keys) - 1) / 2) * 0.2, b["accuracy"] * 100, err(b["accuracy"], b["accuracy_ci95"]),
                             color=color_of(k), alpha=1 if k[1] == "full" else 0.5, marker="o" if k[1] == "full" else "s", ms=8, capsize=3,
                             label=f"{title_of(k)}, {'усі важелі' if k[1] == 'full' else INPUT_UA[k[1]]}" if j == 0 else None)
    for j, t in enumerate(times):
        axes[1].plot([j - 0.4, j + 0.4], [float((move[grp == t] > 0).mean()) * 100] * 2, color="#d62828", ls="--",
                     label="«завжди зросте»" if j == 0 else None)
    axes[1].axhline(50, color="black", ls=":", lw=1)
    axes[1].set_xticks(range(len(times)), [f"{t}\n({res[keys[0]]['by_time'][t]['days']} днів)" for t in times])
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Моделі без навчання: точність напряму золота на наступний торговий день\n" + PAST_NOTE, **red)
    save(fig, "accuracy_2016-2021.png")

    fig, axes = plt.subplots(1, len(keys), figsize=(6.5 * len(keys), 5.6), squeeze=False, layout="constrained")
    for ax, k in zip(axes[0], keys):
        g = days[k].dropna(subset=["forecast"])
        ax.scatter(g["forecast"], g["move"], s=10, color=color_of(k), alpha=0.35, label="торговий день")
        q = g.groupby(pd.qcut(g["forecast"].rank(method="first"), 5, labels=False)).agg(
            s=("forecast", "mean"), m=("move", "mean"), sd=("move", "std"), n=("move", "size"))
        ax.errorbar(q["s"], q["m"], 1.96 * q["sd"] / np.sqrt(q["n"]), color="black", marker="s", ms=6, capsize=3, lw=1.5,
                    label="середнє по п'ятих частинах днів (95 %)")
        ax.axhline(0, color="black", lw=0.6)
        ax.axvline(0, color="black", lw=0.6, ls=":")
        ax.set_xlabel("прогноз моделі, % (середній за новинами дня)")
        ax.set_ylabel("реальний рух gold_delta_next, %")
        c = res[k]["spearman_ci95"]
        ax.set_title(f"{title_of(k)}, {'текст + усі важелі' if k[1] == 'full' else INPUT_UA[k[1]]}\n"
                     f"кореляція Спірмена {res[k]['spearman']:+.2f} [{c[0]:+.2f}; {c[1]:+.2f}]", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Прогноз проти реального руху золота. " + PAST_NOTE, **red)
    save(fig, "forecast_vs_move_2016-2021.png")


# ----------------------------- REPORT --------------------------------------


def pct(x):
    return f"{x * 100:.1f}"


def signed(x):
    return f"{x:+.3f}"


def tables(period, res, base_rate):
    def ci(m, k, f):
        return f"[{f(m[k + '_ci95'][0])}; {f(m[k + '_ci95'][1])}]"

    def name(k):
        return f"{title_of(k)}, {'текст + усі важелі' if period == 'past' and k[1] == 'full' else INPUT_UA[k[1]]}"
    n = next(iter(res.values()))["days"]
    md = [f"Днів: {n}. Правило «завжди зросте» — {pct(base_rate)} %, «завжди впаде» — {pct(1 - base_rate)} %.", "",
          "| Модель, вхід | Правильних днів | Точність, % [95 %] | p | p з поправкою | Збалансована, % [95 %] | Прогнозів «зросте», % | Спірмен [95 %] |",
          "|---|---|---|---|---|---|---|---|"]
    for k, m in res.items():
        md.append(f"| {name(k)} | {m['correct']}/{m['days']} | {pct(m['accuracy'])} {ci(m, 'accuracy', pct)} | "
                  f"{m['p_better_than_half']:.3f} | {m['p_holm']:.3f} | {pct(m['balanced'])} {ci(m, 'balanced', pct)} | "
                  f"{pct(m['share_forecast_up'])} | {m['spearman']:+.3f} {ci(m, 'spearman', signed)} |")
    times = list(next(iter(res.values()))["by_time"])
    md += ["", "| Точність, % | " + " | ".join(f"{t} ({next(iter(res.values()))['by_time'][t]['days']} днів)" for t in times) + " |",
           "|" + "---|" * (len(times) + 1)]
    for k, m in res.items():
        md.append(f"| {name(k)} | " + " | ".join(pct(m["by_time"][t]["accuracy"]) for t in times) + " |")
    md += ["", "| Модель, вхід | Новин | Без числа | Прогноз 0 | Днів без знаку | Рівень новин: точність, % [95 %] («завжди зросте») |", "|---|---|---|---|---|---|"]
    for k, m in res.items():
        w = m["news_level"]
        md.append(f"| {name(k)} | {m['news']} | {m['news_without_number']} | {m['news_zero_forecast']} | {m['days_without_sign']} | "
                  f"{pct(w['accuracy'])} {ci(w, 'accuracy', pct)} ({pct(w['always_up'])}) |")
    err = {k: m for k, m in res.items() if "mae" in m}
    if err:
        md += ["", "| Модель, вхід | Середня похибка, в. п. | Похибка прогнозу «0» | Різниця [95 %], менше 0 — модель краща |", "|---|---|---|---|"]
        for k, m in err.items():
            md.append(f"| {name(k)} | {m['mae']:.3f} | {m['mae_of_zero']:.3f} | {signed(m['mae_difference'])} {ci(m, 'mae_difference', signed)} |")
    return md


def report():
    base = pd.read_csv(INPUT, parse_dates=["day"])
    order = list(NAMES)
    metas = []
    for f in glob.glob(os.path.join(WORK, "run_*.json")):
        if not f.endswith("__try.json"):
            with open(f, encoding="utf-8") as h:
                metas.append((json.load(h), f.replace(".json", ".csv")))
    metas.sort(key=lambda t: (order.index(t[0]["model"]) if t[0]["model"] in order else 99, t[0]["model"], t[0]["input"]))
    plots = os.path.join(OUT, "plots")
    os.makedirs(plots, exist_ok=True)
    result, md, news, daily = {}, [], [], []
    head = {"test": "2026-08-18 … 2026-11-18: дні, яких моделі не бачили", "past": "2016-12 … 2021-12-08: лише моделі без навчання, можлива пам'ять моделі"}
    for period in PERIODS:
        want = base[base["period"] == period]
        tabs, days, meta = {}, {}, {}
        for m, path in metas:
            if m["period"] != period:
                continue
            assert m["kind"] == "instruct" or (period == "test" and want["day"].min() > TRAINED_VAL_END), "trained model on seen days"
            f = pd.read_csv(path)
            assert len(f) == len(want) and set(f["id"]) == set(want["id"]), f"{path}: other news than in the input"
            k = (m["model"], m["input"])
            tabs[k] = want[["id", "day", "gold_delta_next"]].merge(f[["id", "value"]], on="id", validate="one_to_one")
            days[k], meta[k] = day_table(tabs[k]), m
        if not tabs:
            continue
        sign = pd.concat([g["forecast"].notna() & (g["forecast"] != 0) & (g["move"] != 0) for g in days.values()], axis=1).all(axis=1)
        common = sign.index[sign]
        assert common.is_monotonic_increasing
        res = {k: evaluate(tabs[k], days[k], common, meta[k]) for k in tabs}
        for k, p in holm({k: v["p_better_than_half"] for k, v in res.items()}).items():
            res[k]["p_holm"] = p
        up = float((next(iter(days.values())).loc[common, "move"] > 0).mean())
        md += [f"### {head[period]}", ""] + tables(period, res, up)
        out = {"days_compared": len(common), "always_up": round(up, 4), "runs": {"/".join(k): v for k, v in res.items()}}
        q = MODEL.split("/")[-1].lower()
        if (q, "text") in res:
            a, b = (days[(q, i)].loc[common] for i in ("full", "text"))
            y, r = (a["move"] > 0).to_numpy(), a["move"].to_numpy()
            sa, sb = a["forecast"].to_numpy(), b["forecast"].to_numpy()

            def d_acc(u, s, t):
                return acc(u, s > 0) - acc(u, t > 0)

            def d_rho(s, t, v):
                return rho(s, v) - rho(t, v)
            c = out["levers_minus_text_only"] = {
                "accuracy": round(d_acc(y, sa, sb), 4), "accuracy_ci95": boot(d_acc, (y, sa, sb), common),
                "spearman": round(d_rho(sa, sb, r), 4), "spearman_ci95": boot(d_rho, (sa, sb, r), common)}
            md += ["", f"Чи додають щось важелі ({title_of((q,))}): різниця точності {c['accuracy'] * 100:+.1f} в. п. "
                   f"[{c['accuracy_ci95'][0] * 100:+.1f}; {c['accuracy_ci95'][1] * 100:+.1f}], різниця кореляції {signed(c['spearman'])} "
                   f"[{signed(c['spearman_ci95'][0])}; {signed(c['spearman_ci95'][1])}]."]
        md.append("")
        result[period] = out
        make_plots(period, days, res, common, plots)
        for k in tabs:
            news.append(tabs[k].assign(period=period, model=k[0], input=k[1]))
            daily.append(days[k].reset_index().assign(period=period, model=k[0], input=k[1]))
    cols = ["period", "model", "input", "day", "id", "value", "gold_delta_next"]
    pd.concat(news)[cols].round(5).to_csv(os.path.join(OUT, "predictions.csv"), index=False)
    pd.concat(daily).round(5).to_csv(os.path.join(OUT, "daily.csv"), index=False)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as h:
        json.dump({"answer": "gold_delta_next: change of gold during the next trading day, %", "period_dates": PERIODS,
                   "input_columns": ALLOWED, "never_given": FORBIDDEN, "periods": result}, h, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8") as h:
        h.write("\n".join(md).strip() + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "instruct", "trained", "report"])
    ap.add_argument("--model", default=MODEL, help="instruct: Hugging Face id of a model that is already on the computer")
    ap.add_argument("--released", default=MODEL_RELEASED, help="instruct: release date of that model")
    ap.add_argument("--run", help="trained: folder of a finished first-series run (A_next)")
    ap.add_argument("--limit", type=int, help="only the first N news (quick check, saved with __try)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gpu-mem", type=float, default=0.6)
    a = ap.parse_args()
    if a.step == "prepare":
        prepare()
    elif a.step == "instruct":
        if a.model != MODEL and a.released == MODEL_RELEASED:
            ap.error("--released is needed for another model")
        predict_instruct(a.model, a.released, a.limit, a.gpu_mem)
    elif a.step == "trained":
        predict_trained(a.run, a.limit, a.batch)
    else:
        report()


if __name__ == "__main__":
    main()
