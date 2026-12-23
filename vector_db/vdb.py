#!/usr/bin/env python3
"""
Vector database of the news (Postgres + pgvector). Runs inside the `tool` container, see README.md:

  docker compose -f vector_db/compose.yml run --rm tool load
  docker compose -f vector_db/compose.yml run --rm tool search "ФРС підвищила ставку" --from 2022-01-01
  docker compose -f vector_db/compose.yml run --rm tool confidence --sql "globality * (1 - clickbait)"

load can be repeated: it updates changed rows, computes embeddings only for new or changed texts and
keeps the values of `confidence`.
"""

import argparse
import os
import time
import zlib

import pandas as pd
import psycopg

DATA = "/data"
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "intfloat/multilingual-e5-small"      # 384 numbers, understands Ukrainian and English
DIM = 384
ASSETS = ["btc", "eth", "usdt", "gold", "dxy"]
WINDOWS = {"3m": "3 months", "1m": "1 month", "1w": "7 days", "3d": "3 days", "1d": "1 day"}
GOLD_SWITCH = pd.Timestamp("2021-12-09")      # gold_dxy.csv before this date, crypto_price_bd.csv from it (CLAUDE.md)
CANDLE = pd.Timedelta("30min")                # crypto_price_bd.csv: stamp = candle OPEN, price = its CLOSE

NEWS_COLS = ["id", "source", "date", "published_utc", "date_only", "market_time", "title", "description", "url",
             "publisher", "topics", "confidence", "globality", "clickbait", "actors", "subjects", "sentiment",
             "sentiment_score", "economy_impact", "gold_impact", "gold_impact_weighted", "forecast", "surprise",
             "inertia_btc", "inertia_eth", "inertia_gold", "volatility_btc", "volatility_btc_7d", "volatility_eth",
             "volatility_eth_7d", "volatility_gold", "volatility_gold_7d", "inertia_gold_10d", "volatility_gold_rank"]


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"])


def read(name, sep=";", **kw):
    return pd.read_csv(os.path.join(DATA, name), sep=sep, encoding="utf-8-sig", low_memory=False, **kw)


def text_list(s):
    return s.map(lambda v: [x.strip() for x in v.split("|") if x.strip()] if isinstance(v, str) else None)


def load_news_files():
    m = pd.concat([read(f"news_bd{i}_annotated.csv", index_col=0) for i in (1, 2)])
    m = m.rename(columns={"news": "title", "link": "url", "topic": "topics"})
    m["id"], m["source"] = "market-" + m.index.astype(str), "market"

    g = read("gold_topics_news.csv").rename(columns={
        "news": "title", "gold_impact": "gold_impact_weighted", "inertia_gold": "inertia_gold_10d",
        "volatility_gold": "volatility_gold_rank"})
    g["id"] = g["url"].map(lambda u: f"gold-{zlib.crc32(u.encode())}")      # same number as in add_gold_news_features.py
    g["source"] = "gold"

    d = pd.concat([m, g], ignore_index=True)
    assert d["id"].is_unique
    d["date"] = pd.to_datetime(d["date"], format="mixed")
    d["published_utc"] = pd.to_datetime(d["published_utc"])
    # midnight in California = the source gave only a date, no time
    local = d["date"].dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles")
    d["date_only"] = (local == local.dt.normalize()) & d["published_utc"].isna()
    d["market_time"] = d["published_utc"].fillna(d["date"]).mask(
        d["date_only"], d["date"].dt.normalize() + pd.Timedelta("8h"))      # 07:00 (summer) and 08:00 (winter) alike
    for c in ("topics", "actors", "subjects"):
        d[c] = text_list(d[c])
    return d


def load_price_files():
    c = read("crypto_price_bd.csv", parse_dates=["time_utc"])
    parts = []
    for asset, col in (("btc", "btc_usd"), ("eth", "eth_usd"), ("usdt", "usdt_usd"), ("gold", "gold_usd_oz")):
        p = pd.DataFrame({"asset": asset, "source": "crypto_price_bd.csv", "time": c["time_utc"],
                          "known_at": c["time_utc"] + CANDLE, "price": c[col], "for_trends": True})
        if asset == "gold":     # before the switch: daily close stamped 00:00 of the same day; weekends: not the gold market
            p["for_trends"] = (p["time"] >= GOLD_SWITCH) & (p["time"].dt.dayofweek < 5)
        parts.append(p)
    g = read("gold_dxy.csv", sep=",", parse_dates=["timestamp"])
    for asset, col in (("gold", "gold_usd_oz"), ("dxy", "usd_index")):
        parts.append(pd.DataFrame({"asset": asset, "source": "gold_dxy.csv", "time": g["timestamp"],
                                   "known_at": g["timestamp"], "price": g[col],
                                   "for_trends": g["timestamp"] < GOLD_SWITCH}))
    return pd.concat(parts).dropna(subset=["price"])


def copy_rows(cur, table, df):
    """Bulk insert; empty values become NULL."""
    cols = {c: df[c].astype(object).where(df[c].notna(), None).tolist() for c in df.columns}
    with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for row in zip(*cols.values()):
            cp.write_row(row)


def replace_table(cur, table, df):
    cur.execute(f"TRUNCATE {table}")
    copy_rows(cur, table, df)


def upsert_news(cur, news):
    cur.execute("CREATE TEMP TABLE new_news (LIKE news INCLUDING DEFAULTS) ON COMMIT DROP")
    copy_rows(cur, "new_news", news[NEWS_COLS])
    cur.execute("ANALYZE new_news")
    sets = ", ".join(f"{c} = excluded.{c}" for c in NEWS_COLS if c not in ("id", "confidence"))
    cur.execute(f"""
        INSERT INTO news ({', '.join(NEWS_COLS)}) SELECT {', '.join(NEWS_COLS)} FROM new_news
        ON CONFLICT (id) DO UPDATE SET {sets}, embedding = CASE
            WHEN (news.title, news.description) IS NOT DISTINCT FROM (excluded.title, excluded.description)
            THEN news.embedding END""")
    cur.execute("DELETE FROM news WHERE NOT EXISTS (SELECT 1 FROM new_news x WHERE x.id = news.id)")
    if cur.rowcount:
        print(f"removed {cur.rowcount:,} news that are no longer in the files")


def build_market(cur):
    """market: prices and trends for every distinct market_time; news_full: everything about a news item in one row."""
    cols, names = [], []
    for a in ASSETS:
        cols.append(f"(price_at('{a}', t.market_time)).price AS price_{a}")
        names.append(f"price_{a}")
        for w, interval in WINDOWS.items():
            cols.append(f"trend('{a}', t.market_time, '{interval}') AS trend_{a}_{w}")
            names.append(f"trend_{a}_{w}")
    cur.execute("DROP VIEW IF EXISTS news_full")
    cur.execute("DROP TABLE IF EXISTS market")
    cur.execute(f"CREATE TABLE market AS SELECT t.market_time, {', '.join(cols)} "
                "FROM (SELECT DISTINCT market_time FROM news) t")
    cur.execute("ALTER TABLE market ADD PRIMARY KEY (market_time)")
    cur.execute(f"CREATE VIEW news_full AS SELECT {', '.join('n.' + c for c in NEWS_COLS)}, "
                f"{', '.join('m.' + c for c in names)} FROM news n JOIN market m USING (market_time)")


def embedder():
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType
    TextEmbedding.add_custom_model(model=MODEL, pooling=PoolingType.MEAN, normalization=True,
                                   sources=ModelSource(hf=MODEL), dim=DIM, model_file="onnx/model.onnx")
    return TextEmbedding(MODEL, cache_dir="/models")


def vec(e):
    return "[" + ",".join(f"{x:.6f}" for x in e) + "]"


def embed_missing(conn, chunk=2048):
    rows = conn.execute("SELECT id, concat_ws('. ', title, nullif(description, '')) FROM news "
                        "WHERE embedding IS NULL").fetchall()
    if not rows:
        print("embeddings: nothing new")
        return
    by_text = {}
    for i, t in rows:
        by_text.setdefault(t, []).append(i)
    texts = sorted(by_text, key=len)              # similar lengths together: less padding, faster
    print(f"embeddings: {len(rows):,} news, {len(texts):,} different texts")
    model, start = embedder(), time.time()
    for k in range(0, len(texts), chunk):         # saved chunk by chunk: an interrupted load continues from here
        part = texts[k:k + chunk]
        embs = model.embed(["passage: " + t for t in part], batch_size=64)
        data = [(i, vec(e)) for t, e in zip(part, embs) for i in by_text[t]]
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("CREATE TEMP TABLE e (id text, v vector) ON COMMIT DROP")
            with cur.copy("COPY e FROM STDIN") as cp:
                for r in data:
                    cp.write_row(r)
            cur.execute("UPDATE news n SET embedding = e.v FROM e WHERE n.id = e.id")
        print(f"  {k + len(part):,}/{len(texts):,}  {time.time() - start:.0f} s")


def cmd_load(args):
    news = load_news_files()
    with connect() as conn, conn.cursor() as cur:
        with open(os.path.join(HERE, "schema.sql"), encoding="utf-8") as f:
            cur.execute(f.read())
        upsert_news(cur, news)
        replace_table(cur, "news_future", news.loc[news["gold_delta_next"].notna(), ["id", "gold_delta_next"]]
                      .rename(columns={"id": "news_id"}))
        replace_table(cur, "prices", load_price_files())
        replace_table(cur, "macro_events", read("macro_events.csv", sep=","))
        replace_table(cur, "us_yields", read("us_yields.csv", sep=","))
        cur.execute("ANALYZE news; ANALYZE prices")
        print("tables loaded, computing trends")
        build_market(cur)
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        embed_missing(conn)
        conn.execute("VACUUM ANALYZE")
        for t in ("news", "news_future", "prices", "market", "macro_events", "us_yields"):
            print(f"{t}: {conn.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:,} rows")


def confidence_stats(cur, label):
    cur.execute("SELECT source, count(*), count(confidence), min(confidence), avg(confidence), max(confidence) "
                "FROM news GROUP BY 1 ORDER BY 1")
    for src, n, filled, lo, mean, hi in cur.fetchall():
        rng = f"min {lo:.3f}, mean {mean:.3f}, max {hi:.3f}" if filled else "empty"
        print(f"{label} {src}: {filled:,} of {n:,} filled, {rng}")


def cmd_confidence(args):
    with connect() as conn, conn.cursor() as cur:
        confidence_stats(cur, "before")
        if args.sql:
            where = f"WHERE {args.where}" if args.where else ""
            cur.execute(f"UPDATE news n SET confidence = v.c FROM (SELECT id, ({args.sql})::real AS c "
                        f"FROM news_full {where}) v WHERE n.id = v.id")
        else:
            df = pd.read_csv(os.path.join(DATA, args.csv), sep=None, engine="python", encoding="utf-8-sig")
            cur.execute("CREATE TEMP TABLE c (id text PRIMARY KEY, confidence real) ON COMMIT DROP")
            copy_rows(cur, "c", df[["id", "confidence"]])
            cur.execute("UPDATE news n SET confidence = c.confidence FROM c WHERE n.id = c.id")
            if cur.rowcount != len(df):
                raise SystemExit(f"{len(df) - cur.rowcount:,} ids from the file are not in the database, nothing changed")
        print(f"updated {cur.rowcount:,} news")
        confidence_stats(cur, "after ")
        if args.dry_run:
            conn.rollback()
            print("dry run: nothing saved")


def cmd_search(args):
    q = vec(next(iter(embedder().embed(["query: " + args.query]))))
    cond, params = ["true"], {"q": q, "n": args.limit * 5}
    for value, name, sql in ((args.start, "a", "market_time >= %(a)s"), (args.end, "b", "market_time < %(b)s"),
                             (args.source, "s", "source = %(s)s")):
        if value:
            cond.append(sql)
            params[name] = value
    if args.where:
        cond.append(f"({args.where.replace('%', '%%')})")
    trends = [f"trend_{a}_{w}" for a in ("btc", "gold") for w in WINDOWS]
    with connect() as conn:
        start = time.time()
        rows = conn.execute(f"""
            SELECT 1 - (n.embedding <=> %(q)s::vector) AS similarity, f.market_time, f.title, f.confidence,
                   f.price_btc, f.price_gold, {', '.join('f.' + t for t in trends)}
            FROM (SELECT * FROM news_full WHERE {' AND '.join(cond)}) f JOIN news n USING (id)
            WHERE n.embedding IS NOT NULL
            ORDER BY n.embedding <=> %(q)s::vector LIMIT %(n)s""", params).fetchall()
        took = time.time() - start
    seen = set()
    for sim, when, title, conf, btc, gold, *tr in rows:
        if title in seen or len(seen) == args.limit:      # the same headline can be in the files several times
            continue
        seen.add(title)
        print(f"{sim:.3f}  {when:%Y-%m-%d %H:%M}  {title}")
        for name, price, t in (("BTC", btc, tr[:len(WINDOWS)]), ("gold", gold, tr[len(WINDOWS):])):
            if price is not None:
                changes = "  ".join(f"{w} {'-' if v is None else f'{v:+.1f}%'}" for w, v in zip(WINDOWS, t))
                print(f"       {name} {price:,.2f}   {changes}")
        print(f"       confidence {conf}")
    print(f"\n{len(seen)} results, query took {took:.2f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load").set_defaults(run=cmd_load)

    c = sub.add_parser("confidence", help="recalculate confidence")
    how = c.add_mutually_exclusive_group(required=True)
    how.add_argument("--sql", help="formula over the columns of news_full, e.g. 'globality * (1 - clickbait)'")
    how.add_argument("--csv", help="file with columns id, confidence; path from the project folder")
    c.add_argument("--where", help="with --sql: change only these news, e.g. \"source = 'gold'\"")
    c.add_argument("--dry-run", action="store_true", help="show the result, do not save")
    c.set_defaults(run=cmd_confidence)

    s = sub.add_parser("search", help="news closest in meaning to a text")
    s.add_argument("query")
    s.add_argument("--from", dest="start", help="YYYY-MM-DD")
    s.add_argument("--to", dest="end", help="YYYY-MM-DD, not included")
    s.add_argument("--source", choices=["market", "gold"])
    s.add_argument("--where", help="any condition on the columns of news_full, e.g. 'trend_btc_1w > 5'")
    s.add_argument("--limit", type=int, default=10)
    s.set_defaults(run=cmd_search)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
