-- Таблиці бази. Увесь час — UTC. Виконується при кожному `load`, наявних даних не стирає.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS news (
    id              text PRIMARY KEY,        -- market-<номер рядка> або gold-<crc32 від url>
    source          text NOT NULL,           -- market = news_bd1/2_annotated.csv, gold = gold_topics_news.csv
    date            timestamp NOT NULL,      -- дата з файлу
    published_utc   timestamp,               -- точний час публікації, якщо його знайдено (лише gold)
    date_only       boolean NOT NULL,        -- true: відомий лише день, час у date умовний
    market_time     timestamp NOT NULL,      -- момент, на який беруться ціни й тренди (див. README)
    title           text NOT NULL,
    description     text,
    url             text NOT NULL,
    publisher       text,
    topics          text[],
    confidence      real,                    -- змінювати вільно: `load` її не перезаписує
    globality       real,
    clickbait       real,
    actors          text[],
    subjects        text[],
    sentiment       text,
    sentiment_score real,
    economy_impact  real,
    gold_impact     real,                    -- лише market: оцінка без ваги
    gold_impact_weighted real,               -- лише gold: помножено на ((forecast+1)/2)^2
    forecast        real,
    surprise        real,
    -- market: 30-хвилинні ціни, вікно 24 год або 7 днів, % за день (add_price_features.py)
    inertia_btc real, inertia_eth real, inertia_gold real,
    volatility_btc real, volatility_btc_7d real, volatility_eth real, volatility_eth_7d real,
    volatility_gold real, volatility_gold_7d real,
    -- gold: 10 торгових днів, волатильність у шкалі 0..1 (add_gold_news_features.py)
    inertia_gold_10d real, volatility_gold_rank real,
    embedding       vector(384)              -- multilingual-e5-small від заголовка й опису
);
CREATE INDEX IF NOT EXISTS news_market_time ON news (market_time);

-- Відповідь із майбутнього: для перевірки прогнозів, моделі на вхід не давати.
CREATE TABLE IF NOT EXISTS news_future (
    news_id         text PRIMARY KEY REFERENCES news ON DELETE CASCADE,
    gold_delta_next real                     -- рух золота за наступний торговий день, %
);

CREATE TABLE IF NOT EXISTS prices (
    asset      text NOT NULL,                -- btc, eth, usdt, gold, dxy
    source     text NOT NULL,                -- файл
    time       timestamp NOT NULL,           -- час із файлу
    known_at   timestamp NOT NULL,           -- коли ця ціна вже була відома
    price      double precision NOT NULL,
    for_trends boolean NOT NULL,             -- чи входить у ряд, за яким рахуються тренди
    PRIMARY KEY (asset, source, time)
);
CREATE INDEX IF NOT EXISTS prices_trend ON prices (asset, known_at) INCLUDE (price) WHERE for_trends;

CREATE TABLE IF NOT EXISTS macro_events (
    datetime_utc timestamp, event text, actual real, forecast real, previous real,
    surprise real, surprise_broad real, unscheduled int, PRIMARY KEY (datetime_utc, event)
);
CREATE TABLE IF NOT EXISTS us_yields (       -- значення на КІНЕЦЬ дня: для ранкових новин брати попередній день
    date date PRIMARY KEY, us_2y real, us_10y_real real, fed_rate real
);

-- Остання відома ціна на момент t. Застаріла ціна не береться: золото й DXY до 5 днів (вихідні, свята), решта до 3 год.
CREATE OR REPLACE FUNCTION price_at(a text, t timestamp, OUT at timestamp, OUT price double precision)
LANGUAGE sql STABLE AS $$
    SELECT p.known_at, p.price FROM prices p
    WHERE p.for_trends AND p.asset = a AND p.known_at <= t
      AND p.known_at >= t - CASE WHEN a IN ('gold', 'dxy') THEN interval '5 days' ELSE interval '3 hours' END
    ORDER BY p.known_at DESC LIMIT 1
$$;

-- Тренд: зміна ціни у % за проміжок w, що закінчується останньою відомою ціною на момент t.
-- Проміжок будь-який: SELECT trend('btc', '2024-03-01 12:00', '2 weeks');
CREATE OR REPLACE FUNCTION trend(a text, t timestamp, w interval) RETURNS real
LANGUAGE sql STABLE AS $$
    SELECT round(((n.price / b.price - 1) * 100)::numeric, 3)::real
    FROM price_at(a, t) n, LATERAL price_at(a, n.at - w) b
$$;
