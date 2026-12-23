# Що саме отримують моделі: 3 повні приклади

Файл створює `ft_gold_impact_test.py prepare` тією самою функцією, що й справжні запити.
Для самої моделі дат, `gold_delta_next` і `gold_impact` тут немає.

## 2016–2021, усі важелі

**Системний промпт**

```text
You are an analyst of the gold market. You get one news item and estimate how the price of gold (XAU/USD, %) will change during the next trading day after the news.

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

Gold is a safe haven: war, sanctions, financial crises, high inflation, rate cuts and a weak dollar usually support it; rate hikes, a strong dollar and calm markets usually press on it. On a typical day the price changes by about 0.6 % up or down. If the news says nothing about the future gold price, answer 0.
Answer with one number only: the expected change in %, with a sign, for example -0.35, 0 or +0.2.
```

**Новина**

```text
headline: Failing to find a buyer, De Beers will flood Snap Lake Mine
description: Work on flooding the tunnels of the shuttered diamond mine will start in early January and is expected to take between six and eight weeks.
publisher: Mining.com
topics: central_banks
globality: 0.3
clickbait: 0.1
actors: De Beers
subjects: corporate_business, gold_commodities
sentiment: negative
sentiment_score: -0.4
economy_impact: -0.05
forecast: 0.5
surprise: 0.5
volatility_gold: 0.826
inertia_gold: -0.726
```

## серпень–листопад 2026, важелів розмітки немає

**Системний промпт**

```text
You are an analyst of the gold market. You get one news item and estimate how the price of gold (XAU/USD, %) will change during the next trading day after the news.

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

Gold is a safe haven: war, sanctions, financial crises, high inflation, rate cuts and a weak dollar usually support it; rate hikes, a strong dollar and calm markets usually press on it. On a typical day the price changes by about 0.6 % up or down. If the news says nothing about the future gold price, answer 0.
Answer with one number only: the expected change in %, with a sign, for example -0.35, 0 or +0.2.
```

**Новина**

```text
headline: Titan's Jewellery Business Sparkles in Q1, Driving Robust Growth and Investor Confidence
description: Titan Company reported a strong first-quarter performance for FY27, primarily driven by its jewellery segment, which saw a 30 per cent growth in sales. This robust Q1, coupled with expectations of continued outperformance, has led brokerages to raise earnings estimates and boosted the company's stock.
publisher: Rediff.com
topics: jewelry_consumption
globality: no data
clickbait: no data
actors: no data
subjects: no data
sentiment: no data
sentiment_score: no data
economy_impact: no data
forecast: no data
surprise: no data
volatility_gold: 0.867
inertia_gold: 0.702
```

## 2016–2021, лише заголовок та опис

**Системний промпт**

```text
You are an analyst of the gold market. You get one news item and estimate how the price of gold (XAU/USD, %) will change during the next trading day after the news.

Gold is a safe haven: war, sanctions, financial crises, high inflation, rate cuts and a weak dollar usually support it; rate hikes, a strong dollar and calm markets usually press on it. On a typical day the price changes by about 0.6 % up or down. If the news says nothing about the future gold price, answer 0.
Answer with one number only: the expected change in %, with a sign, for example -0.35, 0 or +0.2.
```

**Новина**

```text
headline: Failing to find a buyer, De Beers will flood Snap Lake Mine
description: Work on flooding the tunnels of the shuttered diamond mine will start in early January and is expected to take between six and eight weeks.
```

## Та сама новина 2026 року для навчених моделей першої серії

Це класифікатори, тому інструкцій немає.

**Повний вхід**

```text
headline: Titan's Jewellery Business Sparkles in Q1, Driving Robust Growth and Investor Confidence ; description: Titan Company reported a strong first-quarter performance for FY27, primarily driven by its jewellery segment, which saw a 30 per cent growth in sales. This robust Q1, coupled with expectations of continued outperformance, has led brokerages to raise earnings estimates and boosted the company's stock. ; publisher: Rediff.com ; topics: jewelry_consumption ; globality: no data ; clickbait: no data ; actors: no data ; subjects: no data ; sentiment: no data ; sentiment_score: no data ; economy_impact: no data ; forecast: no data ; surprise: no data ; volatility_gold: 0.867 ; inertia_gold: 0.702
```

**Рідний формат**

```text
Titan's Jewellery Business Sparkles in Q1, Driving Robust Growth and Investor Confidence - Rediff.com
```
