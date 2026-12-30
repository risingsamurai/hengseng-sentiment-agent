# HengSeng sentiment agent

Reads what Hong Kong and Korean retail traders write in their own language, turns it into sentiment, positions and price levels for 10 stocks, and predicts the next hourly close. Every forecast is locked before its outcome exists and scored afterwards.

**[Sample report](reports/report.html)** (download and open it in a browser; it needs no network).

| Exchange | Stocks | Social sources | News |
|---|---|---|---|
| Hong Kong | Tencent, Alibaba, Xiaomi, Meituan, BYD | LIHKG (Apify), Telegram, AAStocks reader votes | AAStocks, Exa |
| Korea | Samsung Electronics, SK hynix, Hyundai Motor, Hanwha Aerospace, LG Energy Solution | Naver Finance boards (Apify), Telegram | Exa |

## What is different here

- **It reads trader slang.** `물렸다` (trapped), `떡상` (moon), `坐艇` (stuck long), `蟹貨` (bag-holder stock) and `食胡` (took profit) carry the signal, and general sentiment tools miss them. The slang rules work next to a small character model per language, trained on labelled Korean finance sentences and on real reader votes for Hong Kong headlines.
- **It separates feeling from position.** Someone who is `물렸다` is unhappy *and* long. The agent reports what people hold (stuck, buying, sold, short) apart from how they feel, and splits Naver's verified shareholders from everyone else.
- **It uses prices the crowd names.** `20만전자`, `평단 18만` and `見400` become price levels, merged with heavy-volume prices and past turning points.
- **It scores the right part of a post.** Many Telegram posts list 20 companies. Only the clause about the stock is scored, so Tencent does not inherit NIO's bad day.
- **It handles the usual name traps.** 700 in "700億" is not Tencent, `(현대차)` is a broker and not the car maker, and 阿里·薩利姆 is an air base.
- **It keeps shares apart from products.** A LIHKG search for 小米 mostly finds phone reviews, and 阿里 finds footballers. Only threads on the finance board or about shares are read.

## Results so far

Out of sample, nothing tuned on the test period:

| Test | Result |
|---|---|
| Next-hour direction, price only, Korea, Aug 2025 to Dec 2026 | 50.8% of 11,087 bars (95% range 49.6 to 52.0) |
| Same, Hong Kong | 49.7% of 11,314 bars (48.6 to 51.0) |
| Next-hour price error against "no change" | No better (R² about 0) |
| 80% price range holds the real close | 79% |
| Sentiment, last ten days, Korea | No reliable link (p = 1.0). Following the mood was right 61% of the time on 97 bars, too few days to rely on |
| Sentiment, last ten days, Hong Kong | No reliable link (p = 0.86) |
| 2,817 Hong Kong headlines over 87 trading days | No link with the next hour (p = 0.44) |
| Korean text model | 77% correct on 3 classes (always guessing the top class: 59%) |
| Chinese text model against reader votes on later headlines | 0.31 rank correlation on 285 headlines |
| Support and resistance | Held 47% of touches, random levels 47% |
| Live: 40 forecasts locked before their bar closed, 24 and 28 Dec 2026 | Direction right on 18 of 38 that moved, 34 of 40 closes inside the 80% range, average price error 1.24% against 1.20% for "no change" |
| Of these, the 10 locked on 24 Dec for the 28 Dec open | Direction right on 5 of 10 (Hong Kong 4 of 5, Korea 1 of 5), 8 of 10 closes inside the range |

The short version: hourly moves in these large stocks are close to random, neither market shows a dependable edge, and channel or headline mood adds nothing dependable so far. The live sample covers only eight hourly closes, so it checks the process and says little about skill. This run (30 Dec 2026) read 434 Telegram posts, 197 AAStocks headlines and 99 Exa articles, and reused the 877 Naver posts collected on 25 Dec. LIHKG refused most requests (HTTP 429) and gave one usable post, so the Hong Kong social picture rests on Telegram and AAStocks votes. The report states what each source delivered.

## How forecasts are kept honest

1. **Time order.** A post counts for a bar only if it was written at least two minutes before that bar closed. Views and likes keep growing after posting, so the backtest never uses them.
2. **Walk-forward.** The price model is refitted every 30 days on outcomes known at least one day earlier. The sentiment weight for each day uses earlier days only.
3. **Sentiment must earn its weight.** It is fitted on what the price model got wrong and shrunk to zero unless its own evidence supports it.
4. **Shift test.** Sentiment is slid by whole days to see how often chance gives an equally strong link. With 7 trading days, p cannot go below 0.14, and the report says so.
5. **Baselines.** Coin flip, always up, no change, price only, sentiment only.
6. **Locked ledger.** Each forecast is saved in [`forecasts/`](forecasts) with a time and a SHA-256 hash before its bar closes. An edited file is refused. The first forecasts for 24 and 28 December were also pushed here before those markets opened, so the commit time backs them up.
7. **Capped boards stay out of the backtest.** 180 posts can cover a few hours on Samsung's board. Sources that reach back less than six days feed today's picture only.

## Run it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env      # add APIFY_TOKEN and EXA_API_KEY
uv run python -m hengseng run
```

This writes `reports/report.html`. The first run also collects training headlines, which takes a few extra minutes. Without keys, the agent runs on Telegram and AAStocks and lists what was skipped.

| Command | What it does |
|---|---|
| `python -m hengseng run` | Collect, validate, forecast, lock, report |
| `python -m hengseng run --sources telegram,aastocks,exa` | Refresh only these sources and reuse stored posts for the rest |
| `python -m hengseng run --no-collect --fast` | Reuse stored posts and skip the slow history tests |
| `python -m hengseng live --hours 7` | Lock a new forecast after every hourly close |
| `python -m hengseng score` | Compare locked forecasts with what happened |
| `uv run pytest` | Run the tests |

### Apify actors

| Source | Actor | Default cap per run |
|---|---|---|
| Naver Finance boards | `hgservices/naver-stock-discussion-scraper` | $2.40, 180 posts per stock |
| LIHKG | `claude_code_reviewer/lihkg-scraper-en` (search, then threads) | $2.10, 20 threads, 25 replies each |

One run fits in the $5 monthly credit of a free account. Posts are stored between runs, so daily runs build a longer history. Limits can be changed in `.env`.

## How it is built

```
collect/    telegram, aastocks, apify (Naver, LIHKG), exa  ->  one row format, UTC times
text/       segment (clause for each stock) -> lexicon (slang, positions) + sentiment (models)
levels.py   traded, turned and crowd prices -> support and resistance
features.py price and sentiment features at each bar close
model.py    price model, sentiment overlay, walk-forward, shift test
snapshot.py picture of each stock right now, next-bar forecast
ledger.py   lock and score
report.py   one self-contained HTML page
```

## Limits

- Ten days is about 55 hourly bars per stock. It can expose a strong effect, not a small one.
- Yahoo's prices are delayed 15 to 20 minutes, so a live forecast is locked that long after the bar closes. Korea's 15:00 to 15:30 bar is missing there and is rebuilt from the official close.
- Hong Kong half days have too few closing bars for their own volatility estimate and borrow one from other hours.
- LIHKG limits requests heavily. The agent does not work around that; it reports the source as partly available and carries on.
- The slang list is fixed and has not been scored on labelled forum posts. On formal headlines the rules alone do not help (rank correlation −0.03); the trained model does the work there.
- AAStocks votes are totals at collection time. They train the text model and appear in today's picture, never in the price backtest.
- Trading costs are not included. This is research, not investment advice.

## Data sources

Prices: Yahoo Finance chart feed. Korean training sentences: the [Korean translation](https://github.com/ukairia777/finance_sentiment_corpus) of the Financial PhraseBank (Malo et al., 2014), downloaded on first run. Authors are stored only as short hashes.
