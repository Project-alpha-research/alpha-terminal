# Data facts: what LSE's data gives

Measured on 2026-12-08 through the vendor client's raw rows, on the "Global Markets Free" plan.
These facts belong to that plan. A larger plan changes them: measure again after an upgrade.

## Limits

- 60 calls per minute.
- 5,000 rows per request.
- The history window is 120 months. It rolls forward: on 2026-12-08 it started on 2016-12-08.
  Bars before the window do not come back, even when the catalogue shows an older first tick.

## Catalogue

Counts of instruments per asset class:

| Class | Instruments | How you get it |
|---|---|---|
| stocks | 8,987 | candles |
| etf | 7,864 | candles |
| economics | 15,067 | series |
| options | 597 | options |
| bonds | 587 | series |
| index | 92 | candles |
| crypto | 56 | candles |
| fx | 54 | candles |
| futures | 33 | candles |
| commodity | 11 | candles |
| volatility | 1 | candles |

The bars library reads these groups each day. The counts are those of the catalogue on 2026-12-27:

| Group | Markets | Chosen by |
|---|---|---|
| stocks | 300, and those on Home | money traded in a day, from the screener |
| funds | 21, and those on Home (18 on the shipped list) | `research/funds.csv` |
| coins | 54 of 56 | the whole catalogue, without USDC/USD and FDUSD/USD: they are made to stay at one dollar |
| currency pairs | 54 | the whole catalogue; made of about 20 currencies |
| futures | 31 of 33 | the whole catalogue, without MICRONASDAQ100.F and MICROSP500.F: small copies of two others |
| commodities | 11 | the whole catalogue; a ranking needs 20 markets |

- The groups after the stocks cost about 165 calls a day.
- The catalogue comes in one call: `/api/instruments` with `provider=lse`, an empty `query` and
  `all_current=true`.
- A market that leaves the list is read once a week and keeps its file. The list of each day is
  kept in our state folder under `lists`, from the first scan with this change on.

## Futures

- The names end in `.F` (`GOLD.F`). One series runs over many contracts. How LSE joins one contract
  to the next is not known, so a jump at a change of contract can be in the returns.

## Survivors only

- Well-known delisted US stocks and crypto pairs were probed and are absent.
- Stocks marked "not current" still ended in 2026. The catalogue holds no long-dead names.

## Prices and corporate actions

- Stock prices are split-adjusted backward to today.
- Stock and fund prices leave dividends out. Measured on 2026-12-26 on 118 ex-dates of HYG: the
  close fell 0.38% on average, the dividend was 0.44%, and the average other day was +0.01%.
- The split call and the dividend call answer "gone" (HTTP 410).
- A raw candle row has only open, high, low, close, volume, symbol and timestamp. No row carries
  an as-known date.

## Time

- A daily bar is one UTC calendar day. It includes extended hours. Its timestamp is the bar open
  (00:00 UTC).
- Stocks have weekend stub bars (some Saturdays carry a bar).
- The newest bar is still forming: its day has not ended.

## Long history on the owner's Mac

These bars come from files on the owner's Mac, not from LSE. `import_long("SPY")` puts them into My
Data as `SPY_LONG`.

- 29 names: AAPL AMZN DIA EEM EFA GLD GOOGL HYG IEF IWM JNJ JPM LQD META MSFT NVDA QQQ SLV SPY TLT
  USO XLE XLF XLI XLK XLP XLU XLV XOM.
- First days: AAPL 1990-01-02, SPY 1993-01-29, the sector funds (XL...) 1998-12-22, QQQ 1999-03-10,
  TLT 2002-07-30, GLD 2004-11-18.
- They end in November 2026. There are no updates.
- The source is Yahoo Finance. The bars hold regular trading hours only, while LSE's bars also hold
  the hours before and after.
- Prices are adjusted for splits and leave dividends out.
- All 29 names exist today (survivors only).

## Screener

- `rel_volume` is `volume_today / avg_volume_20d`, a ratio (1.0 is a normal day). `volume_today` and
  `dollar_volume` (about `price * volume_today`) count the current UTC day so far. They are null on
  London and Toronto rows.
- There is no currency field. London rows (`.UK`) are priced in pence; Toronto rows (`.CA`) in
  their local currency. US listings carry `exchange` `NASDAQ`, `NYSE`, `AMEX` or `CBOE`. `country`
  is the company's home, not its listing.
- The news wire's `seendate` (`YYYYMMDDTHHMMSSZ`) is the crawl's 15-minute batch time, shared by
  many stories. The screener's `latest_headline_at` is a per-story ISO time with an offset.

## Gaps

- Indices have no long history: their first bars are from 2026. Use ETFs for index history.
- The screener's earnings fields (next date, days to earnings, last surprise) are current values
  only. LSE gives no history of them. The daily scan keeps a dated copy of the screener from its
  first run on (`alpha_terminal.kept`); nothing exists before that day.

## What works

- The economic calendar carries revised values (actual, consensus, forecast, previous, each with
  a revised field) and created and updated times.
- The news wire answers with headlines, sources and times.

## Rules that follow

- Drop the newest bar: it is still forming.
- Drop weekend stub bars for stocks.
- State the UTC-day definition beside any daily reading.
- Label every stock universe "survivors only".
- Never use current-only screener fields in a test.
  The kept copies are dated: `kept_on` puts a value only on bars that ended after it came.
- The usable history starts at the plan window. Tests use all the data up to today. Each result shows the earlier years beside the recent years (the split reading).
- A larger plan changes these facts. Measure again after an upgrade.
