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

The bars library reads these groups each day, and the small stocks once a week. The counts are those
of the catalogue on 2026-12-27:

| Group | Markets | Chosen by |
|---|---|---|
| stocks | 300, and those on Home | money traded in a day, from the screener |
| small stocks | the next 1,000, without those on Home or the fund list | the same ranking, ranks 301 to 1,300 |
| funds | 21, and those on Home (18 on the shipped list) | `research/funds.csv` |
| coins | 54 of 56 | the whole catalogue, without USDC/USD and FDUSD/USD: they are made to stay at one dollar |
| currency pairs | 54 | the whole catalogue; made of about 20 currencies |
| futures | 31 of 33 | the whole catalogue, without MICRONASDAQ100.F and MICROSP500.F: small copies of two others |
| commodities | 11 | the whole catalogue; a ranking needs 20 markets |

- The groups after the stocks cost about 165 calls a day.
- A small stock is read on one day of the week, about 143 a day: near 6 minutes at 25 calls a
  minute. The first full week fills the group, and the scan says how many are held.
- Its bars can be a week old. So `index()`, `listed()`, a setup scan, `setup_many` and
  `load_panel("stock")` leave the group out; `index(group="small")` and `load_panel("small")` give
  it. That panel ends on the newest day that at least 90% of its markets still trading have.
- The small list is today's list. Stocks that failed before the first day it was kept are missing,
  and that flatters small stocks most. Their gap between buyer and seller is wider, so a ranking
  gives its figures after costs at 0.10% and at 0.50% a side. The 0.50% is a choice, not a measured
  cost.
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
- A Sunday bar of a currency, a future or a commodity is real trading: 10 Sunday bars in the newest
  60 daily bars of each. An index and a volatility index have none.
- The newest bar is still forming: its day, hour, week or month has not ended.

## Trading days

Checked on 2026-12-27: the fixed calendar (`alpha_terminal.research.us_calendar`) equals the days in
the long files exactly, for all 29 names, for example SPY since 1993 (8,511 days) and AAPL since
1990. LSE's bars of SPY from 27 December 2016 to 24 December 2026 miss no session and hold 17 thin
extra bars on weekdays when the exchange was closed, such as Thanksgiving. The long files have none.

With such a bar in, a rule that counts bars is off by one, and an entry or exit at the next bar can
fall on it. So `clean_daily_bars` leaves these bars out for stocks and ETFs, also those of a closing
at short notice, and counts them apart (`alphaBarsDroppedClosedDay`). When the class of the market is
not known they stay, and the result says so.

The days on which the exchange closed at short notice are in the package `exchange_calendars`
(calendar XNYS, `adhoc_holidays`). A rule reads `planned_sessions()` of
`alpha/terminal/alpha_terminal/research/us_calendar.py`, which does not know them.

## Bars inside a day

`day_sessions("SPY", "30m")` (`alpha_terminal.intraday.report`) shows a market's New York sessions,
and `load_intraday` (`alpha_terminal.intraday.load`) reads and keeps the bars.

- LSE's stock bars run from 04:00 to 20:00 New York time. The session is 09:30 to 16:00, or to
  13:00 on a short day. The days and hours come from `exchange_calendars` through
  `intraday/hours.py`; they agreed with the daily bars of SPY on every day from 2016 to November
  2026.
- One-hour bars begin on the full hour, so the bar of 09:00 mixes half an hour before the open with
  half an hour after it. It is left out: with `1h` a session begins at 10:00. `30m` is exact and is
  the default.
- One-hour bars were seen back to December 2016 for SPY and AAPL and to August 2017 for BTC/USD, and
  30m bars of SPY back to December 2016. How far back 5m and 15m go was never measured: each call
  prints the first bar it got.
- A first read goes back 10 years for 30m and 1h, 5 for 15m and 2 for 5m, at most 40 calls a minute.
  The next one reads the newest days only. When they do not agree with the kept bars, a split moved
  the old prices, and all of it is read again.
- The bar that is still forming is left out.

## Long history on the owner's Mac

These bars come from files on the owner's Mac, not from LSE. `import_long("SPY")` puts them into My
Data as `SPY_LONG`, and `load_bars("SPY_LONG")` then reads the whole file there.

- 29 names: AAPL AMZN DIA EEM EFA GLD GOOGL HYG IEF IWM JNJ JPM LQD META MSFT NVDA QQQ SLV SPY TLT
  USO XLE XLF XLI XLK XLP XLU XLV XOM.
- First days: AAPL 1990-01-02, SPY 1993-01-29, the sector funds (XL...) 1998-12-22, QQQ 1999-03-10,
  TLT 2002-07-30, GLD 2004-11-18.
- They end in November 2026. There are no updates.
- The source is Yahoo Finance. The bars hold regular trading hours only, while LSE's bars also hold
  the hours before and after.
- Prices are adjusted for splits and leave dividends out.
- All 29 names exist today (survivors only).

## Coins that left

These bars come from files on the owner's Mac, not from LSE. `coins()`
(`alpha_terminal.research.coins`) shows what is in them, `load_coin("XMR")` gives the bars of one
coin, and `wide_panel()` (`alpha_terminal.research.crypto_wide`) gives all coins at once.

- 10,653 monthly tables of daily bars, pairs against USDT on Binance, 17 August 2017 to 31 October
  2026. Only pairs that began by August 2020: coins born later are missing. There are no updates.
- Three more columns say who traded: `quote_volume` (dollars), `trade_count` and
  `taker_buy_quote_volume` (dollars of the buyers who took the price that was there). They are
  frames of `wide_panel()` too. A new name or unit of a coin does not change them.
- The first call joins them into `bars/crypto-wide-trades.parquet` in the state folder. The older
  `bars/crypto-wide.parquet`, without those three columns, is not read any more.
  That one took 12 seconds to make and 0.3 seconds to read; the new one holds three columns more, and
  its times were not measured.
- 140 coins: 87 still trade, 52 left, 1 merged (OCEAN went into FET, which already traded).
- 20 pairs got a new name (LEND to AAVE, MATIC to POL). Each is one column with the new pair, with
  the old prices in the new unit, so no coin counts twice. Seven of these coins left later too:
  COMBO, FIRO, HIFI, OOKI, REI, STMX and VIC.
- Some coins changed their unit under one name (COCOS, DREP, STRAX). Their older prices are in the
  new unit.
- LUNA before and after May 2022 are two coins. `LUNA-OLD` ends on 13 May 2022 after losing nearly
  everything.
- "Left" is not "dead": Monero left Binance and still trades elsewhere.
- A day without a bar is empty in the panel and left out by `load_coin`; it is never filled.
- `setup_many(rule, group="crypto-wide")` (`alpha_terminal.setup_lab`) tests a setup on all of them.
  A coin that left or merged exits at its last close when its bars end before the horizon.
- `panel_test(..., asset_class="crypto-wide")` ranks all these coins. A coin with no open on the exit
  day is sold at its last close before it, so its last fall counts.

## Outside data on the owner's Mac

These numbers come from files on the owner's Mac, not from LSE. `known_on(df, names, symbol=None)`
(`alpha_terminal.context`) puts them on bars, `known` (`alpha_terminal.context.in_script`) does the
same in a strategy script, and `outside()` (`alpha_terminal.context.overview`) lists them.

- FRED, 18 series: VIXCLS T10Y2Y T10Y3M DGS2 DGS10 DFF BAMLH0A0HYM2 DTWEXBGS DCOILWTICO ICSA NFCI
  WALCL UNRATE PAYEMS CPIAUCSL CPILFESL INDPRO M2SL. The credit spread BAMLH0A0HYM2 starts on
  2023-11-14 and DTWEXBGS in 2019. ICSA, NFCI, WALCL and DCOILWTICO are known from 2009 to 2011 on.
- Changes, worked out from the numbers as they stood that day: CPIAUCSL_yoy CPILFESL_yoy INDPRO_yoy
  M2SL_yoy PAYEMS_change.
- `recession`: 1 from the day the National Bureau of Economic Research announced it (8 June 2020 for
  the peak of February 2020), 0 from the day its end was announced.
- With `symbol="BTC/USD"`: `funding` (Bybit, last 24 hours in %, from 2022), `funding_binance` (from
  2020) and `open_interest` (Bybit). With `symbol="SPY"`: `short_volume` (16 names).
- `<market>_speculators` and `<market>_crowding` for sp500, nasdaq, gold, oil, treasury10y, euro,
  bitcoin and vix: the weekly report of the US futures regulator, from 2016.

The edge hunt (`alpha_terminal.hunt.outside`) reads the funding of bitcoin as one series with a seam:
`funding_binance` up to 31 December 2022 and `funding` (Bybit) from 1 January 2023. The two exchanges
do not pay the same, so a number near the seam is beside a median of both.

When a value is known:

- A value is on a bar only when it was known at that bar's end, so a trade on it is a trade at the
  next open. A daily FRED number is there from the bar of the next day at the earliest: Monday's VIX
  is on Tuesday's bar. A corrected number appears only from the day of the correction.
- The end of a bar is its start plus the usual distance between the rows, and never later than the
  start of the next row, so a February ends on 1 March. The last row has no next one: it takes the
  shortest distance seen, which can be early and is not late. The exception is two or three monthly
  rows of equal length: the last month can then end up to three days late, so give more rows.
  `known_on`, `kept_on` and the engine use this one rule (`alpha_terminal.bar_ends`). One row alone
  is a day for `known_on`; for `kept_on` it ends at its start.
- Give `known_on` all the bars of a market and pick days afterwards: rows a week apart are read as
  weekly bars, and each then holds values from the week after its day.

A value that is too old is empty and never carried on. The oldest age allowed, in days from the day
the value speaks of to the start of the bar:

| Data | Days |
|---|---|
| Daily | 10 |
| The dollar index and the oil price | 14 |
| Weekly | 21 |
| Monthly | 100 |
| Futures report | 17 |
| Funding and open interest | 1 |
| Short volume | 6 |

The files end, and nothing updates them yet: FRED, the futures report and short volume in November
2026, Bybit on 10 September 2026, Binance at the end of 2023. A script sees empty values on bars after
the end day, once the last value is too old. `recession` has no end day: it keeps its last value.

The data hash of a ledger row covers the bars only. The notes of the test name the outside data.

## Published effects on the owner's Mac

These returns come from a file on the owner's Mac, not from LSE. `published("momentum")`
(`alpha_terminal.ideas.published_returns`) reads the newest release in `main/context/osap/portfolios`.

- The monthly long-short returns of 212 published effects, 1926 to 2025, rebuilt by Chen and
  Zimmermann (Open Source Asset Pricing). They are before costs.
- 16 signals miss months. The call counts them and fills none.
- They are rebuilt from today's version of the history, so they are background and never a signal
  inside a test: `known_on` does not know them.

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
  The daily scan keeps them, each story once, from its first run with this step on
  (`kept_headlines`); old headlines cannot be fetched again.

## Rules that follow

- Drop the newest bar: it is still forming.
- Drop weekend stub bars, and bars on days the US exchanges were closed, for stocks and ETFs only.
  Every other class keeps all its bars.
- State the UTC-day definition beside any daily reading.
- Label every stock universe "survivors only".
- Never use current-only screener fields in a test.
  The kept copies are dated: `kept_on` puts a value only on bars that ended after it came.
- LSE's bars start at the plan's 120-month window; 29 names go back further through `import_long`. Tests use all the data up to today. Each result shows the earlier years beside the recent years (the split reading).
- A larger plan changes these facts. Measure again after an upgrade.
