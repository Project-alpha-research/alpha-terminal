"""Each outside series as three columns: when it could be used, what it speaks of, its value.

Why it is built this way: a number for October is first printed in November and corrected later.
So each source is turned into rows of `usable` (the first moment it could be used), `period` (the
day it speaks of) and `value`, and one join in `known.py` serves them all. The rules, per source:

- FRED gives a day without an hour. A value is usable from the end of that UTC day, and never before
  the end of the day after the day it speaks of. The files of the credit spread and of some oil
  prices name the day itself, but FRED prints a daily number on the next day at the earliest.
- Bybit and Binance funding is usable from the second it settles; open interest one hour and five
  minutes after its hour starts (the file's own `known_from`).
- CFTC positions are as of Tuesday. A time that comes from the release rule alone, and not from the
  agency's own stamp, is moved one day later, because a release can be late. Reports of the two
  shutdowns whose real release days are not known are left empty.
- FINRA short volume is usable from 12:00 UTC on the next day.

The CFTC rules are carried from Project-ALPHA (`context/derived.py`), ported to pandas.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from difflib import get_close_matches

import numpy as np
import pandas as pd

from alpha_terminal.local_data import LocalDataError, MissingFileError, read_table

FOLDER = "main/context"
DAY = pd.Timedelta(days=1)
# The oldest a value may be, in days from the day it speaks of. A month is dated on its first day
# and its next number comes up to 88 days after that.
DAILY, WEEKLY, MONTHLY = 10, 21, 100
FRED = {
    "VIXCLS": ("VIX", DAILY),
    "T10Y2Y": ("yield curve, 10-year minus 2-year Treasury yield, %", DAILY),
    "T10Y3M": ("yield curve, 10-year minus 3-month Treasury yield, %", DAILY),
    "DGS2": ("2-year Treasury yield, %", DAILY),
    "DGS10": ("10-year Treasury yield, %", DAILY),
    "DFF": ("Fed funds rate, %", DAILY),
    "BAMLH0A0HYM2": ("high-yield credit spread, %", DAILY),
    "DTWEXBGS": ("broad US dollar index", 14),
    "DCOILWTICO": ("WTI oil price, $", 14),
    "ICSA": ("new unemployment claims a week", WEEKLY),
    "NFCI": ("financial conditions index", WEEKLY),
    "WALCL": ("Federal Reserve balance sheet, $ million", WEEKLY),
    "UNRATE": ("unemployment rate, %", MONTHLY),
    "PAYEMS": ("US jobs, thousands", MONTHLY),
    "CPIAUCSL": ("consumer price index", MONTHLY),
    "CPILFESL": ("consumer price index without food and energy", MONTHLY),
    "INDPRO": ("industrial production index", MONTHLY),
    "M2SL": ("M2 money supply, $ billion", MONTHLY),
}
# name: (FRED series, months back, as a percentage or as a difference, words)
CHANGES = {
    "CPIAUCSL_yoy": ("CPIAUCSL", 12, True, "inflation over 12 months, %"),
    "CPILFESL_yoy": ("CPILFESL", 12, True, "inflation without food and energy over 12 months, %"),
    "INDPRO_yoy": ("INDPRO", 12, True, "industrial production over 12 months, %"),
    "M2SL_yoy": ("M2SL", 12, True, "M2 money supply over 12 months, %"),
    "PAYEMS_change": ("PAYEMS", 1, False, "new US jobs in the month, thousands"),
}
COT = {
    "sp500": "13874A",
    "nasdaq": "209742",
    "gold": "088691",
    "oil": "067651",
    "treasury10y": "043602",
    "euro": "099741",
    "bitcoin": "133741",
    "vix": "1170E1",
}
RECESSION = "1 when a US recession had been announced and its end had not"
SYMBOL_WORDS = {
    "funding": "Bybit funding over the last 24 hours, %",
    "funding_binance": "Binance funding over the last 24 hours, %",
    "open_interest": "open futures on Bybit, in coins",
    "short_volume": "short sales, % of the volume reported to FINRA (not all volume)",
}
COT_STALE = 17
COT_WINDOW = 156
SHUTDOWNS = (("2013-10-01", "2013-10-29"), ("2018-12-18", "2019-03-05"))
# The announcements of the National Bureau of Economic Research: the day, and whether the US was
# then said to be in a recession (a peak) or out of it (a trough).
NBER = (
    ("1980-06-03", 1),
    ("1981-07-08", 0),
    ("1982-01-06", 1),
    ("1983-07-08", 0),
    ("1991-04-25", 1),
    ("1992-12-22", 0),
    ("2001-11-26", 1),
    ("2003-07-17", 0),
    ("2008-12-01", 1),
    ("2010-09-20", 0),
    ("2020-06-08", 1),
    ("2021-07-19", 0),
)


@dataclass(frozen=True)
class Series:
    rows: pd.DataFrame  # usable, period, value; `usable` rises
    stale_days: int | None
    words: str


def _naive(stamps: pd.Series) -> pd.Series:
    return pd.to_datetime(stamps, utc=True).dt.tz_localize(None).dt.as_unit("us")


def _rows(usable: pd.Series, period: pd.Series, value: pd.Series) -> pd.DataFrame:
    """Keep, at each moment, the newest period known by then, in its version of that moment."""
    rows = pd.DataFrame({"usable": usable, "period": period, "value": value.astype(float)})
    rows = rows.sort_values(["usable", "period"], kind="stable")
    rows = rows[rows["period"] == rows["period"].cummax()]
    return rows.drop_duplicates("usable", keep="last").reset_index(drop=True)


def _fred_table(series: str) -> pd.DataFrame:
    table = read_table(f"{FOLDER}/fred/{series}.parquet", checked=True).dropna(subset=["value"])
    known = pd.to_datetime(table["known_from"]).dt.as_unit("us")
    period = pd.to_datetime(table["obs_date"]).dt.as_unit("us")
    return pd.DataFrame(
        {
            "usable": known.where(known > period, period + DAY) + DAY,
            "period": period,
            "value": table["value"].astype(float),
        }
    )


def _fred(series: str) -> Series:
    words, stale = FRED[series]
    table = _fred_table(series)
    return Series(_rows(table["usable"], table["period"], table["value"]), stale, words)


def _change(name: str) -> Series:
    """The change of a monthly series, worked out from the numbers as they stood that day."""
    series, back, percent, words = CHANGES[name]
    table = _fred_table(series).sort_values(["usable", "period"], kind="stable")
    known: dict[pd.Timestamp, float] = {}
    newest, found = pd.Timestamp.min, []
    for usable, group in table.groupby("usable", sort=True):
        known.update(zip(group["period"], group["value"], strict=True))
        newest = max(newest, group["period"].iloc[-1])
        before = known.get(newest - pd.DateOffset(months=back))
        if before:
            now = known[newest]
            value = (now / before - 1) * 100 if percent else now - before
            found.append((usable, newest, value))
    rows = pd.DataFrame(found, columns=["usable", "period", "value"])
    return Series(rows, MONTHLY, words)


def _recession() -> Series:
    days = pd.to_datetime(pd.Series([day for day, _ in NBER])).dt.as_unit("us")
    rows = pd.DataFrame(
        {"usable": days + DAY, "period": days, "value": [float(v) for _, v in NBER]}
    )
    return Series(rows, None, RECESSION)


def _coin(name: str, symbol: str | None) -> str:
    if not symbol or "/" not in symbol:
        raise LocalDataError(f'{name} needs the coin: add symbol="BTC/USD".')
    base = symbol.split("/")[0].upper()
    return "SHIB1000USDT" if base == "SHIB" else f"{base}USDT"


def _funding(name: str, folder: str) -> Callable[[str | None], Series]:
    def read(symbol: str | None) -> Series:
        table = read_table(f"{FOLDER}/{folder}/{_coin(name, symbol)}.parquet", checked=True)
        usable = _naive(table["known_from"])
        # Binance stamps a settlement some milliseconds late; the minute puts 24 hours in a window.
        frame = table[["funding_rate", "interval_hours"]].set_index(
            pd.DatetimeIndex(usable.dt.floor("min"))
        )
        # The last 24 hours up to and with the settlement itself: (t - 24 h, t].
        day = frame.rolling("24h", closed="right").sum()
        # A day with a missing settlement has no sum.
        value = (day["funding_rate"] * 100).where(day["interval_hours"] >= 24)
        rows = _rows(usable, usable, value.reset_index(drop=True))
        return Series(rows, 1, SYMBOL_WORDS[name])

    return read


def _open_interest(symbol: str | None) -> Series:
    coin = _coin("open_interest", symbol)
    table = read_table(f"{FOLDER}/bybit/linear/open_interest/{coin}.parquet", checked=True)
    rows = _rows(_naive(table["known_from"]), _naive(table["ts"]), table["open_interest"])
    return Series(rows, 1, SYMBOL_WORDS["open_interest"])


def _speculators(market: str) -> pd.DataFrame:
    table = read_table(f"{FOLDER}/cftc/cot/{COT[market]}.parquet", checked=True)
    table = table.sort_values("report_date", kind="stable").reset_index(drop=True)
    period = pd.to_datetime(table["report_date"]).dt.as_unit("us")
    by_rule = table["known_basis"] != "stamp"
    late = pd.to_timedelta(by_rule.astype(int), unit="D")
    usable = _naive(table["known_from"]) + late
    share = (table["noncomm_long"] - table["noncomm_short"]) / table["open_interest"] * 100
    for first, last in SHUTDOWNS:
        inside = period.between(first, last) & (table["known_basis"] == "rule-only-era")
        share[inside] = np.nan
    # A report is never usable before an older one.
    return pd.DataFrame({"usable": usable.cummax(), "period": period, "value": share})


def _cot_words(market: str, crowding: bool) -> str:
    if crowding:
        return f"place of large speculators in {market} futures in their last 3 years, 0 to 100"
    return f"net position of large speculators in {market} futures, % of open contracts"


def _cot(market: str, crowding: bool) -> Series:
    table = _speculators(market)
    if crowding:
        window = table["value"].rolling(COT_WINDOW, min_periods=2)
        place = (window.rank() - 1) / (window.count() - 1) * 100
        table["value"] = place.where(np.arange(len(table)) >= COT_WINDOW - 1)
    rows = _rows(table["usable"], table["period"], table["value"])
    return Series(rows, COT_STALE, _cot_words(market, crowding))


def _short_volume(symbol: str | None) -> Series:
    if not symbol:
        raise LocalDataError('short_volume needs the stock: add symbol="SPY".')
    table = read_table(f"{FOLDER}/finra/short_volume/{symbol.upper()}.parquet", checked=True)
    share = table["short_volume"] / table["total_volume"] * 100
    period = pd.to_datetime(table["trade_date"]).dt.as_unit("us")
    rows = _rows(_naive(table["known_from"]), period, share)
    return Series(rows, 6, SYMBOL_WORDS["short_volume"])


BY_SYMBOL: dict[str, Callable[[str | None], Series]] = {
    "funding": _funding("funding", "bybit/linear/funding"),
    "funding_binance": _funding("funding_binance", "binance/um/funding"),
    "open_interest": _open_interest,
    "short_volume": _short_volume,
}


def _words() -> dict[str, str]:
    """The words of each series by its code, in the order of the list; no file is read."""
    found = {code: words for code, (words, _) in FRED.items()}
    found |= {code: words for code, (*_, words) in CHANGES.items()}
    found |= {"recession": RECESSION, **SYMBOL_WORDS}
    for market in COT:
        found[f"{market}_speculators"] = _cot_words(market, crowding=False)
        found[f"{market}_crowding"] = _cot_words(market, crowding=True)
    return found


def names() -> list[str]:
    return list(_words())


def _near(asked: str, words: dict[str, str]) -> list[str]:
    """At most 5 codes: those that hold the text, whose words hold it, then spelled like it."""
    if not asked:
        return []
    holds = [code for code in words if asked in code.casefold()]
    holds += [code for code, said in words.items() if asked in said.casefold()]
    spelled = {code.casefold(): code for code in words}
    spelled |= {said.casefold(): code for code, said in words.items()}
    close = [spelled[text] for text in get_close_matches(asked, spelled, n=5)]
    return list(dict.fromkeys([*holds, *close]))[:5]


def find_series(name: str) -> str:
    """The code of a series from its code, its code in other capitals, or its words ("VIX")."""
    words = _words()
    if name in words:
        return name
    asked = name.strip().casefold()
    for code in words:
        if code.casefold() == asked:
            return code
    for code, said in words.items():
        if said.casefold() == asked:
            return code
    near = ", ".join(f"{code} ({words[code]})" for code in _near(asked, words))
    raise LocalDataError(
        f"No outside series named {name.strip()[:30]}. {f'Near it: {near}. ' if near else ''}"
        "print(outside()) from alpha_terminal.context.overview lists all."
    )


def read_series(name: str, symbol: str | None) -> Series:
    """The series of a code or of another name that `find_series` knows."""
    name = find_series(name)
    if name in FRED:
        return _fred(name)
    if name in CHANGES:
        return _change(name)
    if name == "recession":
        return _recession()
    if name in BY_SYMBOL:
        try:
            return BY_SYMBOL[name](symbol)
        except MissingFileError:
            raise LocalDataError(f"There is no {name} of {symbol} on this computer.") from None
    market, _, kind = name.rpartition("_")
    return _cot(market, kind == "crowding")
