"""The parts anyone can buy, on the days of a run: the market, a sector fund, a momentum basket.

Why it is built this way: a slope is only right when both sides are read on one clock. LSE's daily
bars hold the hours before and after the session and the long files do not, so one `Source` serves
all parts of one split and the two are never mixed. With `my_data` that source is My Data, for a
person whose own files hold the parts. All returns are close to close on UTC days. A
day that only one side traded is joined to the next day both traded, so two moves of different
length never stand beside each other; that also puts a coin's weekend into its Monday.

The basket ranks on the last trading day of a month with prices from 21 and 252 bars before it
(Jegadeesh and Titman 1993, without the last month) and is held in the month after, so no weight
has seen a price of its own month.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import lookup
from alpha_terminal.engine.ledger import tested_on
from alpha_terminal.engine.recorded import Recorded
from alpha_terminal.ideas.published_returns import read_newest
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long
from alpha_terminal.research.bars_store import BarsStoreError, load_panel, stored_bars
from alpha_terminal.research.universe import US_EXCHANGES
from alpha_terminal.setup_lab.load import SetupLabError, load_bars, with_hint
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

MARKET = "SPY"
SECTOR_FUNDS = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Basic Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
    "Utilities": "XLU",
}
EFFECTS = ("Mom12m", "BM", "Size", "STreversal")
# What `long_test` writes on its rows; their symbol is the plain name, without `_LONG`.
LONG_FILES = "files on this computer, Yahoo Finance"
NEAR, FAR = 21, 252  # bars before the last day of the month
MIN_RANKED = 20
NO_SECTOR = "Sector part: left out; a fund, a coin or a currency has none."


class PartError(ValueError):
    """A part cannot be read; the message is a plain reason without a full stop."""


@dataclass(frozen=True)
class Source:
    """Where every price of one split comes from."""

    long: bool
    my_data: bool = False  # it goes before `long`: the caller asked for the files
    call: str = ""  # reads the parts from My Data, for the reason of a part that is missing

    def closes(self, symbol: str) -> pd.Series:
        """The market's closes by UTC day."""
        try:
            bars = self._bars(symbol)
        except LocalDataError:
            raise PartError(f"no long file for {symbol}") from None
        except (TerminalApiError, SetupLabError) as error:
            said = with_hint(error, symbol, self.my_data, self.call)
            raise PartError(
                f"the daily bars of {symbol} could not be read: {said.rstrip('.')}"
            ) from None
        days = pd.DatetimeIndex(pd.to_datetime(bars["ts"], unit="s")).normalize()
        closes = pd.Series(bars["close"].to_numpy(dtype="float64"), index=days)
        return closes[~closes.index.duplicated(keep="last")]

    def _bars(self, symbol: str) -> pd.DataFrame:
        if self.my_data:
            return load_bars(symbol, my_data=True)
        if self.long:
            return load_long(symbol)
        try:
            return stored_bars(symbol)
        except BarsStoreError:
            return load_bars(symbol, call="")


def tested_name(rec: Recorded) -> str:
    """The symbol the run was made on, with `_LONG` when it has it (the row's market drops it)."""
    return tested_on(rec.row)[0].upper()


def told_source(rec: Recorded) -> str:
    """Where the row says the run's bars came from; empty when it does not say."""
    return str((rec.row.get("readings") or {}).get("alphaDataSource") or "")


def source_of(rec: Recorded, my_data: bool = False, call: str = "") -> Source:
    """The source of the run's own bars, which every part of its split must share, or My Data."""
    long = tested_name(rec).endswith("_LONG") or LONG_FILES in told_source(rec)
    return Source(long, my_data, call)


def run_by_day(rec: Recorded) -> tuple[pd.Series, pd.Timestamp]:
    """The run's returns by the UTC day each one ends on, and the day the first one starts from."""
    returns = np.asarray(rec.result["returns"], dtype="float64")
    # With one return fewer than times, the first bar has none.
    ts = np.asarray(rec.result["ts"], dtype="int64")[-len(returns) :] if len(returns) else []
    days = pd.DatetimeIndex(pd.to_datetime(ts, unit="s")).normalize()
    times = rec.bars["ts"].to_numpy()
    at = max(0, int(np.searchsorted(times, ts[0])) - 1) if len(ts) else 0
    return pd.Series(returns, index=days), pd.Timestamp(int(times[at]), unit="s").normalize()


def onto(days: pd.DatetimeIndex, returns: pd.Series) -> pd.Series:
    """`returns` compounded into each of `days` from the day before it in `days`.

    The first day only starts the second. nan where the stretch holds a day without a value, or no
    day at all: that is not the same as a market that stood still.
    """
    into = days.searchsorted(returns.index)
    inside = (into > 0) & (into < len(days))
    grown = np.ones(len(days))
    np.multiply.at(grown, into[inside], 1 + returns.to_numpy()[inside])
    seen = np.bincount(into[inside], minlength=len(days)) > 0
    return pd.Series(np.where(seen, grown - 1, np.nan), index=days)[1:]


def common_days(returns: pd.Series, start: pd.Timestamp, market: pd.Series) -> pd.DatetimeIndex:
    """The days on which both the run and the market have a close."""
    return returns.index.insert(0, start).unique().intersection(market.index).sort_values()


def moves(days: pd.DatetimeIndex, closes: pd.Series) -> pd.Series:
    """Close to close between neighbours of `days`; nan where one of the two closes is missing."""
    return closes.reindex(days).pct_change(fill_method=None)[1:]


def one_sided_days(
    days: pd.DatetimeIndex, returns: pd.Series, start: pd.Timestamp, market: pd.Series
) -> int:
    """How many days inside `days` only the run or only the market traded."""
    if not len(days):
        return 0
    both = returns.index.insert(0, start).union(market.index)
    return int(((both > days[0]) & (both < days[-1])).sum()) - max(0, len(days) - 2)


def whole_months(returns: pd.Series, start: pd.Timestamp) -> pd.Series:
    """`returns` compounded by calendar month; the months of the first and the last bar are cut."""
    if returns.empty:
        return pd.Series(dtype="float64", index=pd.PeriodIndex([], freq="M"))
    months = returns.index.to_period("M")
    grown = (1 + returns).groupby(months).prod() - 1
    return grown[(grown.index > start.to_period("M")) & (grown.index < months[-1])]


def sector_fund(name: str, asked: str | None) -> tuple[str | None, str]:
    """The fund of the stock's sector, and the sentence that says where it comes from."""
    if asked is not None:
        fund = asked.strip().upper()
        return (fund, f"{fund} was named by hand.") if fund else (None, "Sector part: not asked.")
    if "/" in name or name.endswith(".F"):
        return None, NO_SECTOR
    try:
        rows = TerminalApi().get("/api/screener", {"provider": "lse"}).get("data") or []
    except TerminalApiError:
        return None, "Sector part: left out, because the screener could not be read."
    own = [row for row in rows if row.get("symbol") == name]
    stocks = [row for row in own if row.get("asset_class") == "stock"]
    if not stocks and (own or lookup(name) not in (None, "stock")):
        return None, NO_SECTOR
    listed = next((row for row in stocks if row.get("exchange") in US_EXCHANGES), {})
    fund = SECTOR_FUNDS.get(listed.get("sector"))
    if fund is None:
        return None, f"Sector part: left out; {name} has no sector on record."
    return fund, f"{fund} is the fund of today's sector ({listed['sector']}), also for past days."


def monthly_picks(close: pd.DataFrame) -> dict[pd.Timestamp, tuple[list, list] | None]:
    """At the last trading day of each month the top third and all ranked stocks.

    None when fewer than `MIN_RANKED` have a price now, 21 and 252 bars ago.
    """
    ends = close.index.to_series().groupby(close.index.to_period("M")).max()
    picks: dict[pd.Timestamp, tuple[list, list] | None] = {}
    for end in ends:
        at = close.index.get_loc(end)
        picks[end] = None
        if at < FAR:
            continue
        grown = (close.iloc[at - NEAR] / close.iloc[at - FAR] - 1)[close.iloc[at].notna()].dropna()
        if len(grown) < MIN_RANKED:
            continue
        # Stable, so that equal ranks keep the order of the library.
        ranked = grown.sort_values(ascending=False, kind="stable").index
        picks[end] = list(ranked[: len(ranked) // 3]), list(ranked)
    return picks


def _held(block: pd.DataFrame) -> pd.Series:
    """The returns of equal amounts bought at the first row and left alone."""
    # A stock with no price on a day is still held, at its last price.
    value = (block.ffill() / block.iloc[0]).mean(axis=1)
    return value.pct_change(fill_method=None).iloc[1:]


def momentum_basket(close: pd.DataFrame) -> pd.Series:
    """The top third less all ranked stocks, by day; nan in a month without a ranking before it."""
    out = pd.Series(np.nan, index=close.index)
    picks = list(monthly_picks(close).items())
    for (end, picked), (last, _) in zip(picks, picks[1:], strict=False):
        if picked is not None:
            top, ranked = picked
            block = close.loc[end:last]
            out.loc[block.index[1:]] = _held(block[top]) - _held(block[ranked])
    return out


def library_basket() -> pd.Series:
    """The basket from the stocks of the bars library, whose list holds survivors only."""
    try:
        close = load_panel("stock").close
    except BarsStoreError:
        raise PartError("the bars library could not be read") from None
    basket = momentum_basket(close) if len(close) else pd.Series(dtype="float64")
    if basket.notna().sum() == 0:
        raise PartError(
            f"the library has no month with {MIN_RANKED} stocks to rank on a year of bars"
        )
    return basket


def published_months() -> tuple[pd.DataFrame, pd.Period]:
    """The long-short month of each effect the file holds, and the file's last month."""
    table = read_newest()[1]
    months = pd.PeriodIndex(pd.to_datetime(table["month"]), freq="M")
    wide = table.assign(month=months).pivot_table(
        index="month", columns="signal", values="long_short_return", aggfunc="first"
    )
    return wide[[name for name in EFFECTS if name in wide.columns]], months.max()
