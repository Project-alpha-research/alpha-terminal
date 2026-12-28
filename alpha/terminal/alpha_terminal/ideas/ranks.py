"""Month by month values for the library's ranking ideas, by the definitions of the papers.

Why it is built this way: the papers rank at a month's end on whole calendar months, and most of
them leave the newest month out. A value here belongs to a month t in which the stocks are held and
reads months before t alone, so it stays the same on every day of month t and needs no guess about
which day is the last one. `C(t - k)` is the last close of the month k months before t.

`p` is the panel of `panel_test`: frames with days down and markets across.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.research import bars_store

SECTOR_FUNDS = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
RESIDUAL_MONTHS = 36


def month_closes(close: pd.DataFrame) -> pd.DataFrame:
    """The last close of each month, one row a month without a gap; the newest may be unfinished."""
    table = close.groupby(close.index.to_period("M")).last()
    return table.reindex(pd.period_range(table.index[0], table.index[-1], freq="M"))


def to_days(monthly: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The row of month t on every day of month t."""
    return monthly.reindex(days.to_period("M")).set_axis(days, axis=0)


def past_return(p: object, first: int, last: int) -> pd.DataFrame:
    """The return over the whole months t - `first` to t - `last`, both included.

    (12, 2) is momentum as Jegadeesh and Titman's followers use it: 11 monthly returns, from the
    close of month t - 13 to the close of month t - 2.
    """
    closes = month_closes(p.close)
    return to_days(closes.shift(last) / closes.shift(first + 1) - 1, p.close.index)


def month_spread(p: object, first: int, last: int) -> pd.DataFrame:
    """The spread (standard deviation) of the monthly returns t - `first` to t - `last`."""
    returns = month_closes(p.close).pct_change(fill_method=None)
    count = first - last + 1
    return to_days(returns.shift(last).rolling(count).std(), p.close.index)


def smoothness(p: object, first: int = 12, last: int = 2) -> pd.DataFrame:
    """Minus the information discreteness of Da, Gurun and Warachka (2014), equation 1.

    ID = sign(return) x (share of falling days - share of rising days) over the same months as the
    return. Days without a change count in the shares' total. 1 is a path of rising days alone.
    """
    daily = p.close.pct_change(fill_method=None)
    months = daily.index.to_period("M")
    signs = np.sign(daily).groupby(months).sum(min_count=1)
    known = daily.notna().groupby(months).sum()
    every = pd.period_range(signs.index[0], signs.index[-1], freq="M")
    count = first - last + 1
    net = signs.reindex(every).shift(last).rolling(count).sum()
    total = known.reindex(every).shift(last).rolling(count).sum()
    share = to_days(net / total.where(total > 0), p.close.index)
    return share * np.sign(past_return(p, first, last))


def same_month(p: object, years: int = 5, at_least: int = 3) -> pd.DataFrame:
    """The mean return of the same calendar month in the `years` years before (Heston, Sadka 2008).

    The month is the one that holds the day 15 days ahead: a holding of 21 bars that starts now
    lies mostly in it.
    """
    closes = month_closes(p.close)
    ahead = pd.period_range(closes.index[0], closes.index[-1] + 1, freq="M")
    returns = closes.pct_change(fill_method=None).reindex(ahead)
    past = np.stack([returns.shift(12 * year).to_numpy() for year in range(1, years + 1)])
    known = np.isfinite(past).sum(axis=0)
    mean = np.nansum(past, axis=0) / np.maximum(known, 1)
    table = pd.DataFrame(
        np.where(known >= at_least, mean, np.nan), index=ahead, columns=closes.columns
    )
    days = p.close.index
    return table.reindex((days + pd.Timedelta(days=15)).to_period("M")).set_axis(days, axis=0)


def _month_residual(stocks: np.ndarray, market: np.ndarray, funds: np.ndarray) -> np.ndarray:
    """For 36 months x n stocks: the sum over the 11 formation months of what is left, over its sd.

    The columns of each fit are 1, the market and the fund that moved most like the stock.
    """
    x = stocks - stocks.mean(axis=0)
    chosen = np.full(stocks.shape[1], -1)
    if funds.shape[1]:
        f = funds - funds.mean(axis=0)
        scale = np.sqrt((x**2).sum(axis=0))[:, None] * np.sqrt((f**2).sum(axis=0))[None, :]
        chosen = np.argmax((x.T @ f) / np.where(scale > 0, scale, np.inf), axis=1)
    left = np.empty_like(stocks)
    for fund in np.unique(chosen):
        cols = [np.ones_like(market), market] + ([funds[:, fund]] if fund >= 0 else [])
        design, own = np.column_stack(cols), chosen == fund
        fit = np.linalg.lstsq(design, stocks[:, own], rcond=None)[0]
        left[:, own] = stocks[:, own] - design @ fit
    formed = left[-11:]
    spread = formed.std(axis=0, ddof=1)
    return np.where(spread > 1e-12, formed.sum(axis=0) / np.where(spread > 0, spread, 1), np.nan)


def residual_momentum(p: object) -> pd.DataFrame:
    """Momentum that market and sector do not explain, after Blitz, Huij and Martens (2011).

    Each month: 36 monthly returns, t - 37 to t - 2, are fitted on the mean return of all stocks of
    the panel and on one sector fund, the one with the highest correlation over the same months.
    The value is the sum of the residuals of t - 12 to t - 2 over their standard deviation. No
    sector name is read, because the names we have are today's. No sector fund held: market alone.
    """
    returns = month_closes(p.close).pct_change(fill_method=None)
    held = bars_store.load_panel(symbols=SECTOR_FUNDS).close
    funds = pd.DataFrame(index=returns.index)
    if len(held.columns):
        funds = month_closes(held).pct_change(fill_method=None).reindex(returns.index)
    market = returns.mean(axis=1)
    found = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for t in range(RESIDUAL_MONTHS + 2, len(returns)):
        rows = slice(t - RESIDUAL_MONTHS - 1, t - 1)
        window, sector = returns.iloc[rows], funds.iloc[rows]
        whole = window.columns[window.notna().all()]
        if not len(whole):
            continue
        near = sector.loc[:, sector.notna().all()].to_numpy()
        value = _month_residual(window[whole].to_numpy(), market.iloc[rows].to_numpy(), near)
        found.loc[returns.index[t], whole] = value
    return to_days(found, p.close.index)
