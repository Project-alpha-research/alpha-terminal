"""The momentum reading: momentum and reversal ranked inside each asset class, and a crash flag.

Where each idea comes from:
- Momentum is the "12 minus 1" return of Jegadeesh and Titman (1993): the return from twelve
  months ago to one month ago. The last month is skipped because it tends to reverse, which is
  the reversal reading here (minus the last month's return).
- The crash flag is the momentum-crash condition of Daniel and Moskowitz (2016): momentum
  strategies crash after a market has fallen over the past two years and then turns volatile.
  The flag here is per market, not on a market index: each market uses its own 24-month return
  and its own volatility. It is a reading, not a trading rule.

Why it is built this way: both returns are divided by the market's own 3-month volatility so
markets with different swings compare. A rank runs only inside a class (stocks against stocks,
crypto against crypto), because a stock and a coin do not share a month or a year (21 and 252 bars
against 30 and 365), and a class with fewer than `RANK_MIN_MARKETS` markets has no meaningful rank.
Ranks use one row of the union index at a time, so a stock is never ranked on a day it did not
trade (a crypto-only weekend row).

Every value at bar t uses only bars up to t (shifts into the past and trailing windows), so a later
bar never moves an earlier value. Bars are positions of the market's own closes, not dates.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from alpha_terminal.markets.bars import Panel, bars_per_month, bars_per_year

# The table names as the owner reads them in My Data.
TITLES = {
    "alpha_mom_rank": "Home: momentum rank",
    "alpha_rev_rank": "Home: reversal rank",
    "alpha_crash": "Home: crash flag",
}
RANK_MIN_MARKETS = 3
CRASH_QUANTILE = 0.8
# The volatility window is three months; the crash test compares it with the last three years.
VOL_MONTHS = 3
CRASH_RETURN_YEARS = 2
CRASH_HISTORY_YEARS = 3


def momentum(p: pd.Series, asset_class: str = "stock") -> pd.Series:
    month, year = bars_per_month(asset_class), bars_per_year(asset_class)
    return p.shift(month) / p.shift(year) - 1


def reversal(p: pd.Series, asset_class: str = "stock") -> pd.Series:
    return -(p / p.shift(bars_per_month(asset_class)) - 1)


def vol(p: pd.Series, asset_class: str = "stock") -> pd.Series:
    """Annualised sample standard deviation of the last three months of log changes."""
    window = VOL_MONTHS * bars_per_month(asset_class)
    daily = np.log(p).diff().rolling(window, min_periods=window).std()
    return daily * np.sqrt(bars_per_year(asset_class))


def scaled(value: pd.Series, volatility: pd.Series) -> pd.Series:
    return value / volatility.where(volatility > 0)


def crash_flag(p: pd.Series, asset_class: str = "stock") -> pd.Series:
    """1.0 when the 24-month return is below zero and volatility tops its own 80th percentile."""
    year = bars_per_year(asset_class)
    own = vol(p, asset_class)
    two_year = p / p.shift(CRASH_RETURN_YEARS * year) - 1
    high = own.rolling(CRASH_HISTORY_YEARS * year, min_periods=year).quantile(CRASH_QUANTILE)
    on = (two_year < 0) & (own > high)
    return on.astype(float).where(two_year.notna() & own.notna() & high.notna())


def class_rank(values: pd.DataFrame, classes: Mapping[str, str]) -> pd.DataFrame:
    """0 to 100 inside each class, row by row; NaN for a class with too few markets that row."""
    ranks = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for asset_class in dict.fromkeys(classes[s] for s in values.columns):
        members = [s for s in values.columns if classes[s] == asset_class]
        group = values[members]
        count = group.notna().sum(axis=1)
        position = group.rank(axis=1, method="average", ascending=True)
        spread = (count - 1).where(count >= RANK_MIN_MARKETS)
        ranks[members] = (100 * (position.sub(1)).div(spread, axis=0)).to_numpy()
    return ranks


def momentum_tables(panel: Panel, done: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    index = panel.close.index
    mom, rev, crash = {}, {}, {}
    for symbol in panel.close.columns:
        asset_class = panel.classes[symbol]
        p = panel.series("close", symbol)
        own = vol(p, asset_class)
        mom[symbol] = scaled(momentum(p, asset_class), own).reindex(index)
        rev[symbol] = scaled(reversal(p, asset_class), own).reindex(index)
        crash[symbol] = crash_flag(p, asset_class).reindex(index)
    frames = (pd.DataFrame(x, index=index, columns=panel.close.columns) for x in (mom, rev, crash))
    mom_frame, rev_frame, crash_frame = frames
    return {
        "alpha_mom_rank": class_rank(mom_frame, panel.classes),
        "alpha_rev_rank": class_rank(rev_frame, panel.classes),
        "alpha_crash": crash_frame,
    }
