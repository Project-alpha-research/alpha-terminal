"""The volatility reading: each market's realised volatility now, against its own last three years.

Where each idea comes from: realised volatility is the sample standard deviation of daily log
changes, annualised by the square root of the bars in a year. This is a reading of the past, not an
implied volatility (that is per option chain at LSE, not per market) and not a forecast.

Why it is built this way: a bare volatility figure says little, since markets differ in how much
they swing. The percentile asks the useful question: is this market calm or wild for itself? Each
market is read on its own closes and its own year (252 or 365 bars), never against another class,
and the percentile waits for a full year of volatility values before it answers. The state words
are fixed edges on the percentile, a way to read the number, not a rule that blocks anything.

Every value at bar t uses only bars up to t (a trailing window ending today), so a later bar never
moves an earlier value.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from alpha_terminal.home.bars import Panel, bars_per_year

RV_BARS = 21
HISTORY_YEARS = 3
# Percentiles where the state steps up: below 20 low, 20 to 80 normal, 80 to 95 high, 95 up extreme.
STATE_EDGES = (20.0, 80.0, 95.0)
STATE_WORDS = {1: "low", 2: "normal", 3: "high", 4: "extreme"}


def realised_vol(p: pd.Series, asset_class: str = "stock") -> pd.Series:
    """Annualised sample standard deviation of the last 21 log changes, as a fraction."""
    daily = np.log(p).diff().rolling(RV_BARS, min_periods=RV_BARS).std()
    return daily * np.sqrt(bars_per_year(asset_class))


def _share_at_or_below_last(window: np.ndarray) -> float:
    last = window[-1]
    if np.isnan(last):
        return np.nan
    known = window[~np.isnan(window)]
    return 100.0 * np.count_nonzero(known <= last) / known.size


def vol_percentile(rv: pd.Series, asset_class: str = "stock") -> pd.Series:
    """Share of the last three years' values (today included) at or below today's, from 0 to 100."""
    year = bars_per_year(asset_class)
    return rv.rolling(HISTORY_YEARS * year, min_periods=year).apply(
        _share_at_or_below_last, raw=True
    )


def vol_state(pct: pd.Series) -> pd.Series:
    """1 low, 2 normal, 3 high, 4 extreme; NaN where the percentile is NaN."""
    code = 1 + sum((pct >= edge).astype(float) for edge in STATE_EDGES)
    return code.where(pct.notna())


def volatility_tables(panel: Panel, done: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    index = panel.close.index
    ann, pct, state = {}, {}, {}
    for symbol in panel.close.columns:
        asset_class = panel.classes[symbol]
        rv = realised_vol(panel.series("close", symbol), asset_class)
        percentile = vol_percentile(rv, asset_class)
        ann[symbol] = (100 * rv).reindex(index)
        pct[symbol] = percentile.reindex(index)
        state[symbol] = vol_state(percentile).reindex(index)
    columns = panel.close.columns
    return {
        "alpha_vol_ann": pd.DataFrame(ann, index=index, columns=columns),
        "alpha_vol_pct": pd.DataFrame(pct, index=index, columns=columns),
        "alpha_vol_state": pd.DataFrame(state, index=index, columns=columns),
    }
