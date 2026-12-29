"""The Home volatility reading: cases 1-8 of the home-volatility order.

The expected values come from plain formulas on numpy arrays (`numpy.std(ddof=1)`, slices, counts),
not from pandas `rolling`, so a slip in the pandas calls of `volatility.py` shows up as a
difference.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.home.bars import Panel
from alpha_terminal.home.volatility import (
    HISTORY_YEARS,
    RV_BARS,
    STATE_EDGES,
    STATE_WORDS,
    realised_vol,
    vol_percentile,
    vol_state,
    volatility_tables,
)


def s_prices(g: float, a: float, n: int, *, crypto: bool = False) -> pd.Series:
    """log p[t] = g t + a (-1)^t."""
    t = np.arange(n)
    days = (
        pd.date_range(end="2026-12-04", periods=n)
        if crypto
        else pd.bdate_range(end="2026-12-04", periods=n)
    )
    return pd.Series(np.exp(g * t + a * (-1.0) ** t), index=days)


def series_of(values: list[float] | np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(end="2026-12-04", periods=len(values)))


def panel_of(markets: dict[str, tuple[str, pd.Series]]) -> Panel:
    index = pd.DatetimeIndex([])
    for _, close in markets.values():
        index = index.union(close.index)
    close = pd.DataFrame({s: c.reindex(index) for s, (_, c) in markets.items()}, index=index)
    return Panel(close, close, close, close, {s: k for s, (k, _) in markets.items()})


# --- cases 1, 2: the annualised volatility against plain numpy ---------------------------------


def test_1_a_stock_month_of_volatility_is_annualised_with_252() -> None:
    p = s_prices(0.0005, 0.01, 400)
    want = np.std(np.diff(np.log(p.to_numpy()))[-21:], ddof=1) * math.sqrt(252)
    assert realised_vol(p, "stock").iloc[-1] == pytest.approx(want, abs=1e-12)
    assert RV_BARS == 21


def test_2_a_crypto_market_is_annualised_with_365() -> None:
    p = s_prices(0.0005, 0.01, 400, crypto=True)
    want = np.std(np.diff(np.log(p.to_numpy()))[-21:], ddof=1) * math.sqrt(365)
    assert realised_vol(p, "crypto").iloc[-1] == pytest.approx(want, abs=1e-12)


def test_the_volatility_is_nan_until_21_changes_exist() -> None:
    rv = realised_vol(s_prices(0.0005, 0.01, 400), "stock")
    assert rv.iloc[:21].isna().all()  # position 0 has no change; 21 changes end at position 21
    assert not math.isnan(rv.iloc[21])


# --- cases 3 to 5: the percentile against the market's own last three years --------------------


def test_3_a_rising_volatility_is_at_the_top_once_a_year_of_it_exists() -> None:
    pct = vol_percentile(series_of(np.arange(800, dtype=float)), "stock")
    assert pct.iloc[:251].isna().all()
    assert (pct.iloc[251:] == 100.0).all()


def test_4_a_falling_volatility_is_only_above_itself() -> None:
    pct = vol_percentile(series_of(np.arange(800, 0, -1, dtype=float)), "stock")
    assert pct.iloc[-1] == pytest.approx(100 * 1 / 756)
    assert HISTORY_YEARS == 3


def test_5_a_value_in_the_middle_counts_the_values_at_or_below_it() -> None:
    values = np.tile([1.0, 2.0, 3.0, 4.0], 200)
    assert values[-1] == 4.0
    values = np.append(values[:-1], 2.0)
    pct = vol_percentile(series_of(values), "stock")
    last_756 = values[-756:]
    assert pct.iloc[-1] == pytest.approx(100 * np.sum(last_756 <= 2.0) / 756)


def test_the_percentile_counts_only_the_values_that_exist() -> None:
    values = np.arange(300, dtype=float)
    values[:40] = np.nan  # a volatility has no value for its first bars
    pct = vol_percentile(series_of(values), "stock")
    # 260 values exist at the last position, 252 or more, so it has an answer; 259 at the one before
    assert pct.iloc[-1] == 100.0
    assert pct.iloc[:40].isna().all()
    assert pct.iloc[40:291].isna().all()  # fewer than 252 values so far
    assert pct.iloc[291:].eq(100.0).all()


def test_the_percentile_of_a_crypto_market_uses_365_bars_a_year() -> None:
    values = series_of(np.arange(800, dtype=float))
    pct = vol_percentile(values, "crypto")
    assert pct.iloc[:364].isna().all()
    assert pct.iloc[364] == 100.0


@pytest.mark.parametrize(("asset_class", "year"), [("stock", 252), ("crypto", 365)])
def test_the_percentile_equals_a_plain_count_with_ties_and_gaps(
    asset_class: str, year: int
) -> None:
    rng = np.random.default_rng(7)
    values = np.round(rng.random(1800), 2)
    values[rng.choice(1800, 180, replace=False)] = np.nan
    want = np.full(1800, np.nan)
    for t, today in enumerate(values):
        window = values[max(0, t + 1 - 3 * year) : t + 1]
        known = window[~np.isnan(window)]
        if not np.isnan(today) and known.size >= year:
            want[t] = 100 * np.sum(known <= today) / known.size
    got = vol_percentile(series_of(values), asset_class).to_numpy()
    assert np.isfinite(want).sum() > 1000
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9, equal_nan=True)


# --- case 6: the state words -------------------------------------------------------------------


def test_6_the_state_follows_the_percentile_edges() -> None:
    pct = pd.Series([0, 19.99, 20, 79.99, 80, 94.99, 95, 100, np.nan], dtype=float)
    got = vol_state(pct)
    assert got.iloc[:8].tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    assert math.isnan(got.iloc[8])
    assert STATE_EDGES == (20.0, 80.0, 95.0)
    assert STATE_WORDS == {1: "low", 2: "normal", 3: "high", 4: "extreme"}


# --- case 7: each market on its own dates ------------------------------------------------------


def test_7_a_market_has_no_value_on_a_row_that_is_not_its_date() -> None:
    long_one = s_prices(0.0005, 0.01, 400)
    short_one = s_prices(0.0005, 0.02, 400).iloc[100:]  # 300 bars, a later start
    tables = volatility_tables(panel_of({"L": ("stock", long_one), "M": ("stock", short_one)}), {})
    assert list(tables) == ["alpha_vol_ann", "alpha_vol_pct", "alpha_vol_state"]
    off_dates = long_one.index.difference(short_one.index)
    assert len(off_dates) == 100
    for frame in tables.values():
        assert len(frame) == 400
        assert frame.loc[off_dates, "M"].isna().all()
    # its own volatility sits on its own dates, in percent
    own = np.diff(np.log(short_one.to_numpy()))[-21:]
    want = np.std(own, ddof=1) * math.sqrt(252) * 100
    assert tables["alpha_vol_ann"]["M"].iloc[-1] == pytest.approx(want, abs=1e-10)
    assert not math.isnan(tables["alpha_vol_pct"]["M"].iloc[-1])
    assert tables["alpha_vol_state"]["M"].iloc[-1] in (1, 2, 3, 4)


def test_a_stock_and_a_crypto_market_each_use_their_own_dates_and_their_own_year() -> None:
    stock = s_prices(0.0005, 0.01, 600)  # business days only
    crypto = s_prices(0.0003, 0.02, 800, crypto=True)  # every day, so the index has weekends
    panel = panel_of({"S": ("stock", stock), "C": ("crypto", crypto)})
    tables = volatility_tables(panel, {})
    ann, pct = tables["alpha_vol_ann"], tables["alpha_vol_pct"]

    weekend = panel.close.index[panel.close.index.day_of_week >= 5]
    assert len(weekend) > 0
    for frame in tables.values():
        assert frame.loc[weekend, "S"].isna().all()
    last_weekday = stock.index[-1]
    assert not math.isnan(ann.loc[last_weekday, "S"])

    for symbol, closes, factor in (("S", stock, 252), ("C", crypto, 365)):
        want = np.std(np.diff(np.log(closes.to_numpy()))[-21:], ddof=1) * math.sqrt(factor) * 100
        assert ann[symbol].dropna().iloc[-1] == pytest.approx(want, abs=1e-10)

    # 21 changes end at position 21 of a market's own bars; a year of volatilities (252 or 365) ends
    # 251 or 364 bars later
    assert pct["S"].dropna().index[0] == stock.index[21 + 251]
    assert pct["C"].dropna().index[0] == crypto.index[21 + 364]


# --- case 8: no look-ahead ---------------------------------------------------------------------

LATER_BARS = 20


def test_8_a_later_change_does_not_move_an_earlier_row() -> None:
    kinds = {"A": 0.01, "B": 0.015, "C": 0.02}
    markets = {s: ("stock", s_prices(0.0005, a, 800)) for s, a in kinds.items()}
    changed = {}
    for symbol, (kind, close) in markets.items():
        later = close.copy()
        later.iloc[-LATER_BARS:] = later.iloc[-LATER_BARS:] * 1.25
        changed[symbol] = (kind, later)
    cut = markets["A"][1].index[-LATER_BARS]
    before = volatility_tables(panel_of(markets), {})
    after = volatility_tables(panel_of(changed), {})
    for name in before:
        pd.testing.assert_frame_equal(
            before[name].loc[: cut - pd.Timedelta(days=1)],
            after[name].loc[: cut - pd.Timedelta(days=1)],
        )
        # The change is real: the tables move from the cut on, so the check above can fail.
        assert not before[name].loc[cut:].equals(after[name].loc[cut:]), name
