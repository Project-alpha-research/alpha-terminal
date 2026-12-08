"""The Home momentum reading: cases 1-12 of the home-momentum order.

The expected values come from plain formulas on numpy arrays (indexing, `numpy.std(ddof=1)`,
`numpy.quantile`), not from pandas `shift` or `rolling`, so a slip in the pandas calls of
`momentum.py` shows up as a difference.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.home.bars import Panel
from alpha_terminal.home.momentum import (
    CRASH_QUANTILE,
    RANK_MIN_MARKETS,
    class_rank,
    crash_flag,
    momentum,
    momentum_tables,
    reversal,
    vol,
)

STOCK_DAYS = pd.bdate_range(end="2026-12-04", periods=600)


def s_prices(g: float, a: float, n: int, *, crypto: bool = False) -> pd.Series:
    """The order's fixture S(g, a, n): log p[t] = g t + a (-1)^t."""
    t = np.arange(n)
    values = np.exp(g * t + a * (-1.0) ** t)
    days = (
        pd.date_range(end="2026-12-04", periods=n)
        if crypto
        else pd.bdate_range(end="2026-12-04", periods=n)
    )
    return pd.Series(values, index=days)


def crash_prices(drift: float, a_of_t, n: int = 700) -> pd.Series:
    t = np.arange(n)
    a = np.array([a_of_t(i) for i in t])
    days = pd.bdate_range(end="2026-12-04", periods=n)
    return pd.Series(np.exp(drift * t + a * (-1.0) ** t), index=days)


def panel_of(markets: dict[str, tuple[str, pd.Series]]) -> Panel:
    index = pd.DatetimeIndex([])
    for _, close in markets.values():
        index = index.union(close.index)
    close = pd.DataFrame({s: c.reindex(index) for s, (_, c) in markets.items()}, index=index)
    return Panel(close, close, close, close, {s: k for s, (k, _) in markets.items()})


def four_stocks(n: int = 600) -> dict[str, tuple[str, pd.Series]]:
    gs = (0.0005, 0.001, 0.0015, 0.002)
    return {f"S{i}": ("stock", s_prices(g, 0.01, n)) for i, g in enumerate(gs)}


# --- cases 1, 10: the formulas against plain numpy ---------------------------------------------


def test_1_momentum_reversal_and_vol_equal_the_plain_formulas() -> None:
    p = s_prices(0.001, 0.01, 600)
    v = p.to_numpy()
    assert momentum(p, "stock").iloc[-1] == pytest.approx(v[-1 - 21] / v[-1 - 252] - 1, abs=1e-12)
    assert reversal(p, "stock").iloc[-1] == pytest.approx(-(v[-1] / v[-1 - 21] - 1), abs=1e-12)
    want_vol = np.std(np.diff(np.log(v))[-63:], ddof=1) * math.sqrt(252)
    assert vol(p, "stock").iloc[-1] == pytest.approx(want_vol, abs=1e-12)


def test_10_a_crypto_month_is_30_bars_and_its_year_365() -> None:
    p = s_prices(0.01, 0.01, 800, crypto=True)
    v = p.to_numpy()
    assert momentum(p, "crypto").iloc[-1] == pytest.approx(v[-1 - 30] / v[-1 - 365] - 1, abs=1e-12)
    want_vol = np.std(np.diff(np.log(v))[-90:], ddof=1) * math.sqrt(365)
    assert vol(p, "crypto").iloc[-1] == pytest.approx(want_vol, abs=1e-12)


def test_vol_is_nan_before_three_months_and_a_flat_market_has_no_scaled_reading() -> None:
    p = s_prices(0.001, 0.01, 600)
    assert vol(p, "stock").iloc[:63].isna().all()
    assert not math.isnan(vol(p, "stock").iloc[63])
    flat = pd.Series(100.0, index=STOCK_DAYS)
    tables = momentum_tables(panel_of({"F": ("stock", flat)}), {})
    assert tables["alpha_mom_rank"]["F"].isna().all()


# --- cases 2 to 5: ranks inside a class --------------------------------------------------------


def test_2_stocks_are_ranked_by_scaled_momentum_and_reversal() -> None:
    tables = momentum_tables(panel_of(four_stocks()), {})
    mom = tables["alpha_mom_rank"].iloc[-1]
    rev = tables["alpha_rev_rank"].iloc[-1]
    assert mom.to_numpy() == pytest.approx([0, 100 / 3, 200 / 3, 100], abs=1e-9)
    assert rev.to_numpy() == pytest.approx([100, 200 / 3, 100 / 3, 0], abs=1e-9)


def test_3_one_crypto_market_is_not_ranked_and_does_not_move_the_stocks() -> None:
    markets = {**four_stocks(), "BTC/USD": ("crypto", s_prices(0.01, 0.01, 800, crypto=True))}
    tables = momentum_tables(panel_of(markets), {})
    mom = tables["alpha_mom_rank"].iloc[-1]
    assert mom[["S0", "S1", "S2", "S3"]].to_numpy() == pytest.approx(
        [0, 100 / 3, 200 / 3, 100], abs=1e-9
    )
    assert math.isnan(mom["BTC/USD"])
    assert math.isnan(tables["alpha_rev_rank"].iloc[-1]["BTC/USD"])


def test_a_stock_is_not_ranked_on_a_crypto_weekend_row() -> None:
    markets = {**four_stocks(), "BTC/USD": ("crypto", s_prices(0.01, 0.01, 800, crypto=True))}
    ranks = momentum_tables(panel_of(markets), {})["alpha_mom_rank"]
    saturday = pd.Timestamp("2026-11-28")
    assert saturday.day_of_week == 5
    assert ranks.loc[saturday, ["S0", "S1", "S2", "S3"]].isna().all()


def test_4_two_markets_in_a_class_are_not_ranked() -> None:
    markets = dict(list(four_stocks().items())[:2])
    tables = momentum_tables(panel_of(markets), {})
    assert tables["alpha_mom_rank"].isna().all().all()
    assert tables["alpha_rev_rank"].isna().all().all()
    assert RANK_MIN_MARKETS == 3


def test_5_equal_values_share_the_average_rank() -> None:
    values = pd.DataFrame({"A": [5.0], "B": [5.0], "C": [1.0]})
    ranks = class_rank(values, {"A": "stock", "B": "stock", "C": "stock"})
    assert ranks.iloc[0].to_numpy() == pytest.approx([75, 75, 0])


def test_class_rank_counts_only_the_markets_that_have_a_value_that_row() -> None:
    values = pd.DataFrame(
        {"A": [1.0, 1.0], "B": [2.0, 2.0], "C": [3.0, np.nan], "D": [9.0, 9.0]},
        index=[0, 1],
    )
    ranks = class_rank(values, {"A": "stock", "B": "stock", "C": "stock", "D": "crypto"})
    assert ranks.loc[0, ["A", "B", "C"]].to_numpy() == pytest.approx([0, 50, 100])
    assert ranks.loc[1, ["A", "B", "C"]].isna().all()  # two stocks are left: too few
    assert ranks["D"].isna().all()


# --- cases 6 to 9: the crash flag --------------------------------------------------------------


def calm_then_wild(i: int) -> float:
    return 0.005 if i < 640 else 0.03


def test_6_a_falling_market_with_a_jump_in_volatility_has_the_crash_flag_on() -> None:
    p = crash_prices(-0.002, calm_then_wild)
    assert crash_flag(p, "stock").iloc[-1] == 1.0
    assert CRASH_QUANTILE == 0.8


def test_7_a_rising_market_has_it_off_even_when_volatility_jumps() -> None:
    p = crash_prices(0.002, calm_then_wild)
    assert crash_flag(p, "stock").iloc[-1] == 0.0


def test_8_a_falling_market_whose_volatility_falls_has_it_off() -> None:
    p = crash_prices(-0.002, lambda i: 0.02 - 0.00002 * i)
    assert crash_flag(p, "stock").iloc[-1] == 0.0


def test_the_crash_flag_inputs_match_the_plain_formulas() -> None:
    p = crash_prices(-0.002, calm_then_wild)
    v = p.to_numpy()
    own = vol(p, "stock").to_numpy()
    window = own[-3 * 252 :]
    assert own[-1] > np.nanquantile(window, 0.8)
    assert v[-1] / v[-1 - 2 * 252] - 1 < 0


def test_9_the_flag_is_nan_where_the_two_year_return_or_the_volatility_is_missing() -> None:
    p = crash_prices(-0.002, calm_then_wild)
    flag = crash_flag(p, "stock")
    assert flag.iloc[: 2 * 252].isna().all()  # p.shift(2Y) is NaN there
    assert not math.isnan(flag.iloc[2 * 252 + 100])


# --- case 11: no look-ahead --------------------------------------------------------------------


def test_11_a_later_change_does_not_move_an_earlier_row() -> None:
    markets = four_stocks()
    changed = {}
    for symbol, (kind, close) in markets.items():
        later = close.copy()
        later.iloc[-15:] = later.iloc[-15:] * 1.3
        changed[symbol] = (kind, later)
    cut = markets["S0"][1].index[-15]
    before = momentum_tables(panel_of(markets), {})
    after = momentum_tables(panel_of(changed), {})
    assert list(before) == ["alpha_mom_rank", "alpha_rev_rank", "alpha_crash"]
    for name in before:
        pd.testing.assert_frame_equal(
            before[name].loc[: cut - pd.Timedelta(days=1)],
            after[name].loc[: cut - pd.Timedelta(days=1)],
        )
    # The change is real: it moves the last month's return, so the cut above tests something.
    close = markets["S0"][1]
    assert reversal(changed["S0"][1]).iloc[-1] != reversal(close).iloc[-1]
