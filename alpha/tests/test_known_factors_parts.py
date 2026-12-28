"""The split, the momentum basket and the days of `known_factors`, on series worked out by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.known_factors import parts, report
from alpha_terminal.known_factors.split import split, split_until_it_fits


def days(size: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=size)


# --- the split -------------------------------------------------------------------------------


def planted() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.random.default_rng(1)
    spy, mom = r.normal(0.0004, 0.011, 2520), r.normal(0.0001, 0.006, 2520)
    return spy, mom, r.normal(0, 0.002, 2520)


def test_planted_slopes_and_what_the_parts_earned() -> None:
    spy, mom, extra = planted()
    strategy = 0.8 * spy + 0.3 * mom
    found = split(strategy, np.column_stack([spy, mom]), ["SPY", "Mom"], 252)
    assert [p["slope"] for p in found["parts"]] == pytest.approx([0.8, 0.3], abs=1e-9)
    assert found["left"] == pytest.approx(0, abs=1e-9)
    earned = [100 * p["earned"] for p in found["parts"]]
    assert earned == pytest.approx([5.574, -0.053], abs=1e-3)
    assert 100 * found["total"] == pytest.approx(5.521, abs=1e-3)
    noisy = split(strategy + extra, np.column_stack([spy, mom]), ["SPY", "Mom"], 252)
    assert [p["slope"] for p in noisy["parts"]] == pytest.approx([0.8, 0.3], abs=0.02)
    low, high = noisy["range"]
    assert low < 0 < high
    assert (100 * low, 100 * high) == pytest.approx((-1.5, 2.4), abs=0.06)


def test_a_part_that_repeats_another_is_named_and_left_out() -> None:
    spy, _, extra = planted()
    table = pd.DataFrame({"run": spy + extra, "SPY": spy, "twin": spy})
    found, gone = split_until_it_fits(table, 252)
    assert [p["name"] for p in found["parts"]] == ["SPY"]
    ((name, reason),) = gone
    assert name == "twin" and "collinear" in reason


# --- the momentum basket ---------------------------------------------------------------------


def risers(size: int = 420, rate: float = 0.002) -> pd.DataFrame:
    """21 stocks: 7 rise 0.2% a day and 14 stand still."""
    index = days(size)
    rising = 100 * (1 + rate) ** np.arange(size)
    names = {f"R{k}": rising for k in range(7)} | {
        f"F{k:02d}": np.full(size, 50.0) for k in range(14)
    }
    return pd.DataFrame(names, index=index)


def test_the_basket_by_hand() -> None:
    found = parts.momentum_basket(risers()).dropna()
    first = found.index[0]
    assert (
        first.day <= 3
        and first == found[found.index.to_period("M") == first.to_period("M")].index[0]
    )
    assert found.iloc[0] == pytest.approx(0.002 - 0.002 / 3, abs=1e-12)
    # On day 5 the risers weigh 7 x 1.002^4 of 7 x 1.002^4 + 14.
    grown = 7 * 1.002**4
    assert found.iloc[4] == pytest.approx(0.002 * (1 - grown / (grown + 14)), abs=1e-12)
    assert found.iloc[4] < found.iloc[0]
    # A new month starts with equal values again.
    later = found[found.index.to_period("M") == first.to_period("M") + 1]
    assert later.iloc[0] == pytest.approx(found.iloc[0], abs=1e-12)


def test_the_ranks_skip_the_last_month_and_need_twenty_stocks() -> None:
    close = risers()
    assert parts.momentum_basket(close.iloc[:, :19]).isna().all()
    assert parts.momentum_basket(close.iloc[:, :20]).notna().any()
    month_ends = close.index.to_series().groupby(close.index.to_period("M")).max()
    # The first month with 252 bars before its last day is the first that ranks.
    ranked = next(end for end in month_ends if close.index.get_loc(end) >= 252)
    first = parts.momentum_basket(close).dropna().index[0]
    assert first == close.index[close.index.get_loc(ranked) + 1]


def test_a_jump_in_the_last_month_moves_no_rank() -> None:
    close = risers()
    end = close.index[close.index < "2021-03-01"][-1]
    late = close.copy()
    at = close.index.get_loc(end)
    late.iloc[at - 20 : at + 1, 20] *= 3  # a stock that stood still, up in the last 21 bars alone
    assert parts.monthly_picks(late)[end] == parts.monthly_picks(close)[end]
    late.iloc[at - 21, 20] *= 3  # one bar earlier counts
    assert "F13" in parts.monthly_picks(late)[end][0]


def test_a_stock_without_a_price_is_not_ranked_and_one_that_loses_it_is_held() -> None:
    close = risers()
    first = parts.momentum_basket(close).dropna().index[0]
    at = close.index.get_loc(first)
    gone = close.copy()
    gone.iloc[at - 1, 20] = np.nan
    assert len(parts.monthly_picks(gone)[close.index[at - 1]][1]) == 20
    # A riser without a price from the second day on stands still: 6 of the 7 still rise.
    gone = close.copy()
    gone.iloc[at + 1 :, 0] = np.nan
    day = parts.momentum_basket(gone).iloc[at + 1]
    assert day == pytest.approx(0.002 * (6 / 7 - 6 * 1.002 / (7 * 1.002 + 14)), abs=1e-12)


def test_later_prices_change_no_weight_of_the_next_month() -> None:
    rng = np.random.default_rng(3)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (420, 24)), axis=0)), index=days(420)
    ).rename(columns=str)
    end = close.index[close.index < "2021-03-01"][-1]
    changed = close.copy()
    changed.loc[changed.index > end] *= rng.uniform(0.5, 2, (int((close.index > end).sum()), 24))
    before, after = parts.monthly_picks(close), parts.monthly_picks(changed)
    assert before[end] == after[end] and before[end] is not None
    one, two = parts.momentum_basket(close), parts.momentum_basket(changed)
    assert one[:end].equals(two[:end]) and not one.equals(two)


# --- the days --------------------------------------------------------------------------------


def test_a_coins_weekend_is_in_its_next_day_with_spy() -> None:
    index = pd.date_range("2024-01-05", "2024-01-09")  # Friday to Tuesday
    coin = pd.Series([np.nan, 0.01, 0.01, 0.01, 0.02], index=index)
    shared = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    found = parts.onto(shared, coin)
    assert found.tolist() == pytest.approx([1.01**3 - 1, 0.02])
    assert found.index.tolist() == list(shared[1:])


def test_a_day_with_no_value_never_counts_as_a_day_that_stood_still() -> None:
    index = days(4)
    hole = pd.Series([0.0, 0.01, np.nan, 0.01], index=index)
    assert parts.onto(index, hole).isna().tolist() == [False, True, False]
    assert parts.onto(index, hole.iloc[:2]).isna().tolist() == [False, True, True]


def test_only_whole_months_count() -> None:
    index = pd.bdate_range("2020-01-15", "2020-05-20")
    returns = pd.Series(0.001, index=index[1:])
    found = parts.whole_months(returns, index[0])
    assert [str(m) for m in found.index] == ["2020-02", "2020-03", "2020-04"]
    assert found["2020-02"] == pytest.approx(1.001 ** int((index.month == 2).sum()) - 1)


def test_a_share_that_rounds_to_nothing_has_no_minus() -> None:
    assert [report._share(v) for v in (-0.004, 0.004, -0.06, 1.2)] == ["0%", "0%", "-6%", "120%"]
