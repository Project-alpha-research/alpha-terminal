"""The one reading of the edge hunt. Prices are made up; expected numbers are worked out by hand."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.hunt.reading import (
    CUT,
    SEATS,
    Reading,
    book,
    group_money,
    half,
    match_money,
    part,
    prices,
    rank_money,
    read,
)
from scipy.signal import lfilter


def frame(**columns: list[float]) -> pd.DataFrame:
    return pd.DataFrame({name: np.array(values, dtype=float) for name, values in columns.items()})


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    rng = np.random.default_rng(0)
    days, markets = 1500, 60
    open_ = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, (days, markets)), 0)))
    close = open_ * np.exp(rng.normal(0, 0.005, (days, markets)))
    return SimpleNamespace(
        open=open_, close=close, score=pd.DataFrame(rng.normal(size=(days, markets)))
    )


def test_all_markets_in_equal_parts_leave_nothing(world) -> None:
    every = pd.DataFrame(1 / 60 / 20, world.open.index, world.open.columns)
    found = read(every, world.open, world.close, 20, 0.0, "day")
    assert float(found.gross.abs().max()) <= 1e-15


def test_one_match_by_hand() -> None:
    open_ = frame(a=[10, 10, 11, 12.1, 12.1, 12.1], b=[10] * 6)
    matches = pd.DataFrame({"a": [True] + [False] * 5, "b": [False] * 6})
    money = match_money(matches, 2)
    assert money["a"].tolist() == [0.1, 0, 0, 0, 0, 0]
    gross, traded = book(money, open_, prices(open_, open_), 2)
    # 0.01 shares: +1.00 and +1.10 a share. Bought for 0.10, sold for 0.121.
    assert gross.tolist() == pytest.approx([0.010, 0.011, 0, 0], abs=1e-15)
    assert traded.tolist() == pytest.approx([0.10, 0, 0.121, 0], abs=1e-15)
    after = read(money, open_, open_, 2, 0.10, "average").net
    assert after.tolist() == pytest.approx([0.0099, 0.011, -0.000121, 0], abs=1e-15)


def test_a_day_without_an_open_is_worth_the_close_before_it_and_not_its_own() -> None:
    open_ = frame(a=[10, np.nan, 0, 7])
    assert prices(open_, frame(a=[9, 4, 5, 6]))["a"].tolist() == [10, 9, 4, 7]


def all_in_a(length: int) -> pd.DataFrame:
    money = pd.DataFrame(0.0, range(length), ["a", "b"])
    money.loc[1, "a"] = 1.0
    return money


def test_a_price_that_halves_over_a_missing_day_costs_half() -> None:
    open_ = frame(a=[10, 10, 10, np.nan, 5, 5, 5, 5], b=[10] * 8)
    gross, _ = book(all_in_a(8), open_, prices(open_, open_), 3)
    assert gross.tolist() == pytest.approx([0, 0, -0.5, 0, 0, 0])


def test_a_market_that_ends_is_sold_at_its_last_close() -> None:
    gone = [np.nan] * 4
    open_ = frame(a=[10, 10, 10, 8, *gone], b=[10] * 8)
    close = frame(a=[10, 10, 9, 2, *gone], b=[10] * 8)
    gross, traded = book(all_in_a(8), open_, prices(open_, close), 3)
    assert gross.tolist() == pytest.approx([0, -0.2, -0.6, 0, 0, 0])
    assert traded.tolist() == pytest.approx([0, 1, 0, 0, 0.2, 0])


def test_an_order_without_an_open_is_not_filled_and_the_group_gets_the_same_money() -> None:
    open_ = frame(a=[10, 10, np.nan, 10, 12, 12], b=[10, 10, 10, 11, 11, 11])
    money = pd.DataFrame(0.0, range(6), ["a", "b"])
    money.loc[1, "a"] = 0.5
    assert book(money, open_, prices(open_, open_), 2)[1].sum() == 0
    assert group_money(money, open_, open_).to_numpy().sum() == 0
    money.loc[1, "b"] = 0.25
    group = group_money(money, open_, open_.fillna(10.0))
    assert group.loc[1].tolist() == [0, 0.25]  # only b can be bought at the next open


@pytest.mark.parametrize("against", ["day", "average"])
@pytest.mark.parametrize("kind", ["rank", "when"])
def test_later_days_move_no_earlier_row(world, kind: str, against: str) -> None:
    def series(open_: pd.DataFrame, close: pd.DataFrame, score: pd.DataFrame) -> Reading:
        if kind == "rank":
            money = rank_money(score, 20, 1, close)
        else:
            money = match_money(score > 1.8, 20, close)
        return read(money, open_, close, 20, 0.10, against)

    later = [f.copy() for f in (world.open, world.close, world.score)]
    later[0].iloc[1000:] *= np.linspace(0.5, 2, 60)
    later[1].iloc[1000:] = np.nan
    later[2].iloc[1000:] = 3 - later[2].iloc[1000:]
    first, second = series(world.open, world.close, world.score), series(*later)
    for name in ("net", "gross", "traded", "beside"):
        before, after = getattr(first, name), getattr(second, name)
        # Row 998 is sold at the open of day 1,000, so it is the first that may move.
        np.testing.assert_allclose(before[:998], after[:998], rtol=0, atol=1e-13)
    assert not np.allclose(first.net[998:], second.net[998:], atol=1e-6)


def test_the_account_never_holds_more_than_there_is() -> None:
    days, markets = 300, 100
    crowd = pd.DataFrame(False, range(days), range(markets))
    crowd.iloc[10] = True
    crowd.iloc[12, :3] = True
    crowd.iloc[30, 50] = True
    crowd.iloc[40, 5] = True
    found = match_money(crowd, 20)
    assert found.iloc[10].sum() == pytest.approx(1)
    assert found.iloc[12].sum() == 0  # nothing is free
    assert found.iloc[30, 50] == pytest.approx(1 / SEATS)  # 20 days later all of it is free
    assert found.iloc[40, 5] == pytest.approx(1 / SEATS)
    many = pd.DataFrame(np.random.default_rng(1).random((days, markets)) > 0.98)
    held = match_money(many, 20).rolling(20, min_periods=1).sum()
    assert held.sum(axis=1).max() <= 1 + 1e-9
    assert held.max().max() <= 1 / SEATS + 1e-9  # also a name that matches again
    ranked = rank_money(pd.DataFrame(np.random.default_rng(2).random((days, markets))), 20, 0)
    assert ranked.rolling(20, min_periods=1).sum().sum(axis=1).max() <= 1 + 1e-9


def test_a_constant_value_does_not_hold_the_end_of_the_alphabet() -> None:
    same = pd.DataFrame(0.0, range(3), list("ABCDEFGHI"))
    chosen = {tuple(same.columns[rank_money(same, 1, seed).iloc[0] > 0]) for seed in range(20)}
    assert all(len(names) == 3 for names in chosen)
    assert len(chosen) > 10
    assert set("ABC") & {name for names in chosen for name in names}


def test_a_ranking_needs_nine_markets_and_a_close() -> None:
    values = pd.DataFrame([[float(i) for i in range(9)]] * 3)
    values.iloc[1, 0] = np.nan
    money = rank_money(values, 5, 0)
    assert money.iloc[0].tolist() == pytest.approx([0] * 6 + [1 / 15] * 3)
    assert money.iloc[1].sum() == 0
    close = values * 0 + 10
    close.iloc[2, 8] = np.nan
    assert rank_money(values, 5, 0, close).iloc[2].sum() == 0
    values.iloc[0, 8] = np.inf  # an endless value is no value
    assert rank_money(values, 5, 0).iloc[0].sum() == 0


def test_the_figures_of_a_year() -> None:
    index = pd.bdate_range("2020-01-01", periods=505)
    ones = pd.Series(1.0, index=index)
    found = Reading(ones, ones * 0.0004, ones * 0.02, ones).figures()
    year = 504 * 365.25 / (index[-1] - index[0]).days
    assert found["before"] == pytest.approx(0.0004 * year)
    assert found["trips"] == pytest.approx(0.01 * year)
    assert found["low_cost"] == pytest.approx((0.0004 - 0.00002) * year)
    assert found["high_cost"] == pytest.approx((0.0004 - 0.0001) * year)
    assert found["days"] == 505
    assert Reading(ones, ones, ones, ones).cut(index[500]).figures()["days"] == 5
    empty = ones.iloc[:0]
    assert Reading(empty, empty, empty, empty).figures()["before"] == 0.0


def test_the_two_parts_of_a_panel() -> None:
    names = [f"M{i}" for i in range(40)]
    index = pd.bdate_range("2022-06-01", periods=300)
    table = pd.DataFrame(1.0, index, names)
    panel = SimpleNamespace(
        **dict.fromkeys(("open", "high", "low", "close", "volume"), table),
        markets=tuple(SimpleNamespace(symbol=name) for name in names),
    )
    search, look = part(panel, "search", True), part(panel, "look", True)
    assert search.close.index[-1] <= CUT < look.close.index[-1]
    assert set(search.close) | set(look.close) == set(names)
    assert not set(search.close) & set(look.close)
    assert [m.symbol for m in search.markets] == list(search.volume)
    assert look.close.index[0] == index[0]  # a signal needs the days before
    assert list(part(panel, "look", False).close) == names
    assert len(panel.close) == 300  # the panel that was given stays whole
    with pytest.raises(ValueError, match='"search" or "look"'):
        part(panel, "all", True)


def test_the_half_of_a_market_is_the_same_in_every_program() -> None:
    names = ["AAPL", "SPY", "BTC/USD", "MSFT", "KO", "XOM"]
    code = f"from alpha_terminal.hunt.reading import half; print([half(n) for n in {names}])"
    answers = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
        for _ in range(2)
    }
    assert answers == {f"{[half(name) for name in names]}\n"}


def test_the_reading_loads_no_statsmodels() -> None:
    code = "import sys, alpha_terminal.hunt.reading; print('statsmodels' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout == "False\n", done.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("alpha_terminal.research.rank_book") is None,
    reason="the account of order rank-account is not in this branch",
)
def test_the_same_choices_through_the_account() -> None:
    from alpha_terminal.research.rank_book import rank_order, run_book, schedule

    rng = np.random.default_rng(2)
    days, markets, hold = 600, 60, 20
    moves = rng.standard_t(5, (days, markets)) * 0.0140 + rng.standard_t(5, days)[:, None] * 0.0077
    open_ = pd.DataFrame(100 * np.cumprod(1 + np.clip(moves, -0.5, 1), 0))
    close = open_.shift(-1).fillna(open_)  # the open is the close before it
    score = pd.DataFrame(lfilter([1], [1, -0.97], rng.standard_normal((days, markets)), axis=0))
    mine = read(rank_money(score, hold, 1, close), open_, close, hold, 0.10, "average")
    seats, usable = markets // 3, np.ones(markets, dtype=bool)
    account = run_book(
        open_.to_numpy(),
        close.to_numpy(),
        [lambda ranked, held: ranked[:seats].tolist()] * hold,
        lambda day: rank_order(score.to_numpy()[day], usable),
        schedule(0, days, hold, hold),
        count=seats,
        capital=1.0,
        rate=0.001,
    )
    theirs = pd.Series(account.equity).pct_change().to_numpy()[1:-1]
    full = slice(hold + 5, days - 5)
    assert np.corrcoef(mine.net[full], theirs[full])[0, 1] > 0.998
    traded = mine.traded[full].mean()
    assert traded == pytest.approx(account.traded / np.mean(account.equity) / days, rel=0.03)
