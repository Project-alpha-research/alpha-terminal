"""The portfolio program run for real: Nautilus beside our own engine, and accounts by hand.

It needs the lab (`uv sync --frozen --project alpha/workers/lab`). Where that is not installed (the
public check) these tests do not run and say so; `test_portfolio_test.py` holds everything that
needs no engine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.lab import LabError, lab_installed
from alpha_terminal.portfolio_test import portfolio_test
from alpha_terminal.portfolio_test.study import PortfolioReading
from alpha_terminal.portfolio_test.trades import market_bars
from alpha_terminal.research import bars_store
from alpha_terminal.research.bars_store import load_panel

pytestmark = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")
RATE = 0.001
CROSS = """fast = df.close.rolling(5).mean(); slow = df.close.rolling(20).mean()
trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1, "dir": "SIDE"}); e = None"""


def bars_of(days: int, markets: int, seed: int = 3, swing: float = 0.015) -> dict[str, np.ndarray]:
    """Made-up bars without any edge."""
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, swing, (days, markets)), axis=0))
    opened = np.r_[close[:1], close[:-1]] * (1 + rng.normal(0, 0.002, (days, markets)))
    return {
        "open": opened,
        "high": np.maximum(opened, close) * 1.004,
        "low": np.minimum(opened, close) * 0.996,
        "close": close,
        "volume": np.full((days, markets), 1e6),
    }


def by_hand(opened: list[list[float]], closed: list[list[float]]) -> dict[str, np.ndarray]:
    """Bars from written prices, one list a market."""
    o, c = np.array(opened, dtype=float).T, np.array(closed, dtype=float).T
    top, low = np.maximum(o, c) * 1.02, np.minimum(o, c) * 0.98
    return {"open": o, "high": top, "low": low, "close": c, "volume": np.full(o.shape, 1e6)}


def fill_library(bars: dict[str, np.ndarray], end: str = "2026-12-04") -> None:
    count, markets = bars["close"].shape
    days = pd.bdate_range(end=end, periods=count)
    rows = {}
    for m in range(markets):
        symbol = f"S{m:02d}"
        frame = pd.DataFrame({k: v[:, m] for k, v in bars.items()}, index=days)
        bars_store._write_bars(symbol, frame)
        rows[symbol] = {
            "symbol": symbol, "asset_class": "stock", "rows": count,
            "first": f"{days[0]:%Y-%m-%d}", "last": f"{days[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)


def ours(script: str, commission_pct: float) -> object:
    bars = market_bars(load_panel(None, ["S00"], min_days=2), "S00")
    return AlphaEngine().run(script, bars, "S00", "1d", {"commission_pct": commission_pct})


def assert_same(theirs: object, own: object) -> None:
    assert len(theirs.trades) == len(own.trades) > 5
    for a, b in zip(theirs.trades, own.trades, strict=True):
        assert (a.entry_ts, a.exit_ts, a.direction) == (b.entry_ts, b.exit_ts, b.direction)
        assert (a.entry_price, a.exit_price) == pytest.approx((b.entry_price, b.exit_price))
        assert a.pnl_pct == pytest.approx(b.pnl_pct, abs=1e-6)
    left = np.array([v for _, v in theirs.equity_curve])
    right = np.array([v for _, v in own.equity_curve])
    assert np.abs(left / right - 1).max() < 1e-6


@pytest.mark.parametrize("side", ["long", "short"])
def test_without_costs_the_two_engines_give_the_same_account_every_day(side: str) -> None:
    fill_library(bars_of(700, 1))
    script = CROSS.replace("SIDE", side)
    assert_same(portfolio_test(script, ["S00"], commission_pct=0), ours(script, 0))


@pytest.mark.parametrize("side", ["long", "short"])
def test_with_costs_and_the_same_sizes_they_still_do(side: str) -> None:
    fill_library(bars_of(700, 1))
    script = CROSS.replace("SIDE", side)
    theirs = portfolio_test(script, ["S00"])
    sizes = [t.qty for t in theirs.trades]
    sized = script + f"\nfor t, q in zip(trades, {sizes!r}): t['qty'] = q"
    assert_same(theirs, ours(sized, 0.10))


def test_with_costs_the_whole_difference_is_who_pays_the_entry_commission() -> None:
    """Ours buys with all the cash and pays the commission on top; here it comes out of the cash."""
    fill_library(bars_of(700, 1))
    script = CROSS.replace("SIDE", "long")
    theirs, own = portfolio_test(script, ["S00"]), ours(script, 0.10)
    moves = np.array([t.exit_price / t.entry_price for t in own.trades])
    on_top = np.prod(1 + (moves - 1) - RATE - RATE * moves)
    inside = np.prod(moves * (1 - RATE) / (1 + RATE))
    assert own.final_equity / 100_000 == pytest.approx(on_top, rel=1e-9)
    assert theirs.equity_curve[-1][1] / 100_000 == pytest.approx(inside, rel=1e-9)
    assert abs(on_top - inside) > 1e-6
    assert own.stats["alphaGrossLeverageMax"] > 1 >= theirs.data["highest_at_entry"]


def test_money_from_an_exit_later_in_the_bar_does_not_pay_for_its_open() -> None:
    """Our engine books every exit of a bar before its entries. Here an open comes before a price
    inside the bar, which is the one order a daily bar does show."""
    fill_library(bars_of(60, 1))
    script = """stop = float(df.low[20])
trades = [{"entry_i": 10, "exit_i": 20, "exit": stop}, {"entry_i": 20, "exit_i": 30}]"""
    assert ours(script, 0).trades[1].qty > 0
    theirs = portfolio_test(script, ["S00"], commission_pct=0)
    assert len(theirs.trades) == 1 and theirs.data["full"] == 1


def test_a_stop_price_inside_the_bar_is_the_same_in_both() -> None:
    fill_library(bars_of(300, 1))
    script = """trades = [{"entry_i": i, "exit_i": i + 4, "exit": float(df.low[i + 4])}
          for i in range(10, len(df) - 6, 10)]"""
    assert_same(portfolio_test(script, ["S00"], commission_pct=0), ours(script, 0))


@pytest.mark.parametrize("size", ["equal", "risk"])
def test_many_markets_add_up_and_no_entry_goes_above_one(size: str) -> None:
    fill_library(bars_of(500, 8))
    symbols = [f"S{m:02d}" for m in range(8)]
    got = portfolio_test(CROSS.replace("SIDE", "long"), symbols, size=size)
    made = sum(t.pnl for t in got.trades)
    assert got.equity_curve[-1][1] == pytest.approx(100_000 + made, abs=1e-3)
    assert sum(got.data["by_market"].values()) == pytest.approx(made)
    assert got.data["highest_at_entry"] <= 1 + 1e-9 and got.data["highest_exposure"] <= 1 + 1e-9
    assert got.data["taken"] + got.data["full"] == got.data["found"]


@pytest.mark.parametrize("size", ["equal", "risk"])
def test_later_bars_move_no_earlier_day_of_the_account(size: str) -> None:
    bars, cut = bars_of(400, 5), 250
    symbols = [f"S{m:02d}" for m in range(5)]
    script = CROSS.replace("SIDE", "long")
    fill_library(bars)
    first = portfolio_test(script, symbols, size=size)
    for name in bars:
        bars[name][cut + 1 :] *= np.random.default_rng(1).uniform(0.5, 2, (400 - cut - 1, 5))
    fill_library(bars)
    second = portfolio_test(script, symbols, size=size)
    assert first.equity_curve[: cut + 1] == second.equity_curve[: cut + 1]
    assert first.hold_curve[: cut + 1] == second.hold_curve[: cut + 1]
    assert first.equity_curve[-1] != second.equity_curve[-1]


def test_a_later_fall_to_a_thousandth_moves_earlier_days_by_rounding_only() -> None:
    """The decimals of a size come from the lowest open of all the bars, also of later ones."""
    bars, cut = bars_of(300, 3), 200
    symbols = ["S00", "S01", "S02"]
    fill_library(bars)
    first = portfolio_test(IN_AND_OUT, symbols)
    for name in ("open", "high", "low", "close"):
        bars[name][cut + 1 :] /= 1000
    fill_library(bars)
    second = portfolio_test(IN_AND_OUT, symbols)
    early, again = worth_of(first)[: cut + 1], worth_of(second)[: cut + 1]
    assert again == pytest.approx(early, rel=1e-6)
    assert first.equity_curve[-1] != second.equity_curve[-1]


def test_more_than_a_hundred_entries_at_one_open_are_all_taken() -> None:
    """Nautilus refuses a burst of orders unless told not to; a real library has such mornings."""
    fill_library(bars_of(12, 120))
    symbols = [f"S{m:02d}" for m in range(120)]
    got = portfolio_test('trades = [{"entry_i": 3, "exit_i": 8}]', symbols)
    assert got.data["taken"] == 120 and got.data["highest_at_entry"] == pytest.approx(1)


def test_two_markets_of_three_by_hand_at_one_percent_a_side() -> None:
    """A goes 100 to 121 and B 50 to 40, each with a third of the account; C is never bought."""
    fill_library(
        by_hand(
            [[100, 100, 110, 121, 121, 121], [50, 50, 50, 40, 40, 40], [10] * 6],
            [[100, 105, 115, 121, 121, 121], [50, 50, 45, 40, 40, 40], [10] * 6],
        )
    )
    script = 'trades = [] if df.open[0] == 10 else [{"entry_i": 1, "exit_i": 3}]'
    got = portfolio_test(script, ["S00", "S01", "S02"], commission_pct=1)
    a, b = 100_000 / 3 / 1.01 / 100, 100_000 / 3 / 1.01 / 50  # shares: the commission comes first
    cash = 100_000 / 3
    end = cash + 0.99 * (121 * a + 40 * b)
    worth = [100_000, cash + 105 * a + 50 * b, cash + 115 * a + 45 * b, end, end, end]
    assert [v for _, v in got.equity_curve] == pytest.approx(worth, abs=1e-4)
    data = got.data
    assert data["commission_paid"] == pytest.approx(0.01 * (221 * a + 90 * b), abs=1e-4)
    held = [(105 * a + 50 * b) / worth[1], (115 * a + 45 * b) / worth[2]]
    assert data["mean_exposure"] == pytest.approx(sum(held) / 6)
    assert data["highest_exposure"] == pytest.approx(max(held))
    entered = 100 * a + 50 * b
    assert data["highest_at_entry"] == pytest.approx(entered / (cash + entered))
    assert (data["cut"], data["full"], data["empty"]) == (0, 0, 0)


def test_two_entries_that_want_the_whole_account_are_both_made_smaller() -> None:
    fill_library(bars_of(12, 1))
    script = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 2, "exit_i": 8}]'
    got = portfolio_test(script, ["S00"])
    assert (got.data["cut"], got.data["full"]) == (2, 0)
    assert got.trades[0].qty == pytest.approx(got.trades[1].qty)
    assert "2 were made smaller and 0 not taken, because the account was full." in got.text


def test_a_short_through_a_jump_empties_the_account_and_the_text_says_so() -> None:
    price = [[10.0] * 20 + [40.0] * 40]
    fill_library(by_hand(price, price))
    script = """trades = [{"entry_i": 10, "exit_i": 25, "dir": "short"},
          {"entry_i": 30, "exit_i": 40}, {"entry_i": 41, "exit_i": 50}]"""
    got = portfolio_test(script, ["S00"], commission_pct=0)
    assert "total return | -300.0% |" in got.text
    assert "recent worst fall | not defined |" in got.text
    assert "2 more were not taken, because nothing was left in the account." in got.text
    assert (got.data["full"], got.data["empty"]) == (0, 2)


def test_more_shares_than_nautilus_can_count_is_a_plain_sentence() -> None:
    fill_library(by_hand([[1e-5] * 20], [[1e-5] * 20]))
    script = 'trades = [{"entry_i": 5, "exit_i": 9}]'
    with pytest.raises(LabError, match="priced at 1e-05.*Use a smaller capital.$"):
        portfolio_test(script, ["S00"], capital=1e9)
    with pytest.raises(LabError, match="capital must be 1e[+]12 or less"):
        portfolio_test(script, ["S00"], capital=1e13)


IN_AND_OUT = """trades = [{"entry_i": i, "exit_i": i + 4, "dir": "long" if i % 2 else "short"}
          for i in range(1, len(df) - 5, 3)]"""


def three_markets(price_divided_by: float = 1, capital: float = 100_000) -> PortfolioReading:
    """One account on the same made-up bars, with the price in another unit.

    With this seed and swing each of the smaller units left a position open by 0.000000001 share
    while every size had 9 decimals.
    """
    bars = bars_of(300, 3, seed=16, swing=0.04)
    for name in ("open", "high", "low", "close"):
        bars[name] /= price_divided_by
    fill_library(bars)
    return portfolio_test(IN_AND_OUT, ["S00", "S01", "S02"], capital=capital)


def worth_of(got: PortfolioReading) -> np.ndarray:
    return np.array([v for _, v in got.equity_curve])


def test_the_account_does_not_depend_on_the_unit_of_the_price() -> None:
    near_50 = three_markets()
    for unit in (2_500, 25_000, 5_000_000):
        cheap = three_markets(price_divided_by=unit)
        assert len(cheap.trades) == len(near_50.trades) > 100
        assert worth_of(cheap) == pytest.approx(worth_of(near_50), rel=1e-5)


def test_a_thousand_times_the_capital_gives_a_thousand_times_the_account() -> None:
    small, large = three_markets(), three_markets(capital=100_000_000)
    assert len(large.trades) == len(small.trades)
    assert worth_of(large) / 100_000_000 == pytest.approx(worth_of(small) / 100_000, rel=1e-5)


def test_prices_near_50_give_the_sizes_they_gave_with_nine_decimals() -> None:
    """The figures were written down from the program before its decimals followed the market."""
    got = three_markets()
    assert [t.qty for t in got.trades[:3]] == pytest.approx(
        [684.3632283029999, 649.4584119320001, 640.483122384], rel=1e-8
    )
    assert sum(t.qty for t in got.trades) == pytest.approx(119087.986975317, rel=1e-8)
    assert got.equity_curve[-1][1] == pytest.approx(88273.61197146, rel=1e-8)


def test_a_cheap_market_beside_a_dear_one_gives_a_result() -> None:
    bars = bars_of(300, 2, seed=16, swing=0.04)
    for name in ("open", "high", "low", "close"):
        bars[name] *= [0.002 / 50, 100 / 50]
    fill_library(bars)
    got = portfolio_test(IN_AND_OUT, ["S00", "S01"])
    assert set(got.data["by_market"]) == {"S00", "S01"}
    assert len(got.trades) == got.data["found"] - got.data["full"] > 50
    assert all(t.exit_ts > t.entry_ts and t.exit_price > 0 for t in got.trades)


@pytest.mark.parametrize(("side", "end"), [("long", 200_000), ("short", 0)])
def test_a_market_at_one_cent_that_doubles_by_hand(side: str, end: float) -> None:
    price = [[0.01] * 4 + [0.02] * 6]
    fill_library(by_hand(price, price))
    script = f'trades = [{{"entry_i": 2, "exit_i": 5, "dir": "{side}"}}]'
    got = portfolio_test(script, ["S00"], commission_pct=0)
    assert [t.qty for t in got.trades] == [10_000_000]
    assert got.equity_curve[-1][1] == pytest.approx(end, abs=1e-4)


def test_a_trade_that_nautilus_leaves_open_is_a_plain_sentence() -> None:
    """The script's own price lies far below every open, so its size has more digits than fit."""
    fill_library(by_hand([[50.0] * 20], [[50.0] * 20]))
    script = """trades = [{"entry_i": 5, "exit_i": 5, "entry": 0.000339, "exit": 0.000339}]"""
    said = (
        "^No result was made, because Nautilus closed 0 of 1 trades; "
        "this is a fault of the test and not of the idea[.]$"
    )
    with pytest.raises(LabError, match=said):
        portfolio_test(script, ["S00"], commission_pct=0)
