"""The rank account, against figures worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest
from alpha_terminal.research.rank_book import (
    GONE_BARS,
    random_chooser,
    rank_order,
    run_book,
    schedule,
    seats,
)

NAN = float("nan")


def book(opened, close, factor, dates, *, count, band=None, rate=0.0, capital=1000.0, **more):
    opened, close, factor = (np.asarray(x, dtype=float) for x in (opened, close, factor))
    band = band or count

    def choose(ranked, held):
        return seats(ranked, held, count, band, more.get("sector"), more.get("most"))

    return run_book(
        opened,
        close,
        [choose] * len(dates),
        lambda day: rank_order(factor[day], np.isfinite(close[day])),
        dates,
        count=count,
        capital=capital,
        rate=rate,
        no_trade=more.get("no_trade", 0.0),
    )


def walk(days=600, markets=40, seed=5):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, (days, markets)), axis=0))
    opened = np.vstack([close[0], close[:-1]]) * np.exp(rng.normal(0, 0.003, (days, markets)))
    slow = np.cumsum(rng.normal(0, 1, (days, markets)), axis=0)
    return opened, close, slow


def test_seats_keep_a_name_inside_the_band_and_fill_with_the_best():
    ranked = np.array([4, 2, 0, 1, 3])
    assert seats(ranked, [], 2, 2) == [4, 2]
    assert seats(ranked, [0, 1], 2, 4) == [0, 1]
    assert seats(ranked, [0, 1], 2, 3) == [0, 4]
    assert seats(ranked, [9], 2, 5) == [4, 2]  # a name without a rank leaves


def test_seats_limit_new_names_of_one_sector_and_not_unknown_ones():
    ranked, words = np.arange(6), {0: "Tech", 1: "Tech", 2: "Tech", 3: "Energy"}
    assert seats(ranked, [], 3, 3, words, 1) == [0, 3, 4]
    assert seats(ranked, [1, 2], 3, 6, words, 1) == [1, 2, 3]  # who sits is not sent away
    assert seats(ranked, [], 5, 5, words, 1) == [0, 3, 4, 5]  # a seat can stay empty


def test_two_names_by_hand_with_costs():
    flat = [[100, 100, 100]] * 4
    factor = [[3, 2, 1], [3, 2, 1], [3, 1, 2], [3, 1, 2]]
    kept = book(flat, flat, factor, [[0, 2]], count=2, band=3, rate=0.001)
    assert kept.equity[0] == 1000
    # 1000 buys 1000 / 1.001 of stock and pays 0.999001 for it
    assert kept.equity[1] == pytest.approx(1000 - 0.999001, abs=1e-6)
    assert (kept.bought, kept.orders) == (2, 2)
    left = book(flat, flat, factor, [[0, 2]], count=2, band=2, rate=0.001)
    assert left.bought == 3
    # name 1 out and name 2 in: 499.5005 sold, 0.4995 paid, and what is left bought again
    assert left.fees == pytest.approx(0.999001 + 0.499500 + 0.498502, abs=1e-5)
    assert left.equity[-1] == pytest.approx(1000 - left.fees, abs=1e-9)


def test_orders_fill_at_the_next_open_and_a_gain_is_shared_out_again():
    opened = [[100, 100], [100, 100], [120, 100], [120, 100]]
    close = [[100, 100], [110, 100], [120, 100], [120, 100]]
    made = book(opened, close, [[2, 1]] * 4, [[0, 1]], count=2)
    assert made.equity.tolist() == [1000, 1050, 1100, 1100]
    assert made.traded == pytest.approx(1000 + 50 + 50)  # 600 and 500 become 550 and 550
    quiet = book(opened, close, [[2, 1]] * 4, [[0, 1]], count=2, no_trade=0.10)
    assert quiet.traded == pytest.approx(1000)  # 9.1% off its size is inside 10%


def test_a_name_without_an_open_is_not_filled_and_is_counted():
    opened = [[100, 100], [100, NAN], [100, 100]]
    close = [[100, 100], [100, NAN], [100, 100]]
    made = book(opened, close, [[1, 2]] * 3, [[0]], count=1)
    assert made.no_price == 1
    assert made.cash.tolist() == [1000, 1000, 1000]


def test_a_market_whose_bars_stop_is_sold_at_its_last_close():
    days = 2 + GONE_BARS + 4
    close = np.full((days, 2), 100.0)
    close[2:, 0] = NAN
    close[1, 0] = 80.0
    made = book(np.full((days, 2), 100.0), close, [[2, 1]] * days, [[0]], count=1)
    assert made.gone == 1
    assert made.equity[-1] == pytest.approx(800)
    assert made.value[-1] == 0


def test_a_wider_band_never_seats_more_new_names():
    opened, close, slow = walk()
    dates = schedule(0, len(close), 20, 1)
    made = [book(opened, close, slow, dates, count=5, band=b).bought for b in (5, 10, 15, 25, 40)]
    assert made == sorted(made, reverse=True)
    assert made[0] > made[-1]


def test_sleeves_share_one_capital_and_trade_on_their_own_days():
    dates = schedule(3, 60, 20, 4)
    assert [d[0] for d in dates] == [3, 8, 13, 18]
    flat = np.full((60, 6), 100.0)
    ranks = np.tile(np.arange(6.0), (60, 1))
    four = book(flat, flat, ranks, dates, count=2, capital=1000)
    assert four.equity.tolist() == [1000] * 60
    assert four.value[4] == pytest.approx(250)
    assert four.value[-1] == pytest.approx(1000)
    assert four.names[-1] == 2  # the same names in each sleeve count once


@pytest.mark.parametrize("sleeves", [1, 4])
def test_the_money_adds_up_on_every_day(sleeves):
    opened, close, slow = walk()
    dates = schedule(10, len(close), 20, sleeves)
    made = book(opened, close, slow, dates, count=5, band=12, rate=0.001, no_trade=0.2)
    assert np.allclose(made.cash + made.value, made.equity, rtol=1e-12)
    assert made.cash.min() > -1e-6
    free = book(opened, close, slow, dates, count=5, band=12, rate=0.0, no_trade=0.2)
    assert free.equity[-1] > made.equity[-1]
    assert made.fees == pytest.approx(0.001 * made.traded)
    assert made.value[-1] == pytest.approx(made.shares @ close[-1])


def test_later_bars_change_nothing_earlier():
    opened, close, slow = walk()
    dates = schedule(10, len(close), 5, 2)
    whole = book(opened, close, slow, dates, count=5, band=12, rate=0.001)
    for cut in (100, 333, 501):
        later = [x.copy() for x in (opened, close, slow)]
        for x in later:
            x[cut:] = x[cut:][:, ::-1] * 1.7
        again = book(*later, dates, count=5, band=12, rate=0.001)
        assert np.array_equal(again.equity[:cut], whole.equity[:cut])


def test_chance_makes_as_many_changes_as_the_rule():
    opened, close, slow = walk()
    dates = schedule(10, len(close), 20, 1)
    rule = book(opened, close, slow, dates, count=5, band=12)
    chance = run_book(
        opened,
        close,
        [random_chooser(rule.changes[0], 5, np.random.default_rng(1))],
        lambda day: rank_order(slow[day], np.isfinite(close[day])),
        dates,
        count=5,
        capital=1000.0,
        rate=0.0,
    )
    assert chance.bought == rule.bought
    assert [c[1:] for c in chance.changes[0]] == [c[1:] for c in rule.changes[0]]
    assert not np.allclose(chance.equity, rule.equity)
