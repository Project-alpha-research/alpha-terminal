"""Made-up trades; every number is worked out by hand."""

from __future__ import annotations

from pathlib import Path

import pytest
from alpha_terminal.own_trades.habits import account_return, summary
from alpha_terminal.own_trades.read import OwnTradesError, match_fills, read_file

EXPORT = """Trade #,Type,Entry Price,Exit Price,Lot Size,P&L,Entry Time,Exit Time
1,BUY,100.00000,110.00000,1,10.00,2024-03-04 10:00,2024-03-06 10:00
2,SELL,100.00000,104.00000,1,-4.00,2024-03-04 11:00,2024-03-08 11:00
3,BUY,100.00000,-,1,-,2024-03-09 11:00,-
4,BUY,abc,1,1,1,2024-03-04 11:00,2024-03-04 11:00
"""


def fill(day: int, symbol: str, side: str, qty: float, price: float, **more) -> dict:
    return {
        "time": f"2024-03-{day:02d}T15:00:00+00:00",
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "price": price,
        **more,
    }


def test_a_position_is_one_trade_until_it_is_flat() -> None:
    found = match_fills(
        [
            fill(6, "AAA", "sell", 15, 120, fee=3),
            fill(4, "aaa", "buy", 10, 100, fee=1),
            fill(5, "AAA", "buy", 10, 110, fee=1),
            fill(7, "AAA", "sell", 10, 100, fee=2),
            fill(7, "BBB", "sell", 1, 50, closing=True),
            fill(8, "CCC", "buy", 1, 50),
            fill(8, "CCC", "hold", 1, 50),
        ]
    )
    (one,) = found.trades
    # 2,100 paid for 20; 15 x 120 + 5 x 100 = 2,300 got; fees 1 + 1 + 3 and half of 2.
    assert (one.symbol, one.side, one.qty, one.entry, one.exit) == ("AAA", 1, 20, 105, 115)
    assert (one.fees, one.money, one.opened.day, one.closed.day) == (6, 194, 4, 7)
    assert one.pct == pytest.approx(100 * 194 / 2100)
    # The last sale went through zero: a short of 5 is open.
    assert [(p.symbol, p.side, p.entry) for p in found.still_open] == [
        ("AAA", -1, 100),
        ("CCC", 1, 50),
    ]
    assert (found.unread, found.headless) == (1, 1)


def test_a_short_earns_when_the_price_falls() -> None:
    (one,) = match_fills([fill(4, "A", "sell", 2, 100), fill(5, "A", "buy", 2, 90)]).trades
    assert (one.side, one.money) == (-1, 20)
    assert one.pct == pytest.approx(10)


def test_the_replay_export(tmp_path: Path) -> None:
    path = tmp_path / "backtest-eurusd-2024-03-10.csv"
    path.write_text(EXPORT)
    found = read_file(path)
    assert [(t.symbol, t.side, t.money) for t in found.trades] == [
        ("EURUSD", 1, 10),
        ("EURUSD", -1, -4),
    ]
    assert [(p.symbol, p.entry) for p in found.still_open] == [("EURUSD", 100)]
    assert found.unread == 1
    numbers = summary(found.trades)
    assert (numbers["won"], numbers["lost"], numbers["days_won"], numbers["days_lost"]) == (
        1,
        1,
        2,
        4,
    )
    assert numbers["expectancy_pct"] == pytest.approx(3)
    assert path.read_text() == EXPORT


def test_a_file_that_is_something_else(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    with pytest.raises(OwnTradesError, match="no file"):
        read_file(path)
    path.write_text("a,b\n1,2\n")
    with pytest.raises(OwnTradesError, match="time, symbol, side, qty, price"):
        read_file(path)


def test_a_deposit_is_no_return(tmp_path: Path) -> None:
    lines = [
        "Time,Symbol,Side,Qty,Price",
        "2024-03-04T15:00:00Z,A,buy,1,100",
        "2024-03-05T15:00:00Z,A,sell,1,200",
        "2024-03-06T15:00:00Z,A,buy,1,100",
        "2024-03-07T15:00:00Z,A,sell,1,50",
        "2024-03-08T15:00:00Z,,deposit,,1000",
    ]
    path = tmp_path / "mine.csv"
    path.write_text("\n".join(lines))
    found = read_file(path)
    # 1,000 gains 100, then 1,100 loses 50.
    assert [m for _, m in found.money_moves] == [1000]
    without = account_return(found.trades, [], 1000)
    assert without == pytest.approx(5)
    assert account_return(found.trades, found.money_moves, 1000) == pytest.approx(without)
    more = match_fills([fill(9, "A", "buy", 1, 100), fill(10, "A", "sell", 1, 200)]).trades
    # After the deposit 2,050 gains 100: 1.05 x (1 + 100 / 2050).
    grown = account_return([*found.trades, *more], found.money_moves, 1000)
    assert grown == pytest.approx(100 * (1.05 * (1 + 100 / 2050) - 1))
    assert account_return(found.trades, [], 0) is None


def test_a_list_that_begins_with_the_newest_fill() -> None:
    def day(number: int, side: str, price: float) -> dict:
        return {"time": f"2024-03-{number:02d}", "symbol": "A", "side": side, "qty": 1,
                "price": price}  # fmt: skip

    # In and out on the same day, and only days are given: 100 to 110, then 200 to 190.
    fills = [day(4, "buy", 100), day(4, "sell", 110), day(5, "buy", 200), day(5, "sell", 190)]
    for rows in (fills, fills[::-1]):
        found = match_fills(rows)
        assert [(t.side, t.money) for t in found.trades] == [(1, 10), (1, -10)]
        assert found.still_open == []


def test_a_withdrawal_and_rows_without_a_size_or_a_price(tmp_path: Path) -> None:
    lines = [
        "time,symbol,side,qty,price",
        "2024-03-04T15:00:00Z,A,buy,1,100",
        "2024-03-05T15:00:00Z,A,sell,1,200",
        "2024-03-06T15:00:00Z,,withdrawal,,600",
        "2024-03-07T15:00:00Z,A,buy,1,100",
        "2024-03-08T15:00:00Z,A,sell,1,150",
        "2024-03-08T16:00:00Z,B,buy,0,100",
        "2024-03-08T16:00:00Z,B,buy,1,0",
        "2024-03-08T16:00:00Z,,deposit,,0",
    ]
    path = tmp_path / "mine.csv"
    path.write_text("\n".join(lines))
    found = read_file(path)
    assert [m for _, m in found.money_moves] == [-600]
    assert (found.unread, found.still_open) == (3, [])
    # 1,000 gains 100; 600 leave; 500 gain 50: 1.1 x 1.1. With 500 the withdrawal takes all of it.
    assert account_return(found.trades, found.money_moves, 1000) == pytest.approx(21)
    assert account_return(found.trades, found.money_moves, 500) is None


def test_parts_that_add_up_only_almost_are_flat() -> None:
    # 0.1 + 0.2 is a little more than 0.3 in floating point.
    parts = [
        fill(4, "A", "buy", 0.1, 10),
        fill(5, "A", "buy", 0.2, 10),
        fill(6, "A", "sell", 0.3, 11),
    ]
    found = match_fills(parts)
    assert (len(found.trades), found.still_open) == (1, [])
    assert match_fills(
        [{**f, "side": "sell" if f["side"] == "buy" else "buy"} for f in parts]
    ).trades
    over = [
        fill(4, "A", "buy", 0.3, 10),
        fill(5, "A", "sell", 0.1, 11),
        fill(6, "A", "sell", 0.2, 11),
    ]
    assert match_fills(over).still_open == []


def test_an_open_short_and_wrong_rows_of_the_replay_export(tmp_path: Path) -> None:
    rows = [
        EXPORT.splitlines()[0],
        "1,SELL,100,-,1,-,2024-03-09 11:00,-",
        "2,BUY,0,-,1,-,2024-03-09 11:00,-",
        "3,BUY,100,110,0,10,2024-03-04 10:00,2024-03-06 10:00",
        "4,BUY,0,110,1,10,2024-03-04 10:00,2024-03-06 10:00",
        "5,BUY,100,0,1,10,2024-03-04 10:00,2024-03-06 10:00",
        "6,BUY,100,110,1,?,2024-03-04 10:00,2024-03-06 10:00",
    ]
    path = tmp_path / "backtest-eurusd-2024-03-10.csv"
    path.write_text("\n".join(rows))
    found = read_file(path)
    assert [(p.side, p.entry) for p in found.still_open] == [(-1, 100)]
    assert (found.trades, found.unread) == ([], 5)


def test_a_deposit_while_a_trade_is_open_changes_no_return() -> None:
    trade = [fill(4, "A", "buy", 100, 100), fill(20, "A", "sell", 100, 110)]

    def grown(*more: dict) -> float | None:
        found = match_fills([*trade, *more])
        return account_return(found.trades, found.money_moves, 10_000)

    assert grown() == pytest.approx(10)
    for side in ("deposit", "withdrawal"):
        assert grown(fill(19, "", side, 0, 1000)) == pytest.approx(10)
        # A list with only days puts a move on the day of the sale at the moment of the sale.
        assert grown(fill(20, "", side, 0, 1000)) == pytest.approx(10)
    # A move at the moment of the opening counts as before it: 1,000 on 11,000.
    assert grown(fill(4, "", "deposit", 0, 1000)) == pytest.approx(100 / 11)
    # A trade opened after the deposit is divided by the larger sum, 12,000.
    later = [fill(20, "B", "buy", 100, 100), fill(21, "B", "sell", 100, 110)]
    both = grown(fill(19, "", "deposit", 0, 1000), *later)
    assert both == pytest.approx(100 * (1.1 * (1 + 1000 / 12_000) - 1))
    # The money there at the opening was 0, and a deposit after it does not hide that.
    gone = [fill(3, "", "withdrawal", 0, 10_000), fill(19, "", "deposit", 0, 5000)]
    assert grown(*gone) is None
