"""Made-up trades and daily bars; every number is worked out by hand."""

from __future__ import annotations

import pandas as pd
import pytest
from alpha_terminal.own_trades.exit_moves import comparable, other_exits, shares_taken
from alpha_terminal.own_trades.read import match_fills


def fill(day: int, symbol: str, side: str, qty: float, price: float, **more) -> dict:
    return {
        "time": f"2024-03-{day:02d}T15:00:00+00:00",
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "price": price,
        **more,
    }


def daily(closes: list[float], first: str = "2024-03-04", wide: float = 1.0) -> pd.DataFrame:
    ts = [int(d.timestamp()) for d in pd.date_range(first, periods=len(closes), tz="UTC")]
    table = pd.DataFrame({"ts": ts, "close": [float(c) for c in closes]})
    return table.assign(open=table["close"], high=table["close"] + wide, low=table["close"] - wide)


def test_the_two_shares_by_hand() -> None:
    fills = []
    for symbol, price, out, day in (
        ("WIN", 100, 110, 6),
        ("WIN2", 100, 120, 8),
        ("LOSS", 100, 80, 9),
        ("LATE", 100, 90, 9),
    ):
        fills += [fill(4, symbol, "buy", 1, price), fill(day, symbol, "sell", 1, out)]
    trades = match_fills(fills).trades
    bars = {
        "WIN": daily([100, 105, 110, 110, 110, 110]),
        "WIN2": daily([100, 105, 110, 115, 120, 120]),
        "LOSS": daily([100, 95, 90, 85, 85, 80]),
        "LATE": daily([100, 100, 100.5, 95, 92, 90]),
    }
    found = shares_taken(trades, bars)
    # 6 March: WIN taken; WIN2 a paper gain; LOSS a paper loss; LATE's range holds its price.
    # 8 March: WIN2 taken; LOSS and LATE are paper losses. 9 March: both losses taken.
    assert (found["gains_taken"], found["gains_held"]) == (2, 1)
    assert (found["losses_taken"], found["losses_held"]) == (2, 3)
    assert found["share_gains"] == pytest.approx(2 / 3)
    assert found["share_losses"] == pytest.approx(2 / 5)
    assert shares_taken(trades, {**bars, "LOSS": bars["LOSS"].iloc[:0]})["no_bar"] == 2
    # A fifth stock bought on the 4th and never sold is a paper loss on each of the three days.
    more = match_fills([*fills, fill(4, "KEPT", "buy", 1, 100)])
    bars["KEPT"] = daily([100, 95, 90, 85, 85, 80])
    with_open = shares_taken(more.trades, bars, more.still_open)
    assert (with_open["losses_taken"], with_open["losses_held"]) == (2, 6)
    assert with_open["share_losses"] == pytest.approx(2 / 8)
    assert with_open["share_gains"] == pytest.approx(2 / 3)


def test_other_holding_times_by_hand() -> None:
    fills = [fill(4, "UP", "buy", 1, 100), fill(5, "UP", "sell", 1, 101)]
    fills += [fill(4, "DOWN", "buy", 1, 100), fill(7, "DOWN", "sell", 1, 97)]
    trades = match_fills(fills).trades
    bars = {"UP": daily([100, 101, 102, 103, 104]), "DOWN": daily([100, 99, 98, 97, 96])}
    found = other_exits(trades, bars, 1)
    # Own: +1 and -3. Dealt the other way: +3 and -1.
    assert found["own_pct"] == pytest.approx(-1)
    assert found["dealt_pct"] == pytest.approx(0)
    assert (found["low_pct"], found["high_pct"]) == pytest.approx((-1, 1))
    # Bars after the longest holding time change nothing; bars that end before it leave none.
    longer = {k: pd.concat([v, daily([1], "2024-03-20")]) for k, v in bars.items()}
    assert other_exits(trades, longer, 1) == found
    assert other_exits(trades, {k: v.iloc[:3] for k, v in bars.items()}, 1) == {"trades": 1}


def test_a_price_from_before_a_split_is_left_out() -> None:
    fills = [fill(4, "A", "buy", 1, 100), fill(5, "A", "sell", 1, 101)]
    trades = match_fills(fills).trades
    assert comparable(trades, {"A": daily([100, 101])}) == (trades, 0)
    assert comparable(trades, {"A": daily([25, 25.25])}) == ([], 1)
    assert comparable(trades, {}) == ([], 1)


def test_shorts_and_prices_that_are_neither_a_gain_nor_a_loss() -> None:
    fills = [fill(4, "SOLD", "buy", 1, 100), fill(6, "SOLD", "sell", 1, 110)]
    # On 6 March, the only day before the last on which something was sold, the closes are:
    on_the_6th = {"DOWN": 90, "UP": 110, "LOW": 99, "HIGH": 101, "NEW": 90}
    for symbol in on_the_6th:
        fills.append(fill(6 if symbol == "NEW" else 4, symbol, "sell", 1, 100))
        fills.append(fill(9, symbol, "buy", 1, 90 if symbol == "UP" else 100))
    bars = {name: daily([100, 100, c, 100, 100, 100]) for name, c in on_the_6th.items()}
    found = shares_taken(match_fills(fills).trades, bars)
    # A short gains when the price falls: DOWN is a paper gain and UP a paper loss. The ranges of
    # LOW (98 to 100) and HIGH (100 to 102) touch the entry of 100, and NEW was opened that day.
    assert (found["gains_held"], found["losses_held"]) == (1, 1)
    # SOLD gave 10. On the 9th UP is bought back at 90, a gain, and the others at their entry.
    assert (found["gains_taken"], found["losses_taken"], found["no_bar"]) == (2, 0, 0)


def test_a_held_position_is_set_beside_what_was_paid_before_that_day() -> None:
    fills = [fill(4, "SOLD", "buy", 1, 100), fill(6, "SOLD", "sell", 1, 110)]
    # Before the 6th: 1 at 100 and 3 at 80, so 85 on average. The part sale does not change it, and
    # the purchases of the 6th itself and of the 7th are not known yet.
    fills += [fill(4, "HELD", "buy", 1, 100), fill(5, "HELD", "buy", 3, 80)]
    fills += [fill(5, "HELD", "sell", 2, 80)]
    fills += [fill(6, "HELD", "buy", 1, 87.5), fill(7, "HELD", "buy", 1, 120)]
    bars = {"SOLD": daily([100, 105, 110, 110]), "HELD": daily([100, 80, 87.5, 120])}
    read = match_fills(fills)
    assert comparable(read.still_open, bars) == (read.still_open, 0)
    found = shares_taken(read.trades, bars, read.still_open)
    assert (found["gains_held"], found["losses_held"]) == (1, 0)
