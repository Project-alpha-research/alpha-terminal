"""Lists with only days, and times without a zone, on Macs whose clocks differ.

Each figure is worked out by hand.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.own_trades.exits import exit_habits
from alpha_terminal.own_trades.plan import plan_kept, plan_trade
from alpha_terminal.own_trades.review import review_trades
from alpha_terminal.research.bars_store import refresh

HEAD = "time,symbol,side,qty,price"
NOTE = (
    "Times without a zone are read on this Mac's clock. If they are New York times, add the zone, "
    "as in 2026-03-02T09:45-05:00."
)
# The first close and the step of each day.
LINES = {
    "AAA": (45, 1),
    "BBB": (85, -1),
    "CCC": (62.5, -0.5),
    "DDD": (41.5, -0.3),
    "EEE": (27, 0.3),
}
FILLS = (
    ("2026-03-02", "AAA,buy,10,50"),
    ("2026-03-02", "BBB,buy,10,80"),
    ("2026-03-02", "DDD,buy,10,40"),
    ("2026-03-02", "CCC,sell,10,60"),
    ("2026-03-06", "AAA,sell,10,54"),
    ("2026-03-06", "EEE,buy,10,29.7"),
    ("2026-03-10", "CCC,buy,10,57"),
    ("2026-03-13", "BBB,sell,10,71"),
)


@pytest.fixture(autouse=True, params=["Asia/Tokyo", "America/New_York"])
def mac(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as clock:
        clock.setenv("TZ", request.param)
        time.tzset()
        yield
    time.tzset()


class Api:
    """The terminal's candles of the five markets: 40 weekdays from Monday 23 February 2026."""

    def get(self, path: str, params: dict | None = None, **_more) -> dict | list:
        if path != "/api/candles" or params["symbol"] not in LINES:
            return []
        first, step = LINES[params["symbol"]]
        days = pd.bdate_range("2026-02-23", periods=40, tz="UTC")
        closes = first + step * np.arange(40)
        return {
            "candles": [
                [int(d.timestamp()), c, c + 0.1, c - 0.1, c, 1.0]
                for d, c in zip(days, closes, strict=True)
            ]
        }


def write(clock: str = "") -> str:
    rows = [f"{day}{clock},{rest}" for day, rest in FILLS]
    Path("mine.csv").write_text("\n".join([HEAD, *rows]))
    return "mine.csv"


def test_a_list_with_only_days_gives_the_shares_of_the_right_days() -> None:
    api = Api()
    markets = [Market(name, "crypto") for name in LINES]
    refresh(api, markets, Pacer(10_000), today=date(2026, 12, 9))
    timed = exit_habits(write("T15:00:00Z"), api=api)
    days = exit_habits(write(), api=api)
    for found in (timed, days):
        assert "you took 40% of your gains and 17% of your losses" in found.text
        assert "Gains taken 2, held 3. Losses taken 1, held 5." in found.text
        assert (found.data["trades"], found.data["outside_the_day"]) == (3, 0)
        assert "2 positions that are still open are counted as held" in found.text
        assert "left out" not in found.text and NOTE not in found.text
    assert days.data == timed.data


def test_a_day_stays_that_day_in_the_review() -> None:
    text = review_trades(write()).text
    assert "They run from 2026-03-02 to 2026-03-13 (UTC days)." in text
    assert NOTE not in text


def test_a_time_without_a_zone_is_told_once() -> None:
    for look in (review_trades, exit_habits):
        assert look(write(" 09:45"), api=Api()).text.count(NOTE) == 1
        assert NOTE not in look(write("T09:45-05:00"), api=Api()).text


def test_a_replay_export_is_on_the_computers_clock_and_has_no_note() -> None:
    Path("backtest-aaa-2026-03-10.csv").write_text(
        "Trade #,Type,Entry Price,Exit Price,Lot Size,P&L,Entry Time,Exit Time\n"
        "1,BUY,50,54,1,4,2026-03-02 09:45,2026-03-06 09:45\n"
    )
    found = review_trades("backtest-aaa-2026-03-10.csv")
    assert NOTE not in found.text
    (trade,) = found.data["found"].trades
    assert trade.opened == datetime(2026, 3, 2, 9, 45).astimezone()


def test_a_late_plan_beside_a_list_with_only_days(monkeypatch: pytest.MonkeyPatch) -> None:
    said = "A list that gives only days puts each opening at midnight."
    opened = datetime(2026, 3, 2, tzinfo=UTC)
    monkeypatch.setattr(clean, "clock", lambda: opened + timedelta(days=1))
    plan_trade("AAA", 50, 45, "when the trend ends", wrong_if="it falls")
    late = "1 plan was written after the trade was opened. It is not used."
    assert f"{late} {said}" in plan_kept(write(), api=Api()).text
    text = plan_kept(write("T15:00:00Z"), api=Api()).text
    assert late in text and said not in text
