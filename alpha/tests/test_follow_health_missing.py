"""`health` on days that are missing, unless the market was closed.

Days missing after the newest paper day make every line unknown; days missing inside the follow
make the data line unknown. The bars come one a day from Wednesday 2020-01-01, without the days a
case leaves out; the engine drops the weekends of SPY. A case brings the journal up to one day and
then sets the clock.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.follow_health import health
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.research import bars_store
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

NAME = "Hold it"
SCRIPT = 'trades = [{"entry_i": 1, "exit_i": len(df) - 1}]'
# 2020-02-14 is a Friday, 2020-02-18 a Tuesday.
FRIDAY, TUESDAY, THURSDAY = "2020-02-14", "2020-02-18", "2020-02-20"
HOLE = "2020-02-13"  # a Thursday, inside each follow, which starts on Monday 2020-02-10
NOON = "2020-02-19T12:00"  # the newest completed day is then TUESDAY
KINDS = {"BTC/USD": "crypto", "EUR/USD": "forex"}
INSIDE = (
    f"1 day inside the follow has no bar: {HOLE}. The return of the day after it holds both days."
)


class Bars:
    """The `lse` provider: the completed bars up to the day `last`, without the days `gone`."""

    name = "lse"
    last = "2020-02-10"

    def __init__(self) -> None:
        self.gone: set[str] = set()

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        days = pd.date_range("2020-01-01", self.last)
        close = 100 + np.arange(len(days)) % 7 * 0.5
        prices = {"open": close, "high": close + 1, "low": close - 1, "close": close}
        bars = pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": 1000.0})
        return bars[~days.isin(pd.DatetimeIndex(sorted(self.gone)))].reset_index(drop=True)


@pytest.fixture
def bars() -> Bars:
    return Bars()


@pytest.fixture
def ask(
    state: Path, bars: Bars, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str, str, str], object]:
    """`ask(symbol, last, now)`: health when the source is read up to `last` and the clock is `now`.

    A later call with a later `last` runs the scan again.
    """
    monkeypatch.setattr(clean, "lookup", lambda symbol: KINDS.get(symbol, "etf"))
    app = build_app()
    app.state.registry.register(bars)
    client = TestClient(app, base_url="http://127.0.0.1")
    api = TerminalApi(client=client)

    def asked(symbol: str, last: str, now: str) -> object:
        if not read_rows():
            body = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": SCRIPT}
            client.post("/api/backtest", json=body)
            save_idea(NAME, run=read_rows()[-1]["run_index"], api=api)
            assert "is followed on paper after" in follow(NAME, api=api)
        bars.last = last
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        assert "new day" in update_follows(api, pacer)[0]
        at = datetime.fromisoformat(now).replace(tzinfo=UTC)
        monkeypatch.setattr(clean, "clock", lambda: at)
        return health(NAME, api=api)

    return asked


def test_missing_days_make_every_line_unknown(ask) -> None:
    text = str(ask("SPY", TUESDAY, "2020-02-21T12:00"))
    assert text.split("\n")[0] == (
        "No paper day since 2020-02-18: 2 days are missing. The scan did not run, the source sent "
        "no bar, or it was a holiday."
    )
    for name in ("data", "costs and fills", "exposure and market", "result"):
        assert f"\nUnknown since 2020-02-19: {name}. Up to 2020-02-18: " in text
    assert "Nothing unusual" not in text


@pytest.mark.parametrize(
    ("symbol", "missing"), [("SPY", []), ("BTC/USD", ["2020-02-15", "2020-02-16"])]
)
def test_a_weekend_is_missing_for_a_coin_and_not_for_a_fund(symbol: str, missing: list, ask):
    found = ask(symbol, FRIDAY, "2020-02-17T12:00")
    assert found.data["missing"] == missing
    assert str(found).startswith("No paper day since") == bool(missing)


def test_yesterday_is_missing_only_after_the_daily_scan(ask) -> None:
    # Only the bar of Wednesday, which is yesterday, is not there.
    early, later = (str(ask("BTC/USD", TUESDAY, f"{THURSDAY}T{at}")) for at in ("01:00", "03:00"))
    assert "Nothing unusual" in early and "missing" not in early
    assert later.startswith("No paper day since 2020-02-18: 1 day is missing.")
    assert "Nothing unusual" not in later


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """`library(kind, SPY=days)`: the markets of one class that the bars library holds."""

    def hold(kind: str, **held: list[str]) -> None:
        rows = [{"symbol": s, "asset_class": kind, "last": days[-1]} for s, days in held.items()]
        monkeypatch.setattr(bars_store, "index", lambda: rows)
        monkeypatch.setattr(
            bars_store,
            "stored_bars",
            lambda symbol: pd.DataFrame({"ts": pd.DatetimeIndex(held[symbol]).as_unit("s").asi8}),
        )

    return hold


def lines_of(found: object) -> dict[str, str]:
    """Each of the four lines by its name."""
    names = found.data["lines"]
    return {
        name: next(line for line in str(found).split("\n") if f": {name}. " in line)
        for name in names
    }


@pytest.mark.parametrize(("symbol", "paper_days"), [("BTC/USD", 7), ("SPY", 4)])
def test_a_day_missing_inside_the_follow_makes_the_data_line_unknown(
    ask, bars: Bars, symbol: str, paper_days: int
) -> None:
    # Of the eight days 11 to 18 February a coin has seven; a fund has no weekend and no
    # Washington's Birthday (Monday 17), so 11, 12, 14 and 18 are its days.
    bars.gone = {HOLE}
    found = ask(symbol, TUESDAY, NOON)
    assert len(found.data["days"]) == paper_days
    assert found.data["missing"] == [HOLE]
    text = str(found).split("\n")
    assert text[0] == INSIDE
    said = lines_of(found)
    assert said.pop("data") == (
        f"Unknown: data. No changed day, no error and no jump since the start. "
        f"Days without a bar: {HOLE}."
    )
    assert not any("missing" in line or HOLE in line for line in said.values())
    assert "Unknown since" not in str(found)


@pytest.mark.parametrize(
    ("last", "now"), [(TUESDAY, NOON), (FRIDAY, "2020-02-18T03:00"), (FRIDAY, "2020-02-18T12:00")]
)
def test_a_holiday_is_not_missing_for_a_fund(ask, bars: Bars, last: str, now: str) -> None:
    bars.gone = {"2020-02-17"}
    found = ask("SPY", last, now)
    assert found.data["missing"] == []
    assert lines_of(found)["data"].startswith("Nothing unusual: data. ")


def test_a_hole_that_spy_has_in_the_library_too_is_still_missing(ask, bars: Bars, library) -> None:
    library("etf", SPY=["2020-02-12", FRIDAY, TUESDAY])
    bars.gone = {HOLE}
    assert ask("SPY", TUESDAY, NOON).data["missing"] == [HOLE]


@pytest.mark.parametrize(
    ("held", "missing"),
    [
        ({"GBP/USD": ["2020-02-12", HOLE, TUESDAY]}, [HOLE]),
        ({"GBP/USD": ["2020-02-12", FRIDAY, TUESDAY]}, []),
        # Its own bars say nothing about the others, and no market is left to ask.
        ({"EUR/USD": ["2020-02-12", FRIDAY, TUESDAY]}, [HOLE]),
        # The other pair was not read since the 12th, so it cannot tell.
        ({"GBP/USD": ["2020-02-11", "2020-02-12"]}, [HOLE]),
    ],
)
def test_a_currency_misses_a_day_on_which_another_pair_has_a_bar(
    ask, bars: Bars, library, held: dict, missing: list[str]
) -> None:
    library("forex", **held)
    bars.gone = {HOLE}
    assert ask("EUR/USD", TUESDAY, NOON).data["missing"] == missing


def test_a_market_of_another_class_says_nothing_about_a_currency(ask, bars: Bars, library) -> None:
    library("commodity", **{"XAU/USD": ["2020-02-12", FRIDAY, TUESDAY]})
    bars.gone = {HOLE}
    assert ask("EUR/USD", TUESDAY, NOON).data["missing"] == [HOLE]


def test_many_days_missing_in_a_row_are_named_up_to_five(ask, bars: Bars) -> None:
    bars.gone = {f"2020-02-{on}" for on in range(12, 17)}
    found = ask("BTC/USD", TUESDAY, NOON)
    five = "2020-02-12, 2020-02-13, 2020-02-14, 2020-02-15, 2020-02-16"
    assert str(found).split("\n")[0] == (
        f"5 days inside the follow have no bar: {five}. "
        "The return of the day after a hole holds the days of the hole too."
    )
    assert lines_of(found)["data"].startswith("Unknown: data. ")
    assert found.data["missing"] == five.split(", ")


def test_a_finding_keeps_its_day_and_the_missing_days_are_named_after_it(ask, bars: Bars) -> None:
    # Eight days in a row are a gap over 7 days, which is a finding of its own.
    bars.gone = {f"2020-02-{on}" for on in range(12, 20)}
    found = ask("BTC/USD", THURSDAY, "2020-02-21T12:00")
    five = "2020-02-12, 2020-02-13, 2020-02-14, 2020-02-15, 2020-02-16"
    assert (
        str(found)
        .split("\n")[0]
        .startswith(f"8 days inside the follow have no bar: {five} and 3 more. ")
    )
    said = lines_of(found)["data"]
    assert said.startswith(f"Unusual since {THURSDAY}: data. ")
    assert said.endswith(f" Days without a bar: {five} and 3 more.")


def test_days_missing_inside_and_after_are_both_said(ask, bars: Bars) -> None:
    bars.gone = {HOLE}
    found = ask("BTC/USD", TUESDAY, "2020-02-21T12:00")
    assert found.data["missing"] == [HOLE, "2020-02-19", "2020-02-20"]
    text = str(found).split("\n")
    assert text[0].startswith(f"No paper day since {TUESDAY}: 2 days are missing.")
    assert text[1] == INSIDE
    said = lines_of(found)
    assert all(line.startswith("Unknown since 2020-02-19: ") for line in said.values())
    assert said["data"].endswith(f" Days without a bar: {HOLE}.")


def test_a_day_that_the_source_sends_later_is_not_missing_any_more(ask, bars: Bars) -> None:
    bars.gone = {HOLE}
    assert ask("BTC/USD", TUESDAY, NOON).data["missing"] == [HOLE]
    bars.gone = set()
    found = ask("BTC/USD", TUESDAY, NOON)
    assert found.data["missing"] == []
    assert "inside the follow" not in str(found) and "without a bar" not in str(found)
