"""The daily refresh of the bars library: few rows, few calls, and the same bars as a whole read.

The fake terminal cuts its answer to the `limit` asked, as the real one does, and counts the calls.
Each expected file comes from a whole read into an empty state folder.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import cli
from alpha_terminal.daily_scan import ScanReport
from alpha_terminal.markets import bars as home_bars
from alpha_terminal.markets.bars import Pacer, clean_daily_bars
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.research.bars_store import RefreshSummary, index, refresh, stored_bars
from alpha_terminal.terminal_api import TerminalApi

MONDAY = date(2026, 12, 7)
TUESDAY = date(2026, 12, 8)
FIVE = [Market(name, "stock") for name in ("AAPL", "MSFT", "NVDA", "KO", "XOM")]
KO = Market("KO", "stock")
DAY = 86400
FIELDS = ("open", "high", "low", "close", "volume")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class Fake:
    """Serves the newest `limit` bars of a market; each call may take some seconds."""

    def __init__(self, history: Callable[[str], list[list[float]]]) -> None:
        self.history = history
        self.calls: list[tuple[str, int]] = []
        self.starts: list[float] = []
        self.clock = Clock()
        self.seconds: dict[int, float] = {}
        client = httpx.Client(transport=httpx.MockTransport(self.answer), base_url="http://x")
        self.api = TerminalApi(client=client)

    def answer(self, request: httpx.Request) -> httpx.Response:
        symbol, limit = request.url.params["symbol"], int(request.url.params["limit"])
        self.starts.append(self.clock.now)
        self.clock.now += self.seconds.get(len(self.calls), 0.0)
        self.calls.append((symbol, limit))
        return httpx.Response(200, json={"candles": self.history(symbol)[-limit:]})

    def refresh(self, markets: list[Market], today: date, pacer: Pacer | None = None):
        pacer = pacer or Pacer(clock=self.clock, sleep=self.clock.sleep)
        return refresh(self.api, markets, pacer, today=today)


def bars(today: date, *, first: str = "2025-06-02", split: bool = False) -> list[list[float]]:
    """Every calendar day to the forming one: weekends are stubs for the cleaner to drop."""
    rows = []
    for day in pd.date_range(first, today):
        n = day.toordinal()
        close = 100 + (n * 7 % 31) / 3  # a value that needs all its digits
        level = 0.5 if split else 1.0
        prices = [level * close * part for part in (0.99, 1.01, 0.98, 1.0)]
        rows.append([day.timestamp(), *prices, (1000.0 + n % 9) / level])
    return rows


@pytest.fixture()
def new_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    def use(name: str) -> Path:
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / name))
        return tmp_path / name / "bars"

    return use


def read_whole(folder: Path, markets: list[Market], today: date, **shape) -> dict[str, bytes]:
    """The files and the index of a first read; the caller made `folder` the state in use."""
    Fake(lambda _s: bars(today, **shape)).refresh(markets, today)
    return contents(folder)


def contents(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}


def test_the_second_day_asks_for_40_bars_and_equals_a_whole_read(new_state) -> None:
    whole = read_whole(new_state("whole"), FIVE, TUESDAY)
    folder = new_state("daily")
    read_whole(folder, FIVE, MONDAY)
    before = {row["symbol"]: row["rows"] for row in index()}
    fake = Fake(lambda _s: bars(TUESDAY))

    summary = fake.refresh(FIVE, TUESDAY)

    assert fake.calls == [(market.symbol, 40) for market in FIVE]
    assert {row["symbol"]: row["rows"] - before[row["symbol"]] for row in index()} == {
        market.symbol: 1 for market in FIVE
    }
    assert contents(folder) == whole
    assert summary.extended == summary.written == tuple(market.symbol for market in FIVE)
    assert summary.reads() == "Bars library: 0 markets read whole, 5 extended."


def test_a_kept_bar_on_a_closed_day_is_gone_after_one_refresh(new_state, monkeypatch) -> None:
    folder = new_state("daily")
    with monkeypatch.context() as before:  # the cleaner as it was
        before.setattr(home_bars, "closed_weekdays", lambda days: np.zeros(len(days), dtype=bool))
        read_whole(folder, [KO], MONDAY)
    labor_day, thanksgiving = (pd.Timestamp(d).timestamp() for d in ("2025-09-01", "2026-11-26"))
    assert stored_bars("KO")["ts"].isin([labor_day, thanksgiving]).sum() == 2

    summary = Fake(lambda _s: bars(TUESDAY)).refresh([KO], TUESDAY)

    assert not stored_bars("KO")["ts"].isin([labor_day, thanksgiving]).any()
    assert (summary.extended, dict(summary.failed)) == (("KO",), {})


def test_a_split_between_the_days_reads_that_market_whole(new_state) -> None:
    whole = read_whole(new_state("whole"), [KO], TUESDAY, split=True)
    folder = new_state("daily")
    read_whole(folder, FIVE, MONDAY)
    fake = Fake(lambda symbol: bars(TUESDAY, split=symbol == "KO"))

    summary = fake.refresh(FIVE, TUESDAY)

    assert len(fake.calls) == 6
    assert fake.calls.count(("KO", 40)) == fake.calls.count(("KO", 5000)) == 1
    assert contents(folder)["KO.csv.gz"] == whole["KO.csv.gz"]
    assert summary.reads() == "Bars library: 1 markets read whole, 4 extended."


def test_a_currency_stored_without_its_sundays_is_read_whole_once(new_state) -> None:
    def history(today: date, *left_out: int) -> list[list[float]]:
        return [r for r in bars(today) if pd.Timestamp(r[0], unit="s").day_of_week not in left_out]

    euro = Market("GBP/USD", "forex")
    new_state("daily")
    Fake(lambda _s: history(MONDAY, 5, 6)).refresh([euro], MONDAY)  # as the old rule left it
    fake = Fake(lambda _s: history(TUESDAY, 5))

    fake.refresh([euro], TUESDAY)

    assert fake.calls == [("GBP/USD", 40), ("GBP/USD", 5000)]
    held = pd.DatetimeIndex(pd.to_datetime(stored_bars("GBP/USD")["ts"], unit="s"))
    sundays = pd.date_range("2025-06-02", "2026-12-07", freq="W-SUN")
    assert list(held[held.day_of_week == 6]) == list(sundays)

    wednesday = date(2026, 12, 9)
    fake = Fake(lambda _s: history(wednesday, 5))
    fake.refresh([euro], wednesday)
    assert fake.calls == [("GBP/USD", 40)]


def test_a_second_read_of_the_day_brings_a_bar_that_came_in_between(new_state) -> None:
    euro, ended = Market("EUR/USD", "forex"), Market("OLD/USD", "forex")
    friday = date(2026, 10, 16)
    last = {"EUR/USD": "2026-10-14", "OLD/USD": "2026-09-01"}
    fake = Fake(lambda symbol: bars(date.fromisoformat(last[symbol])))
    new_state("daily")
    fake.refresh([euro, ended], friday)
    fake.calls.clear()
    last["EUR/USD"] = "2026-10-15"

    summary = fake.refresh([euro, ended], friday)

    assert fake.calls == [("EUR/USD", 40)]
    assert (summary.extended, summary.skipped) == (("EUR/USD",), ("OLD/USD",))
    assert {row["symbol"]: row["last"] for row in index()} == last

    summary = fake.refresh([euro, ended], friday)

    assert len(fake.calls) == 1
    assert summary.skipped == ("EUR/USD", "OLD/USD")


def test_a_second_read_of_the_day_uses_the_bars_that_home_read_already(new_state) -> None:
    friday = date(2026, 10, 16)
    euro = Market("EUR/USD", "forex")
    fake = Fake(lambda _s: bars(date(2026, 10, 14)))
    new_state("daily")
    fake.refresh([euro], friday)
    raw = pd.DataFrame(bars(date(2026, 10, 15)), columns=["ts", *FIELDS]).set_index("ts")
    raw.index = pd.to_datetime(raw.index, unit="s")
    now = datetime(2026, 10, 16, 1, 30, tzinfo=UTC)
    known = {euro: clean_daily_bars(raw, "forex", now)}

    refresh(fake.api, [euro], Pacer(), today=friday, known=known)

    assert len(fake.calls) == 1  # that of the first read
    assert index()[0]["last"] == "2026-10-15"


@pytest.mark.parametrize("field", [1, 2, 3, 4, 5])
def test_any_changed_value_of_a_shared_bar_reads_the_market_whole(new_state, field: int) -> None:
    history = bars(TUESDAY)
    history[-8][field] *= 1 + 1e-8
    read_whole(new_state("daily"), [KO], MONDAY)
    fake = Fake(lambda _s: history)
    fake.refresh([KO], TUESDAY)
    assert fake.calls == [("KO", 40), ("KO", 5000)]


def test_a_difference_below_the_tolerance_is_no_difference(new_state) -> None:
    history = bars(TUESDAY)
    history[-8][4] *= 1 + 1e-10
    read_whole(new_state("daily"), [KO], MONDAY)
    fake = Fake(lambda _s: history)
    fake.refresh([KO], TUESDAY)
    assert fake.calls == [("KO", 40)]


def test_a_missing_or_broken_file_is_read_whole(new_state) -> None:
    whole = read_whole(new_state("whole"), [KO], TUESDAY)
    good = whole["KO.csv.gz"]
    broken = [None, b"not gzip", good[:200], gzip.compress(b"a,b\n1,2\n"), gzip.compress(b"")]
    for number, content in enumerate(broken):
        folder = new_state(f"daily{number}")
        read_whole(folder, [KO], MONDAY)
        path = folder / "KO.csv.gz"
        path.unlink() if content is None else path.write_bytes(content)
        fake = Fake(lambda _s: bars(TUESDAY))

        fake.refresh([KO], TUESDAY)

        assert fake.calls == [("KO", 5000)], content
        assert contents(folder) == whole


GOOD_ROW = {"symbol": "KO", "refreshed_at": "2026-12-07", "findings": 0}


@pytest.mark.parametrize(
    "row",
    [
        {"symbol": "KO"},
        {**GOOD_ROW, "refreshed_at": "soon"},
        {**GOOD_ROW, "findings": None},
        {"refreshed_at": "2026-12-07", "findings": 0},
        None,
    ],
)
def test_an_unusable_index_row_reads_the_market_whole(new_state, row: dict | None) -> None:
    whole = read_whole(new_state("whole"), [KO], TUESDAY)
    folder = new_state("daily")
    read_whole(folder, [KO], MONDAY)
    (folder / "index.json").write_text(json.dumps({"markets": [row]}))
    fake = Fake(lambda _s: bars(TUESDAY))

    fake.refresh([KO], TUESDAY)

    assert fake.calls == [("KO", 5000)]
    assert contents(folder) == whole


def test_a_market_with_no_shared_bar_is_read_whole(new_state) -> None:
    whole = read_whole(new_state("whole"), [KO], TUESDAY)
    folder = new_state("daily")
    read_whole(folder, [KO], date(2026, 10, 1))
    rows = [{**index()[0], "refreshed_at": "2026-12-07"}]
    (folder / "index.json").write_text(json.dumps({"markets": rows}))
    fake = Fake(lambda _s: bars(TUESDAY))

    fake.refresh([KO], TUESDAY)

    assert fake.calls == [("KO", 40), ("KO", 5000)]
    assert contents(folder) == whole


def test_each_market_is_read_whole_once_in_30_days_on_different_days(new_state) -> None:
    new_state("daily")
    names = [Market(f"S{n}", "stock") for n in range(20)]
    Fake(lambda _s: bars(MONDAY)).refresh(names, MONDAY)
    whole: dict[str, list[int]] = {market.symbol: [] for market in names}
    for n in range(1, 61):
        today = MONDAY + timedelta(days=n)
        fake = Fake(lambda _s, today=today: bars(today))
        fake.refresh(names, today)
        for symbol, limit in fake.calls:
            if limit != 40:
                whole[symbol].append(n)

    assert all(len(days) == 2 and days[1] - days[0] == 30 for days in whole.values())
    assert len({days[0] for days in whole.values()}) > 5


def test_a_whole_read_missed_on_its_day_is_made_on_the_next_scan(new_state) -> None:
    new_state("daily")
    Fake(lambda _s: bars(MONDAY)).refresh(FIVE, MONDAY)
    today = MONDAY + timedelta(days=30)
    fake = Fake(lambda _s: bars(today))
    fake.refresh(FIVE, today)
    assert fake.calls == [(market.symbol, 5000) for market in FIVE]


def test_bars_older_than_the_window_stay_in_the_file(new_state) -> None:
    read_whole(new_state("daily"), [KO], MONDAY, first="2025-06-02")
    for n in range(1, 32):  # one of these days is the whole read
        today = MONDAY + timedelta(days=n)
        rolled = f"{date(2025, 6, 2) + timedelta(days=n)}"
        Fake(lambda _s, t=today, f=rolled: bars(t, first=f)).refresh([KO], today)

    (row,) = index()
    assert (row["first"], row["last"]) == ("2025-06-02", "2027-01-06")
    assert row["rows"] == len(sessions("2025-06-02", "2027-01-06"))


@pytest.mark.parametrize("damage", ['{"markets": [{"sym', "{}", ""])
def test_a_damaged_index_reads_every_market_whole_and_keeps_the_older_bars(
    new_state, damage: str
) -> None:
    folder = new_state("daily")
    read_whole(folder, FIVE, MONDAY, first="2025-06-02")
    (folder / "index.json").write_text(damage)
    fake = Fake(lambda _s: bars(TUESDAY, first="2025-07-01"))

    summary = fake.refresh(FIVE, TUESDAY)

    assert fake.calls == [(market.symbol, 5000) for market in FIVE]
    assert summary.notes()[1:] == ["The bars index was damaged and was written again."]
    assert sorted(market.symbol for market in FIVE) == [row["symbol"] for row in index()]
    assert {(row["first"], row["last"]) for row in index()} == {("2025-06-02", "2026-12-07")}


def test_old_bars_at_a_level_before_a_split_are_not_kept(new_state) -> None:
    whole = read_whole(new_state("whole"), [KO], TUESDAY, first="2025-07-01", split=True)
    folder = new_state("daily")
    read_whole(folder, [KO], MONDAY)
    Fake(lambda _s: bars(TUESDAY, first="2025-07-01", split=True)).refresh([KO], TUESDAY)
    assert contents(folder) == whole


def test_an_extended_market_keeps_the_findings_of_its_older_bars(new_state) -> None:
    def history(today: date) -> list[list[float]]:
        rows = bars(today)
        rows.insert(30, rows[30])  # a doubled day
        del rows[100:115]  # a hole
        return rows

    new_state("whole")
    Fake(lambda _s: history(TUESDAY)).refresh([KO], TUESDAY)
    expected = index()
    assert expected[0]["findings"] == 1 | 8
    new_state("daily")
    Fake(lambda _s: history(MONDAY)).refresh([KO], MONDAY)
    fake = Fake(lambda _s: history(TUESDAY))
    fake.refresh([KO], TUESDAY)
    assert fake.calls == [("KO", 40)]
    assert index() == expected


def test_the_library_makes_at_most_25_calls_in_a_minute_counting_the_home_calls(new_state) -> None:
    new_state("daily")
    fake = Fake(lambda _s: bars(TUESDAY)[-5:])
    pacer = Pacer(40, clock=fake.clock, sleep=fake.clock.sleep)
    for _ in range(40):
        pacer.wait()
        fake.clock.now += 1.0
    fake.refresh([Market(f"S{n}", "stock") for n in range(60)], TUESDAY, pacer)

    assert len(fake.starts) == 60
    starts = [float(n) for n in range(40)] + fake.starts
    for start in fake.starts:
        assert sum(start - 60 < other <= start for other in starts) <= 25
    assert fake.starts[-1] < 240


def test_a_slow_call_is_followed_by_a_wait_as_long(new_state) -> None:
    new_state("daily")
    fake = Fake(lambda _s: bars(TUESDAY)[-5:])
    fake.seconds = {0: 7.0, 1: 5.0, 2: 1.0}
    fake.refresh(FIVE[:4], TUESDAY)
    assert fake.starts == [0.0, 14.0, 19.0, 20.0]


def test_a_slow_call_that_fails_is_followed_by_a_wait_too(new_state) -> None:
    new_state("daily")
    fake = Fake(lambda _s: [])
    fake.seconds = {0: 10.0}
    summary = fake.refresh(FIVE[:2], TUESDAY)
    assert len(summary.failed) == 2
    assert fake.starts == [0.0, 20.0]


def test_the_command_says_how_many_were_read_whole_and_extended(monkeypatch, capsys) -> None:
    library = RefreshSummary(("A", "B", "C"), (), {}, extended=("B",))
    seed = SimpleNamespace(message="Home is current.")
    report = ScanReport(seed, markets=3, tables={}, skipped=[], findings={}, library=library)
    monkeypatch.setattr(cli, "scan", lambda *_args, **_kwargs: report)
    assert cli.main(["scan"]) == 0
    assert "Bars library: 2 markets read whole, 1 extended." in capsys.readouterr().out
