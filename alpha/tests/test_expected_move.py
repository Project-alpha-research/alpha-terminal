"""The priced move beside the past ones, on made-up options and bars worked out by hand."""

from __future__ import annotations

import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.options import expected
from alpha_terminal.options.expected import expected_move, past_moves, trading_days
from alpha_terminal.options.model import price
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.terminal_api import TerminalApiError
from sec_disk import put_reports

NOW = datetime(2026, 12, 28, 18, tzinfo=UTC)
EXPIRY = "2027-01-08"
CLOSES = [100, 102, 100, 103, 100, 101, 100, 104]


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def no_holidays(monkeypatch: pytest.MonkeyPatch) -> None:
    """A copy of the product without the module that knows the holidays."""
    monkeypatch.setitem(sys.modules, "alpha_terminal.intraday.hours", None)


def row(kind: str, strike: float, last: float | None, **more) -> dict:
    return {
        "contract_type": kind,
        "strike": strike,
        "expiry": EXPIRY,
        "last_price": last,
        "iv": 0.3,
        "underlying_price": 101.0,
        "last_trade_at": "2026-12-28T17:00:00Z",
        "updated_at": "2026-12-28T17:30:00Z",
        **more,
    }


PAIR = (row("call", 100, 3.0), row("put", 100, 2.0))


def weekdays(count: int, last: str = "2026-12-25") -> np.ndarray:
    days = pd.bdate_range(end=last, periods=count, tz="UTC")
    return np.array([int(d.timestamp()) for d in days])


class Api:
    """The terminal's option, candle and catalogue routes; `asked` keeps each path."""

    def __init__(self, rows=PAIR, closes=CLOSES, last: str = "2026-12-25") -> None:
        self.rows, self.asked = list(rows), []
        ts = weekdays(len(closes), last)
        self.candles = [[int(t), c, c, c, c, 1.0] for t, c in zip(ts, closes, strict=True)]

    def get(self, path: str, params: dict | None = None):
        params = dict(params or {})
        self.asked.append(path)
        if path == "/api/candles":
            return {"candles": self.candles}
        if path == "/api/options/chain":
            return [r for r in self.rows if params.get("expiry") in (None, r["expiry"])]
        return []


def ask(api: Api, **more):
    return expected_move("AAA", api=api, now=NOW, **more)


def walk(count: int = 600) -> list[float]:
    steps = np.random.default_rng(3).normal(0, 0.01, count)
    return (100 * np.exp(np.cumsum(steps))).tolist()


def test_the_priced_move_by_hand() -> None:
    found = ask(Api(closes=walk()), expiry=EXPIRY)
    data, text = found.data["priced"], found.text
    assert (data["strike"], data["both"], data["below"], data["above"]) == (100, 5, 95, 105)
    assert data["pct"] == pytest.approx(100 * 5 / 101)
    assert (
        "The options cost 4.95% of the stock price, so a buyer of both gets his money back when "
        "AAA ends below 95.00 or above 105.00 on 2027-01-08." in text
    )
    assert (
        "This is what people pay for the move. It is not the chance of it, and it does not say up "
        "or down." in text
    )
    assert "An option also has to earn back its price" in text
    assert "Priced 4.95%, past mean " in text
    assert "Reports are not told apart here. Ask filings('AAA') first." in text
    assert text.count("UTC days with extended hours; survivors only.") == 1
    assert "the daily scan kept it" not in text
    assert "hour apart" not in text
    assert len(text) < 3000
    assert read_rows() == []
    for word in ("cheap", "expensive", "overpriced", "underpriced", "should"):
        assert word not in text


def test_past_moves_by_hand() -> None:
    bars = pd.DataFrame({"ts": weekdays(8), "close": [float(c) for c in CLOSES]})
    moves = past_moves(bars, 1)
    # 2, 1.96, 3, 2.91, 1, 0.99 and 4 percent
    assert moves["size"].mean() == pytest.approx(2.27, abs=0.005)
    assert int((moves["size"] > 4.95).sum()) == 0
    assert int((moves["size"] > 2.5).sum()) == 3
    assert moves["ts"].tolist() == bars["ts"].tolist()[1:]
    # Later bars change no earlier window.
    for cut in range(2, 8):
        pd.testing.assert_frame_equal(past_moves(bars.iloc[:cut], 1), moves.iloc[: cut - 1])


def test_the_past_in_the_text(no_holidays) -> None:
    closes = walk()
    found = ask(Api(closes=closes), expiry=EXPIRY)
    past, values = found.data["past"], np.array(closes)
    sizes = 100 * np.abs(values[10:] / values[:-10] - 1)
    assert past["h"] == 10
    assert (past["windows"], past["separate"]) == (590, 59)
    assert past["mean"] == pytest.approx(sizes.mean())
    assert past["median"] == pytest.approx(np.median(sizes))
    assert past["one_in_ten"] == pytest.approx(np.percentile(sizes, 90))
    larger = int((sizes > 100 * 5 / 101).sum())
    assert past["larger"] == larger
    assert f"In {larger} of 590 past windows of 10 trading days the move was larger" in found.text
    last = values[-252:]
    assert past["last_year"] == pytest.approx(100 * np.abs(last[10:] / last[:-10] - 1).mean())
    low, high = past["range"]
    assert low < past["mean"] < high
    assert "59 of them do not overlap" in found.text
    # Ten weekday bars are 14 days and one more, so a block holds three weeks.
    assert re.search(r"from \d+ blocks of 3 weeks\)", found.text)


def test_one_day_by_hand() -> None:
    soon = {"expiry": "2026-12-28"}
    api = Api([row("call", 100, 1.525, **soon), row("put", 100, 1.0, **soon)])
    found = ask(api, **soon)
    # 2.525 on 101 is 2.50%; of 2, 1.96, 3, 2.91, 1, 0.99 and 4 percent three are larger.
    assert "In 3 of 7 past windows of 1 trading day the move was larger than 2.50%." in found.text
    assert "7 of them do not overlap" in found.text
    assert "from 2026-12-16 to 2026-12-25" in found.text
    assert "Mean size 2.27%" in found.text and "Median 2.00%" in found.text
    assert "Priced 2.50%, past mean 2.27%." in found.text


@pytest.mark.parametrize(("last", "again"), [("2026-12-22", True), ("2026-12-23", False)])
def test_the_library_serves_until_it_is_five_days_old(last: str, again: bool) -> None:
    held = Api(closes=walk(300), last=last)
    refresh(held, [Market("AAA", "stock")], Pacer(10_000), today=NOW.date())
    api = Api(closes=walk())
    # The day of the 22nd ended 5 days and 18 hours before the clock, that of the 23rd 4 and 18.
    assert ask(api, expiry=EXPIRY).data["past"]["to"] == ("2026-12-25" if again else last)
    assert ("/api/candles" in api.asked) == again
    # When LSE has nothing newer, the library's bars serve all the same.
    assert ask(Api(closes=[]), expiry=EXPIRY).data["past"]["to"] == last


def test_trading_days_to_the_expiry(monkeypatch) -> None:
    friday = pd.Timestamp("2026-12-25", tz="UTC")
    assert trading_days(friday, EXPIRY, lambda day: True) == 10
    assert trading_days(pd.Timestamp("2026-12-24", tz="UTC"), EXPIRY, lambda day: True) == 11
    assert trading_days(friday, EXPIRY, lambda day: f"{day}" != "2027-01-01") == 9
    monkeypatch.setitem(sys.modules, "alpha_terminal.intraday.hours", None)
    assert ask(Api(closes=walk()), expiry=EXPIRY).data["past"]["h"] == 10
    hours = ModuleType("alpha_terminal.intraday.hours")
    hours.is_session = lambda day: (day.month, day.day) != (1, 1)
    package = ModuleType("alpha_terminal.intraday")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "alpha_terminal.intraday", package)
    monkeypatch.setitem(sys.modules, "alpha_terminal.intraday.hours", hours)
    assert ask(Api(closes=walk()), expiry=EXPIRY).data["past"]["h"] == 9


def test_the_price_of_both_is_near_the_mean_size_in_the_model() -> None:
    both = sum(price(kind, 100, 100, 30, 0.3, 0.0) for kind in ("call", "put"))
    deviation = 100 * 0.3 * (30 / 365) ** 0.5
    assert both == pytest.approx(6.860, abs=0.001)
    assert both / deviation == pytest.approx(0.798, abs=0.001)


def test_the_first_expiry_a_week_away_with_a_pair_is_taken() -> None:
    rows = [
        row("call", 100, 1.0, expiry="2027-01-02"),
        row("put", 100, 1.0, expiry="2027-01-02"),
        row("call", 100, 2.0, expiry="2027-01-06"),
        *PAIR,
    ]
    assert ask(Api(rows, walk())).data["priced"]["expiry"] == EXPIRY
    # Seven days are a week.
    rows += [row(kind, 100, 1.0, expiry="2027-01-04") for kind in ("call", "put")]
    assert ask(Api(rows, walk())).data["priced"]["expiry"] == "2027-01-04"


def test_the_next_strike_is_used_and_named() -> None:
    rows = [row("call", 101, 2.5), row("put", 101, None), *PAIR]
    rows += [row("call", 90, 11.5), row("put", 90, 0.2)]
    found = ask(Api(rows, walk()), expiry=EXPIRY)
    assert found.data["priced"]["strike"] == 100
    assert "The nearest strike, 101, has no usable price for both, so 100 is used." in found.text


def test_a_pair_that_nobody_bids_for_is_not_used() -> None:
    spot = {"underlying_price": 60.4}
    rows = [row("call", 60, 2.05, **spot), row("put", 60, 1.9, bid=0, ask=2.0, **spot)]
    rows += [row("call", 62.5, 1.0, **spot), row("put", 62.5, 3.3, **spot)]
    found = ask(Api(rows, walk()), expiry=EXPIRY)
    priced = found.data["priced"]
    assert (priced["strike"], priced["both"]) == (62.5, pytest.approx(4.3))
    assert priced["pct"] == pytest.approx(7.12, abs=0.005)
    assert "The nearest strike, 60, has no usable price for both, so 62.5 is used." in found.text


def test_two_trades_far_apart_in_time_are_told() -> None:
    rows = [PAIR[0], row("put", 100, 2.0, last_trade_at="2026-12-28T15:30:00Z")]
    text = ask(Api(rows, walk()), expiry=EXPIRY).text
    assert "2026-12-28 17:00 UTC" in text and "2026-12-28 15:30 UTC" in text
    assert "more than one hour apart, so the two prices are not of one moment" in text


def test_without_a_usable_pair_the_past_comes_alone(no_holidays) -> None:
    old = {"last_trade_at": "2026-12-01T17:00:00Z"}
    rows = [row("call", 100, 3.0, **old), row("put", 100, 2.0, **old)]
    for more in ({}, {"expiry": EXPIRY}):
        found = ask(Api(rows, walk()), **more)
        assert "has a usable price for both a call and a put" in found.text
        assert "The stock's own past" in found.text
        assert "Priced" not in found.text and "priced" not in found.data
        assert "larger than" not in found.text
    none = ask(Api([], walk()))
    assert "LSE has no options for AAA." in none.text
    assert "6 trading days to 2027-01-04" in none.text


def test_without_the_past_the_priced_move_comes_alone() -> None:
    found = ask(Api(closes=[]), expiry=EXPIRY)
    assert "The options cost 4.95%" in found.text
    assert "The stock's own past is not shown: LSE sent no daily bars for AAA." in found.text
    few = ask(Api(), expiry=EXPIRY)
    assert "fewer than 2 windows" in few.text

    class Down:
        def get(self, path: str, params: dict | None = None) -> list:
            raise TerminalApiError("ALPHA Terminal does not answer.")

    assert expected_move("AAA", api=Down(), now=NOW).text == "ALPHA Terminal does not answer."
    assert ask(Api(), expiry="2026-12-01").text == "The expiry 2026-12-01 is in the past."


# Reports and the kept volatility, when they are on the disk


def test_windows_with_and_without_a_report(state: Path, no_holidays) -> None:
    # Tuesday 22 December after the close, inside that UTC day; h = 10.
    put_reports(state, "2026-09-01T20:05:00.000Z", "2026-12-22T21:05:00.000Z")
    api = Api(closes=walk(200))
    data = ask(api, expiry=EXPIRY).data["past"]["reports"]
    assert (data["with"]["windows"], data["without"]["windows"]) == (10 + 4, 176)
    assert data["with"]["windows"] + data["without"]["windows"] == 190
    assert data["unknown"] == 0
    # Windows from before the first day the list covers are neither: the first one that counts
    # begins at the close of 30 September. 63 bars from there on hold 53 windows.
    put_reports(state, "2026-12-22T21:05:00.000Z", covered="2026-10-01")
    found = ask(api, expiry=EXPIRY)
    later = found.data["past"]["reports"]
    assert later["unknown"] == 190 - 53
    assert "For 137 more windows the filings on this Mac do not say." in found.text
    # The list was read at the start of the 23rd, so the last three windows are not told either.
    put_reports(state, "2026-12-22T21:05:00.000Z", read="2026-12-23")
    assert ask(api, expiry=EXPIRY).data["past"]["reports"]["unknown"] == 3
    # One old report, before the first bar: no window holds one.
    put_reports(state, "2016-02-01T21:05:00.000Z")
    text = ask(api, expiry=EXPIRY).text
    assert "with an earnings report inside the window: none (0 windows); without one: " in text
    assert later["with"]["windows"] + later["without"]["windows"] + later["unknown"] == 190
    assert not [path for path in api.asked if "sec" in path]


def test_a_report_after_the_last_close_of_a_window_is_not_in_it() -> None:
    ts = weekdays(6)
    bars = pd.DataFrame({"ts": ts, "close": [100.0, 101, 102, 103, 104, 105]})
    moves = past_moves(bars, 2)
    end = pd.Timestamp(int(ts[3]) + 86_400, unit="s", tz="UTC")
    second = pd.Timedelta(seconds=1)
    held = [expected.holds_report(moves, [(end + s, end + s)]) for s in (-second, second)]
    # The windows end at bars 2, 3, 4 and 5 and begin two bars earlier.
    assert [h.tolist() for h, _ in held] == [
        [False, True, True, False],
        [False, False, True, True],
    ]
    assert not any(unsure.any() for _, unsure in held)
    # Taken on one side of that close or on the other: the windows with this edge do not say.
    holds, unsure = expected.holds_report(moves, [(end - second, end + second)])
    assert holds.tolist() == [False, False, True, False]
    assert unsure.tolist() == [False, True, False, True]
    # A second report inside such a window settles it.
    inside = end - pd.Timedelta(days=1)
    holds, unsure = expected.holds_report(moves, [(end - second, end + second), (inside, inside)])
    assert holds.tolist() == [True, True, True, False]
    assert unsure.tolist() == [False, False, False, True]


def test_a_report_without_its_time_is_told_apart_where_it_can_be(state: Path, no_holidays) -> None:
    api, taken = Api(closes=walk(200)), "2026-09-01T20:05:00.000Z"
    put_reports(state, taken)
    timed = ask(api, expiry=EXPIRY).data["past"]["reports"]
    assert (timed["with"]["windows"], timed["unknown"]) == (10, 0)
    # Without its time it lies between 15:05 UTC on that Tuesday and 06:00 in New York on Wednesday.
    # The window that ends with Tuesday's bar and the one that begins there are unknown.
    put_reports(state, taken, untimed=[0])
    found = ask(api, expiry=EXPIRY)
    row = found.data["past"]["reports"]
    assert (row["with"]["windows"], row["without"]["windows"], row["unknown"]) == (9, 179, 2)
    assert "For 2 more windows the filings on this Mac do not say." in found.text


def test_the_next_report_may_fall_before_the_expiry(state: Path) -> None:
    put_reports(state, "2026-10-16T20:05:00.000Z")
    text = ask(Api(closes=walk()), expiry=EXPIRY).text
    assert "It reported on 2026-10-16, so the next report may fall before the expiry" in text
    assert "The mean of the windows with a report is then the one to read." in text
    # An old report before the first bar: no window holds one, so there is no mean to point to.
    put_reports(state, "2016-02-01T21:05:00.000Z")
    text = ask(Api(closes=walk()), expiry=EXPIRY).text
    assert "the next report may fall before the expiry" in text
    assert "is then the one to read" not in text
    put_reports(state, "2026-10-17T20:05:00.000Z")
    assert "may fall before" not in ask(Api(closes=walk()), expiry=EXPIRY).text


def test_the_kept_volatility_stands_beside_its_range(state: Path) -> None:
    folder = state / "kept" / "screener"
    folder.mkdir(parents=True)
    for day, value in (("2026-12-10", 41.2), ("2026-12-11", 36.0), ("2026-12-12", 52.4)):
        received = pd.Timestamp(f"{day} 01:00", tz="UTC")
        table = {"symbol": ["AAA"], "received_at": [received], "opt_atm_iv": [value]}
        pd.DataFrame(table).to_parquet(folder / f"{day}.parquet", index=False)
    text = ask(Api(closes=walk()), expiry=EXPIRY).text
    assert (
        "The yearly volatility in its option prices, as the daily scan kept it: 52.4% on "
        "2026-12-12; since 2026-12-10 the lowest is 36.0% and the highest 52.4%." in text
    )
