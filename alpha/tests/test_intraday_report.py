"""The text on a market's New York sessions, from three made-up days worked out by hand."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.intraday import load
from alpha_terminal.intraday.report import day_sessions
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient
from half_hours import AFTER, FAULTS, check_faults
from lse_terminal.providers import userdata

pytestmark = pytest.mark.usefixtures("state")

NOW = datetime(2024, 3, 13, 1, tzinfo=UTC)


def day_bars(
    day: str, prices: list[tuple[int, float]], minutes: int = 30, volume: float = 10.0
) -> pd.DataFrame:
    """One New York day from 04:00 to 20:00 of flat bars at 100, but for `prices`: (bar, price).

    Bar 11 of a half-hour day is the first of the session and bar 23 is its last.
    """
    at = pd.date_range(f"{day} 04:00", f"{day} 20:00", freq=f"{minutes}min", tz="America/New_York")
    price = np.full(len(at) - 1, 100.0)
    for bar, value in prices:
        price[bar] = value
    ts = [int(t.timestamp()) for t in at[:-1]]
    columns = [ts, price, price + 1, price - 1, price, np.full(len(price), volume)]
    return pd.DataFrame(dict(zip(load.COLUMNS, columns, strict=True)))


def three_days(volume: float = 10.0) -> pd.DataFrame:
    """7 March: 100, the last half hour at 110. 8 March: 104 first, then 100. 11 March: flat."""
    return pd.concat(
        [
            day_bars("2024-03-07", [(23, 110)], volume=volume),
            day_bars("2024-03-08", [(11, 104)], volume=volume),
            day_bars("2024-03-11", [], volume=volume),
        ],
        ignore_index=True,
    )


class Api:
    """The terminal's candle route over made-up bars; `calls` counts the requests."""

    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars, self.calls = bars, 0

    def get(self, path: str, params: dict) -> dict:
        assert path == "/api/candles"
        self.calls += 1
        page = self.bars[self.bars["ts"] >= params["start"]].head(params["limit"])
        return {"candles": page.to_numpy().tolist()}


def test_three_sessions_by_hand() -> None:
    bars = three_days()
    short = bars.drop(index=[2 * 32 + 23])  # the last half hour of 11 March never came
    found = day_sessions("SPY", api=Api(short), now=NOW)
    table = found.data["days"]
    assert [str(d) for d in table.index] == ["2024-03-07", "2024-03-08"]
    assert found.data["incomplete"] == 1
    assert "2 whole sessions, 1 incomplete" in found.text
    assert "30m bars from 2024-03-07 to 2024-03-11" in found.text
    # 7 March: twelve half hours at 100 and one at 110, equal volume: VWAP 1,310 / 13.
    assert table["vwap"].tolist() == pytest.approx([1310 / 13, 1304 / 13])
    assert table["range_high"].tolist() == [101, 105]
    assert table["range_low"].tolist() == [99, 103]
    # The night from 110 to 104 is -5.45%; the first day has no night before it.
    assert np.isnan(table["night_pct"].iloc[0])
    assert table["night_pct"].iloc[1] == pytest.approx(100 * (104 / 110 - 1))
    assert (
        "2024-03-08: open 104.00, high 105.00, low 99.00, close 100.00, VWAP 100.308, "
        "opening range 103.00 to 105.00, night -5.45%" in found.text
    )
    # The opening range: 2 / 100 and 2 / 104. The day: 12 / 100 (99 to 111) and 6 / 104.
    assert found.data["range_pct"] == pytest.approx((2 + 200 / 104) / 2)
    assert found.data["day_pct"] == pytest.approx((12 + 600 / 104) / 2)
    assert "opening range 1.96%, whole day 8.88%" in found.text
    # 7 March's low of 99 was reached in the first half hour, and so was 8 March's high of 105.
    assert (found.data["edge_inside"], found.data["above_vwap"]) == (2, 1)
    assert "high or its low lay inside the opening range on 2 of 2" in found.text
    assert "closed above their VWAP: 1 of 2" in found.text
    assert found.text.count("Times are New York time; the clock change is taken in.") == 1
    assert len(found.data["bars"]) == len(short)


def test_a_day_edge_outside_the_opening_range_is_not_counted() -> None:
    bars = day_bars("2024-03-08", [(11, 100), (15, 90), (16, 120)])
    found = day_sessions("SPY", api=Api(bars), now=NOW)
    assert found.data["edge_inside"] == 0


def test_the_running_session_is_told_and_not_counted() -> None:
    now = datetime(2024, 3, 11, 15, tzinfo=UTC)  # 11:00 in New York
    bars = three_days()
    found = day_sessions("SPY", api=Api(bars[bars["ts"] < now.timestamp()]), now=now)
    assert date(2024, 3, 11) not in found.data["days"].index
    assert found.data["incomplete"] == 0
    assert "The session of 2024-03-11 is still running" in found.text
    # An hour before the open and at the end nothing runs.
    for hour in (12, 20):
        still = day_sessions("SPY", api=Api(bars), now=datetime(2024, 3, 11, hour, tzinfo=UTC))
        assert "still running" not in still.text
    assert date(2024, 3, 11) in still.data["days"].index
    # That flat day closes at its VWAP, which is not above it.
    assert still.data["above_vwap"] == 1
    opened = datetime(2024, 3, 11, 13, 30, tzinfo=UTC)
    assert "still running" in day_sessions("SPY", api=Api(bars), now=opened).text


def test_one_hour_bars_begin_at_ten() -> None:
    bars = pd.concat([day_bars(d, [], 60) for d in ("2024-03-07", "2024-03-08")])
    found = day_sessions("SPY", "1h", opening=60, api=Api(bars), now=NOW)
    assert "a session begins at 10:00 here" in found.text
    assert "the first 60 minutes from 10:00" in found.text
    assert "the price at 10:00" in found.text
    assert len(found.data["days"]) == 2
    api = Api(bars)
    refused = day_sessions("SPY", "1h", api=api, now=NOW)
    assert refused.text == "An opening range of 30 minutes does not fit 1h bars."
    assert api.calls == 0


def test_a_second_call_makes_one_request_and_nothing_is_recorded() -> None:
    api = Api(three_days())
    first = day_sessions("SPY", api=api, now=NOW)
    api.calls = 0
    again = day_sessions("SPY", api=api, now=NOW)
    assert (api.calls, again.text) == (1, first.text)
    assert read_rows() == []


def test_a_currency_uses_new_york_hours_and_may_have_no_volume() -> None:
    found = day_sessions("EUR/USD", api=Api(three_days(volume=0)), now=NOW)
    assert "The hours of the New York stock exchange, on its trading days." in found.text
    assert "The bars hold no volume, so there is no VWAP." in found.text
    assert found.data["above_vwap"] is None
    assert "stock exchange, on its" not in day_sessions("SPY", api=Api(three_days()), now=NOW).text


def test_errors_are_one_sentence_and_the_text_stays_short() -> None:
    class Down:
        def get(self, path: str, params: dict) -> dict:
            raise TerminalApiError("ALPHA Terminal does not answer.")

    assert day_sessions("SPY", api=Down(), now=NOW).text == "ALPHA Terminal does not answer."
    assert day_sessions("SPY", "2m", api=Down(), now=NOW).text.startswith("Bars can be 5m")
    none = day_sessions("ZZZ", api=Api(three_days().iloc[:0]), now=NOW)
    assert none.text == "LSE sent no 30m bars for ZZZ."
    # Bars outside the session only.
    early = day_sessions("SPY", api=Api(three_days().iloc[:5]), now=NOW)
    assert "No whole session lies in these bars" in early.text
    long = [day_bars(f"{d:%Y-%m-%d}", []) for d in pd.bdate_range("2024-01-02", "2024-03-12")]
    found = day_sessions("LONG", days=40, api=Api(pd.concat(long)), now=NOW)
    assert len(found.text) < 3000
    assert "all are in .data['days']" in found.text
    assert found.text.count("opening range 99.00 to 101.00") == 10
    usual = day_sessions("LONG", api=Api(pd.concat(long)), now=NOW).text
    assert usual.count("opening range 99.00 to 101.00") == 5
    assert "all are in" not in usual and "from 09:30" in usual
    late = day_sessions("LATE", opening=420, api=Api(three_days()), now=NOW)
    assert "No session is long enough for an opening range of 420 minutes." in late.text


def test_a_file_of_half_hours_gives_the_figures_of_the_same_bars_from_lse(tmp_path) -> None:
    bars = three_days()
    wanted = day_sessions("SPY", api=Api(bars), now=NOW)
    folder = tmp_path / "state" / "intraday"
    (folder / "SPY-30m.parquet").unlink()
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    userdata.import_csv("SPY", bars.rename(columns={"ts": "time"}).to_csv(index=False))
    # 11:00 in New York on a later day: LSE's bars would have a running session.
    later = datetime(2024, 3, 13, 15, tzinfo=UTC)
    found = day_sessions("SPY", my_data=True, api=api, now=later)
    pd.testing.assert_frame_equal(found.data["days"], wanted.data["days"])
    line = " Data: My Data file 'SPY', a local file and not LSE market data."
    assert found.text.replace(line, "") == wanted.text.replace(
        " LSE has none before 2024-03-07.", ""
    )
    assert line in found.text and "still running" not in found.text
    assert not list(folder.iterdir())
    assert "still running" in day_sessions("SPY", api=Api(bars), now=later).text
    # A session of the file itself that is not over is told.
    inside = datetime(2024, 3, 11, 15, tzinfo=UTC)
    assert "2024-03-11 is still running" in (
        day_sessions("SPY", my_data=True, api=api, now=inside).text
    )


def test_a_daily_file_cannot_serve_half_hours() -> None:
    days = pd.DataFrame({"time": pd.bdate_range("2024-01-01", periods=5), "close": 100.0})
    days = days.assign(open=100.0, high=100.0, low=100.0, volume=1.0)
    userdata.import_csv("RIVER", days.to_csv(index=False))
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    text = day_sessions("RIVER", my_data=True, api=api, now=NOW).text
    assert "RIVER was imported as 1d; cannot serve 30m" in text


@pytest.mark.parametrize("case", FAULTS)
def test_a_price_jump_or_a_hole_between_sessions_is_named(case: str) -> None:
    bars, wanted = FAULTS[case]
    check_faults(day_sessions("SPY", api=Api(bars), now=AFTER).text, wanted)
