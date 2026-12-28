"""The New York session on made-up bars: clock changes, short days, and nothing known too early."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.intraday.hours import close_of, is_session
from alpha_terminal.intraday.load import COLUMNS, IntradayError, load_intraday
from alpha_terminal.intraday.sessions import day_table, sessions

NY = "America/New_York"
EARLY_CLOSE = time(13, 0)
NOW = datetime(2024, 3, 20, 12, tzinfo=UTC)


def day_bars(
    day: str, minutes: int = 30, first: str = "04:00", last: str = "20:00"
) -> pd.DataFrame:
    """One New York day; bar i opens at 100 + i, 2 either side, closes 1 above, volume 10."""
    at = pd.date_range(f"{day} {first}", f"{day} {last}", freq=f"{minutes}min", tz=NY)[:-1]
    opens = 100.0 + np.arange(len(at))
    ts = [int(t.timestamp()) for t in at]
    values = [opens, opens + 2, opens - 2, opens + 1, np.full(len(at), 10.0)]
    return pd.DataFrame(dict(zip(COLUMNS, [ts, *values], strict=True)))


def test_exchange_days() -> None:
    closed_2024 = "01-01 01-15 02-19 03-29 05-27 06-19 07-04 09-02 11-28 12-25"
    closed = [d for d in pd.bdate_range("2024-01-01", "2024-12-31") if not is_session(d.date())]
    assert [f"{d:%m-%d}" for d in closed] == closed_2024.split()
    # A Saturday New Year is not kept; Juneteenth counts from 2022; one day of mourning.
    assert is_session(date(2021, 12, 31))
    assert is_session(date(2021, 6, 18)) and not is_session(date(2022, 6, 20))
    assert not is_session(date(2025, 1, 9))
    early = [
        d for d in pd.date_range("2024-01-01", "2024-12-31") if close_of(d.date()) == EARLY_CLOSE
    ]
    assert [f"{d:%m-%d}" for d in early] == ["07-03", "11-29", "12-24"]
    assert close_of(date(2026, 7, 3)) != EARLY_CLOSE  # closed all day


def test_a_clock_change_moves_the_session_in_utc_only() -> None:
    bars = pd.concat([day_bars("2024-03-08"), day_bars("2024-03-11")], ignore_index=True)
    marked = sessions(bars)
    inside = marked[marked["regular"]]
    assert inside.groupby("day").size().tolist() == [13, 13]
    first = pd.to_datetime(inside.groupby("day")["ts"].first(), unit="s")
    assert [t.strftime("%H:%M") for t in first] == ["14:30", "13:30"]
    assert inside["minute"].iloc[0] == 0
    assert inside["last"].sum() == 2
    assert marked.loc[~marked["regular"], "vwap"].isna().all()


def test_a_short_day_and_a_closed_day() -> None:
    marked = sessions(
        pd.concat([day_bars("2024-07-03"), day_bars("2024-07-04")], ignore_index=True)
    )
    assert marked["regular"].sum() == 7  # 09:30 to 13:00
    assert marked.loc[marked["last"], "minute"].tolist() == [180]


def test_values_by_hand_and_the_opening_range_only_after_its_end() -> None:
    marked = sessions(day_bars("2024-03-11", 5, "09:00", "16:30"), "5m", opening=30)
    inside = marked[marked["regular"]].reset_index(drop=True)
    # The bar at 09:30 is bar 6 of the list: it opens at 106.
    assert (len(inside), inside["day_open"].iloc[0], inside["day_open"].iloc[-1]) == (78, 106, 106)
    assert (inside["day_high"].iloc[3], inside["day_low"].iloc[3]) == (111, 104)
    assert inside["range_high"].iloc[:5].isna().all() and inside["range_low"].iloc[:5].isna().all()
    assert (inside["range_high"].iloc[5], inside["range_low"].iloc[5]) == (113, 104)
    assert inside["range_high"].iloc[77] == 113
    # Typical price of bar i is open + 1/3; the mean of 106 and 107 is 106.5.
    assert inside["vwap"].iloc[1] == pytest.approx(106.5 + 1 / 3)
    assert inside["prior_close"].isna().all()


def test_one_hour_bars_start_half_an_hour_late() -> None:
    marked = sessions(day_bars("2024-03-11", 60), "1h", opening=60)
    assert marked.loc[marked["regular"], "minute"].tolist() == [30, 90, 150, 210, 270, 330]
    assert day_table(marked, "1h")["bars"].tolist() == [6]
    with pytest.raises(IntradayError, match="30 minutes does not fit"):
        sessions(day_bars("2024-03-11", 60), "1h")


def test_day_table_and_the_night() -> None:
    days = ["2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12", "2024-03-13"]
    bars = pd.concat([day_bars(d) for d in days], ignore_index=True)
    marked = sessions(bars)
    # The last half hour of the 11th is missing, so that session is left out.
    lost = marked["day"].eq(date(2024, 3, 11)) & marked["last"]
    table = day_table(sessions(bars[~lost.to_numpy()]))
    assert [str(d) for d in table.index] == ["2024-03-07", "2024-03-08", "2024-03-12", "2024-03-13"]
    assert table.attrs["incomplete"] == 1
    # The session holds bars 11 to 23 of each day.
    assert table[["open", "high", "low", "close"]].iloc[0].tolist() == [111, 125, 109, 124]
    assert table[["first_close", "last_open"]].iloc[0].tolist() == [112, 123]
    assert table["prior_close"].fillna(-1).tolist() == [-1, 124, -1, 124]


def test_later_bars_change_no_earlier_value() -> None:
    rng = np.random.default_rng(3)
    bars = pd.concat([day_bars(d) for d in ("2024-03-07", "2024-03-08", "2024-03-11")])
    bars[["open", "high", "low", "close"]] += rng.normal(0, 1, (len(bars), 1))
    whole = sessions(bars)
    for cut in range(1, len(bars), 5):
        pd.testing.assert_frame_equal(sessions(bars.iloc[:cut]), whole.iloc[:cut])


class Api:
    """The terminal's candle route: the oldest 5,000 bars from `start` on."""

    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars, self.calls = bars, []

    def get(self, path: str, params: dict) -> dict:
        assert (path, params["provider"], params["limit"]) == ("/api/candles", "lse", 5000)
        self.calls.append(params["start"])
        page = self.bars[self.bars["ts"] >= params["start"]].head(5000)
        return {"candles": page.to_numpy().tolist()}


def test_pages_then_only_the_newest_bars_and_all_again_after_a_split() -> None:
    count = 12_000
    end = int(NOW.timestamp()) + 900  # the last bar is still forming
    ts = end - 1800 * np.arange(count, 0, -1)
    price = 100 + np.sin(np.arange(count))
    bars = pd.DataFrame({"ts": ts, "open": price, "high": price, "low": price, "close": price})
    bars["volume"] = 1.0
    api = Api(bars)
    first = load_intraday("BTC/USD", api=api, now=NOW)
    assert (len(first), len(api.calls)) == (count - 1, 3)
    assert "LSE has none before" in first.attrs["note"]
    api.calls.clear()
    later = load_intraday("BTC/USD", api=api, now=NOW + timedelta(minutes=30))
    assert (len(later), len(api.calls)) == (count, 1)
    api.calls.clear()
    api.bars = bars.assign(**{c: bars[c] / 4 for c in ("open", "high", "low", "close")})
    split = load_intraday("BTC/USD", api=api, now=NOW + timedelta(minutes=30))
    assert len(api.calls) == 4
    assert split["close"].max() < 26
    with pytest.raises(IntradayError, match="no 5m bars"):
        load_intraday("ZZZ", "5m", api=Api(bars.iloc[:0]), now=NOW)


def test_the_close_of_the_session_before_stands_on_each_bar() -> None:
    days = [day_bars(d) for d in ("2024-03-07", "2024-03-08", "2024-03-11")]
    days[1][["open", "high", "low", "close"]] += 50
    marked = sessions(pd.concat(days, ignore_index=True))
    inside = marked[marked["regular"]].groupby("day")["prior_close"]
    # Bar 23 is the last of a session and closes at 124, and 50 higher on the 8th.
    assert inside.nunique().tolist() == [0, 1, 1]
    assert inside.first().fillna(-1).tolist() == [-1, 124, 174]


@pytest.mark.parametrize(("timeframe", "years"), [("5m", 2), ("15m", 5), ("30m", 10), ("1h", 10)])
def test_how_far_back_a_first_read_goes(timeframe: str, years: int) -> None:
    begin = int((NOW - timedelta(days=365.25 * years)).timestamp())
    step = 60 * {"5m": 5, "15m": 15, "30m": 30, "1h": 60}[timeframe]
    at = [begin + 5 * 86_400, int(NOW.timestamp()) - step, int(NOW.timestamp()) - step + 60]
    api = Api(pd.DataFrame([[t, 1.0, 1.0, 1.0, 1.0, 1.0] for t in at], columns=COLUMNS))
    bars = load_intraday("AAA", timeframe, api=api, now=NOW)
    assert api.calls == [begin]
    assert bars["ts"].tolist() == at[:2]  # the last one is still forming
    # Bars from the first days on mean that the span asked for is the limit, not LSE.
    assert "LSE has none before" not in bars.attrs["note"]
    first = f"{datetime.fromtimestamp(at[0], UTC):%Y-%m-%d}"
    assert bars.attrs["note"] == f"{timeframe} bars from {first} to 2024-03-20 (2 bars)."
