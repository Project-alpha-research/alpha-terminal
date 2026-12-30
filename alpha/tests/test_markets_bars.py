"""Daily bars: fetch, clean, pace and line up in one panel. Cases 1-15 of the home-bars order."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.markets.bars import (
    BAD_CLOSE,
    DUPLICATE,
    GAP,
    JUMP_FOUND,
    MISPLACED,
    SHORT,
    CleanBars,
    Pacer,
    bars_per_month,
    bars_per_year,
    build_panel,
    clean_daily_bars,
    fetch_daily_bars,
    footer_line,
)
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.terminal_api import TerminalApi

FRI = 1796342400  # 2026-12-04 00:00 UTC
DAY = 86400
COLUMNS = ["open", "high", "low", "close", "volume"]


def raw(rows: list[tuple[float, float]]) -> pd.DataFrame:
    """Frame from (epoch seconds, close) pairs, in the order given."""
    return pd.DataFrame(
        {
            "open": [c for _, c in rows],
            "high": [c for _, c in rows],
            "low": [c for _, c in rows],
            "close": [c for _, c in rows],
            "volume": 1.0,
        },
        index=pd.to_datetime([t for t, _ in rows], unit="s"),
    )


def weekdays(count: int, end: str = "2026-12-04", close: float = 100.0) -> pd.DataFrame:
    days = sessions("2020-01-01", end)[-count:]
    frame = pd.DataFrame(close, index=days, columns=COLUMNS)
    return frame


def days_ending(count: int, end: str) -> pd.DataFrame:
    return pd.DataFrame(100.0, index=pd.date_range(end=end, periods=count), columns=COLUMNS)


def utc(day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


FRI_TO_MON = [(FRI, 10.0), (FRI + DAY, 11.0), (FRI + 2 * DAY, 12.0), (FRI + 3 * DAY, 13.0)]


def kept_days(result: CleanBars) -> list[str]:
    return [f"{d:%m-%d}" for d in result.frame.index]


def test_the_footer_line_names_the_last_bar_day() -> None:
    assert (
        footer_line(pd.Timestamp("2026-12-07"))
        == "UTC daily bars; last bar 2026-12-07; survivors only."
    )


def test_a_stock_loses_the_forming_bar_and_the_weekend() -> None:
    result = clean_daily_bars(raw(FRI_TO_MON), "stock", utc(7, 15))
    assert kept_days(result) == ["12-04"]
    assert result.dropped["forming"] == 1
    assert result.dropped["weekend"] == 2


def test_crypto_keeps_the_weekend() -> None:
    result = clean_daily_bars(raw(FRI_TO_MON), "crypto", utc(7, 15))
    assert kept_days(result) == ["12-04", "12-05", "12-06"]


def test_a_bar_is_complete_once_its_day_has_ended() -> None:
    result = clean_daily_bars(raw(FRI_TO_MON), "stock", utc(8, 0, 30))
    assert kept_days(result) == ["12-04", "12-07"]


def test_a_bar_not_at_midnight_utc_is_dropped() -> None:
    result = clean_daily_bars(raw([(FRI, 10.0), (FRI + 3600, 11.0)]), "crypto", utc(9))
    assert kept_days(result) == ["12-04"]
    assert result.findings & MISPLACED
    assert result.dropped["misplaced"] == 1


def test_a_doubled_day_keeps_the_last_row_received() -> None:
    result = clean_daily_bars(raw([(FRI, 10.0), (FRI, 10.5)]), "crypto", utc(9))
    assert result.frame["close"].tolist() == [10.5]
    assert result.findings & DUPLICATE
    assert result.dropped["duplicate"] == 1


def test_a_missing_or_non_positive_close_is_dropped() -> None:
    rows = [(FRI + 3 * DAY, 0.0), (FRI + 4 * DAY, np.nan), (FRI, 10.0)]
    result = clean_daily_bars(raw(rows), "stock", utc(9))
    assert kept_days(result) == ["12-04"]
    assert result.findings & BAD_CLOSE
    assert result.dropped["bad_close"] == 2


def on_days(*days: str) -> pd.DataFrame:
    return raw([(pd.Timestamp(day).timestamp(), 10.0) for day in days])


@pytest.mark.parametrize(
    ("asset_class", "before", "closed", "after"),
    [
        ("etf", "2024-11-27", "2024-11-28", "2024-11-29"),  # Thanksgiving, before a short day
        ("stock", "2012-10-26", "2012-10-29", "2012-10-31"),  # the storm, closed at short notice
        ("stock", "2025-01-08", "2025-01-09", "2025-01-10"),  # the day of mourning
    ],
)
def test_a_stock_loses_the_bar_of_a_day_the_exchange_was_closed(
    asset_class: str, before: str, closed: str, after: str
) -> None:
    bars = on_days(before, closed, after)
    result = clean_daily_bars(bars, asset_class, utc(9))
    assert kept_days(result) == [before[5:], after[5:]]
    assert result.dropped["closed_day"] == 1 and result.dropped["weekend"] == 0
    for kept_whole in ("crypto", "forex", "futures", "commodity", "index", "volatility", ""):
        result = clean_daily_bars(bars, kept_whole, utc(9))
        assert len(result.frame) == 3 and result.dropped["closed_day"] == 0


def test_a_short_day_and_a_day_outside_the_calendar_stay() -> None:
    # New Year's Day 2022 was a Saturday, which closes no Friday.
    days = ["1989-12-25", "2021-12-31", "2024-07-03", "2024-11-29"]
    result = clean_daily_bars(on_days(*days), "etf", utc(9))
    assert len(result.frame) == 4 and not any(result.dropped.values())


def test_a_hole_longer_than_seven_days_is_found() -> None:
    nov20 = int(pd.Timestamp("2026-11-20").timestamp())
    dec01 = int(pd.Timestamp("2026-12-01").timestamp())
    result = clean_daily_bars(raw([(nov20, 1.0), (dec01, 1.0)]), "crypto", utc(9))
    assert result.findings & GAP


def test_a_hole_of_seven_days_is_not_a_gap() -> None:
    first = int(pd.Timestamp("2026-11-20").timestamp())
    result = clean_daily_bars(raw([(first, 1.0), (first + 7 * DAY, 1.0)]), "crypto", utc(9))
    assert not result.findings & GAP


def test_a_split_that_is_not_adjusted_is_a_jump_for_stocks_not_crypto() -> None:
    rows = [(FRI - 4 * DAY, 100.0), (FRI - 3 * DAY, 26.0)]  # Mon 11-30, Tue 12-01
    assert clean_daily_bars(raw(rows), "stock", utc(9)).findings & JUMP_FOUND
    assert clean_daily_bars(raw(rows), "etf", utc(9)).findings & JUMP_FOUND
    assert not clean_daily_bars(raw(rows), "crypto", utc(9)).findings & JUMP_FOUND


def test_three_hundred_bars_are_enough_and_299_are_short() -> None:
    now = utc(9)
    assert clean_daily_bars(weekdays(299), "stock", now).findings & SHORT
    assert not clean_daily_bars(weekdays(300), "stock", now).findings & SHORT


def test_a_clean_market_has_no_findings() -> None:
    result = clean_daily_bars(weekdays(320), "stock", utc(9))
    assert result.findings == 0
    assert result.dropped == dict.fromkeys(
        ("misplaced", "duplicate", "forming", "weekend", "closed_day", "bad_close"), 0
    )


def test_cleaning_does_not_look_ahead() -> None:
    before = weekdays(320)
    after = before.copy()
    after.iloc[-10:, after.columns.get_loc("close")] = 55.0
    a = clean_daily_bars(before, "stock", utc(9)).frame
    b = clean_daily_bars(after, "stock", utc(9)).frame
    pd.testing.assert_frame_equal(a.iloc[:310], b.iloc[:310])
    assert not a.iloc[310:].equals(b.iloc[310:])


def test_rows_that_arrive_newest_first_are_sorted_ascending() -> None:
    rows = [(FRI + 3 * DAY, 13.0), (FRI, 10.0), (FRI + DAY, 11.0)]
    result = clean_daily_bars(raw(rows), "crypto", utc(9))
    assert result.frame.index.is_monotonic_increasing
    assert result.frame["close"].tolist() == [10.0, 11.0, 13.0]


def test_cleaning_needs_a_time_zone() -> None:
    with pytest.raises(ValueError, match="time zone"):
        clean_daily_bars(weekdays(3), "stock", datetime(2026, 12, 9))


def test_bars_per_year_and_month() -> None:
    assert (bars_per_year("crypto"), bars_per_year("stock")) == (365, 252)
    assert (bars_per_month("crypto"), bars_per_month("etf")) == (30, 21)


@pytest.mark.parametrize(
    ("asset_class", "year", "month"),
    [
        ("stock", 252, 21),
        ("etf", 252, 21),
        ("crypto", 365, 30),
        ("forex", 313, 26),
        ("index", 252, 21),
        ("futures", 313, 26),
        ("commodity", 313, 26),
        ("volatility", 252, 21),
    ],
)
def test_a_market_with_a_sunday_bar_has_six_bars_a_week(
    asset_class: str, year: int, month: int
) -> None:
    assert (bars_per_year(asset_class), bars_per_month(asset_class)) == (year, month)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


def test_the_41st_call_in_a_minute_waits_for_the_first_to_be_a_minute_old() -> None:
    clock = Clock()
    pacer = Pacer(40, clock=clock, sleep=clock.sleep)
    for _ in range(41):
        pacer.wait()
    assert clock.slept == [60.0]


def test_calls_a_minute_apart_do_not_wait() -> None:
    clock = Clock()
    pacer = Pacer(40, clock=clock, sleep=clock.sleep)
    for _ in range(40):
        pacer.wait()
    clock.now = 61.0
    pacer.wait()
    assert clock.slept == []


def test_the_panel_lines_up_markets_on_the_union_of_days() -> None:
    aapl = clean_daily_bars(weekdays(310), "stock", utc(9))
    btc = clean_daily_bars(days_ending(310, "2026-12-07"), "crypto", utc(9))
    panel = build_panel({Market("AAPL", "stock"): aapl, Market("BTC/USD", "crypto"): btc})
    sat, sun = pd.Timestamp("2026-12-05"), pd.Timestamp("2026-12-06")
    assert sat in panel.close.index and sun in panel.close.index
    assert panel.close.index.is_monotonic_increasing
    assert np.isnan(panel.close.loc[sat, "AAPL"]) and np.isnan(panel.close.loc[sun, "AAPL"])
    own = panel.series("close", "AAPL")
    assert sat not in own.index and sun not in own.index
    assert panel.series("close", "BTC/USD").index[-1] == pd.Timestamp("2026-12-07")
    assert panel.classes == {"AAPL": "stock", "BTC/USD": "crypto"}
    for field in (panel.open, panel.high, panel.low):
        assert field.index.equals(panel.close.index)


def test_the_panel_leaves_out_a_market_with_too_few_bars() -> None:
    good = clean_daily_bars(weekdays(310), "stock", utc(9))
    short = clean_daily_bars(weekdays(20), "stock", utc(9))
    panel = build_panel({Market("AAPL", "stock"): good, Market("IPO", "stock"): short})
    assert list(panel.close.columns) == ["AAPL"]


def test_fetching_asks_for_all_the_history_in_one_call() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        rows = [[FRI, 1.0, 2.0, 0.5, 1.5, 10.0], [FRI + DAY, 1.5, 2.5, 1.0, 2.0, 20.0]]
        return httpx.Response(200, json={"candles": rows})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    clock = Clock()
    frame = fetch_daily_bars(
        TerminalApi(client=client), "AAPL", Pacer(40, clock=clock, sleep=clock.sleep)
    )
    assert len(seen) == 1
    assert seen[0].url.path == "/api/candles"
    params = dict(seen[0].url.params)
    assert params == {"provider": "lse", "symbol": "AAPL", "timeframe": "1d", "limit": "5000"}
    assert list(frame.columns) == COLUMNS
    assert frame.index[0] == pd.Timestamp("2026-12-04")
    assert frame["close"].tolist() == [1.5, 2.0]
    assert frame["volume"].dtype == float


def test_fetching_no_candles_gives_an_empty_frame_with_the_columns() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"candles": []})),
        base_url="http://127.0.0.1",
    )
    frame = fetch_daily_bars(TerminalApi(client=client), "AAPL", Pacer(40, clock=Clock()))
    assert frame.empty
    assert list(frame.columns) == COLUMNS
