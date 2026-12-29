"""The three entries of a recorded run side by side, on made-up daily and half-hour bars."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.intraday.entry import entry_timing
from alpha_terminal.intraday.sessions import sessions
from alpha_terminal.intraday.timing import Signal, compare

DAY = 86_400
FREE = {"commission_pct": 0.0, "capital": 1000.0}
NY = "America/New_York"


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def second(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").timestamp())


def half_hours(first: str, last: str, zone: str = "UTC", hours: tuple[int, int] = (0, 24)):
    """Flat half-hour bars at 100 from `first` to `last` inside `hours` of the weekdays (stocks)."""
    at = pd.date_range(first, last, freq="30min", tz=zone)[:-1]
    if zone == NY:
        at = at[(at.hour >= hours[0]) & (at.hour < hours[1]) & (at.day_of_week < 5)]
    ts = np.array([int(t.timestamp()) for t in at])
    frame = pd.DataFrame({"ts": ts, **{c: 100.0 for c in ("open", "high", "low", "close")}})
    return frame.assign(volume=1.0)


def daily(intraday: pd.DataFrame) -> pd.DataFrame:
    """The daily bars, by UTC day, that these half hours add up to."""
    by_day = intraday.groupby(intraday["ts"] // DAY * DAY)
    bars = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return by_day.agg(bars).rename_axis("ts").reset_index()


class Api:
    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars = bars

    def get(self, path: str, params: dict) -> dict:
        page = self.bars[self.bars["ts"] >= params["start"]].head(params["limit"])
        return {"candles": page.to_numpy().tolist()}


def run_of(days: pd.DataFrame, trades: list[dict], symbol: str, options: dict | None = None) -> int:
    script = f"trades = {trades!r}"
    AlphaEngine().run(script, days, symbol, "1d", dict(options or FREE))
    return len(read_rows())


def after(bars: pd.DataFrame) -> datetime:
    return datetime.fromtimestamp(int(bars["ts"].iloc[-1]) + 1800, UTC)


def set_price(bars: pd.DataFrame, rows, opened: float, closed: float) -> None:
    bars.loc[rows, ["open", "close"]] = opened, closed
    bars.loc[rows, "high"], bars.loc[rows, "low"] = max(opened, closed), min(opened, closed)


def coin() -> pd.DataFrame:
    """Five days. Trade 1 (day 0 to 1) dips and fills at 99, trade 2 (day 2 to 3) never does."""
    bars = half_hours("2026-03-02", "2026-03-07")
    set_price(bars, 1, 100, 99)  # the second half hour closes lower
    set_price(bars, 2, 99, 100)  # so the third opens at 99
    set_price(bars, slice(48, 95), 105, 105)
    for i in range(97, 144):  # day 2 rises in every half hour, from 100 to 110
        set_price(bars, i, 100 + 10 * (i - 97) / 47, 100 + 10 * (i - 96) / 47)
    set_price(bars, slice(144, 239), 110, 110)
    return bars


COIN_TRADES = [{"entry_i": 0, "exit_i": 1}, {"entry_i": 2, "exit_i": 3}]


def test_two_signals_by_hand_one_filled_and_one_missed() -> None:
    bars = coin()
    run = run_of(daily(bars), COIN_TRADES, "BTC/USD")
    before = read_rows()[0]
    found = entry_timing(run, api=Api(bars), now=after(bars))
    # The run: 100 to 105 and 100 to 110. The pullback: 99 to 105, and nothing.
    own, first, pullback = (found.data[k] for k in ("own", "first", "pullback"))
    assert (own["signals"], own["filled"], own["missed"]) == (2, 2, 0)
    assert own["per_signal"] == first["per_signal"] == pytest.approx(7.5)
    assert (pullback["signals"], pullback["filled"], pullback["missed"]) == (2, 1, 1)
    assert pullback["per_filled"] == pytest.approx(100 * (105 / 99 - 1))
    assert pullback["per_signal"] == pytest.approx(50 * (105 / 99 - 1))
    assert (
        "1 of 2 signals never came back. At the first price they gave +10.00% on average, "
        "the others +5.00%." in found.text
    )
    assert "Pullback: 2 signals, 1 filled, 1 missed; mean +3.03% per signal, +6.06% per filled" in (
        found.text
    )
    assert found.text.startswith(f"Run {run}: BTC/USD 1d, 2026-03-02")
    assert "not after costs" in found.text
    assert "The run's own entry: 2 signals" in found.text
    assert "First 30m price after it: 2 signals" in found.text
    assert found.text.endswith(SURVIVORS)
    assert len(found.text) < 3000
    # One more row of its own kind, two tries, and the run itself as it was.
    rows = read_rows()
    assert [r["kind"] for r in rows] == ["run", "look"]
    assert (rows[1]["variants"], rows[1]["look"]) == (2, "entry_timing")
    assert (rows[1]["options"]["timeframe"], rows[1]["options"]["wait"]) == ("30m", 48)
    assert rows[0] == before


def test_a_run_on_the_owners_file_says_that_the_short_bars_are_from_lse() -> None:
    bars = coin()
    source = "My Data file 'BTC/USD', a local file and not LSE market data"
    told = "The run is on a My Data file, and the 30m bars are LSE's."
    for options, said in (({**FREE, "alpha_data_source": source}, True), (FREE, False)):
        run = run_of(daily(bars), COIN_TRADES, "BTC/USD", options)
        assert (told in entry_timing(run, api=Api(bars), now=after(bars)).text) == said


def test_the_commission_of_the_run_is_taken_on_both_sides() -> None:
    bars = coin()
    run = run_of(daily(bars), COIN_TRADES[:1], "BTC/USD", {**FREE, "commission_pct": 0.1})
    found = entry_timing(run, api=Api(bars), now=after(bars))
    assert found.data["own"]["per_signal"] == pytest.approx(5 - 0.205)
    assert found.data["pullback"]["per_filled"] == pytest.approx(
        100 * (105 / 99 - 1) - 0.1 * (1 + 105 / 99)
    )
    assert "commission 0.10% a side" in found.text


def test_filled_and_missed_are_all_signals_over_random_trades() -> None:
    rng = np.random.default_rng(4)
    ts = 1800 * np.arange(48 * 60)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(ts))))
    bars = pd.DataFrame({"ts": ts, "open": np.r_[100.0, closes[:-1]], "close": closes})
    begin = rng.integers(0, 50 * 48, 200)
    last = begin + rng.integers(1, 9 * 48, 200)
    signals = [
        Signal(int(ts[a]), int(ts[b]), closes[a], closes[b], int(side))
        for a, b, side in zip(begin, last, rng.choice([-1, 1], 200), strict=True)
    ]
    missed = []
    for wait in (2, 13, 48):
        found = compare(signals, bars, wait, 0.1)
        assert found["filled"] + found["missed"] == found["covered"] == 200
        missed.append(found["missed"])
    assert missed[0] > missed[1] >= missed[2]


def test_later_bars_change_nothing() -> None:
    bars = coin()
    run = run_of(daily(bars), COIN_TRADES, "BTC/USD")
    whole = entry_timing(run, api=Api(bars), now=after(bars)).data
    changed = bars.copy()
    changed.loc[changed["ts"] >= second("2026-03-06"), ["open", "high", "low", "close"]] = 7.0
    # A new market name, so the bars kept from the first call are not read again.
    other = run_of(daily(bars), COIN_TRADES, "ETH/USD")
    again = entry_timing(other, api=Api(changed), now=after(bars)).data
    assert again["pullback"] == whole["pullback"] and again["first"] == whole["first"]


# A stock: the session follows the daily bar's first price


def stock_run(first: str, last: str, entry_day: str, exit_day: str, dip: float = 0.0):
    """Half hours from 04:00 to 20:00 New York; the bar of 10:00 on the entry's session dips."""
    bars = half_hours(first, last, NY, (4, 20))
    days = daily(bars)
    place = {int(t): i for i, t in enumerate(days["ts"])}
    trade = {"entry_i": place[second(entry_day)], "exit_i": place[second(exit_day)]}
    return bars, days, trade


@pytest.mark.parametrize(
    ("first", "last", "entry", "leave", "opens_at"),
    [
        # 00:00 UTC on Tuesday 6 January looks at 09:30 New York of that day, 14:30 UTC.
        ("2026-01-05", "2026-01-10", "2026-01-06", "2026-01-08", "2026-01-06 14:30"),
        # The clocks change on Sunday 8 March: on Monday 09:30 is 13:30 UTC.
        ("2026-03-05", "2026-03-13", "2026-03-09", "2026-03-11", "2026-03-09 13:30"),
        # Friday 3 July 2026 is kept as the holiday; the next session is Monday.
        ("2026-06-30", "2026-07-09", "2026-07-03", "2026-07-08", "2026-07-06 13:30"),
    ],
    ids=["weekday", "clock-change", "fourth-of-july"],
)
def test_a_stock_looks_at_the_session_that_follows(first, last, entry, leave, opens_at) -> None:
    bars, days, trade = stock_run(first, last, entry, leave)
    # Prices outside the session are wild; none of them may be used.
    inside = sessions(bars)["regular"].to_numpy()
    begin = bars.index[bars["ts"] == second(opens_at)][0]
    set_price(bars, begin, 101, 101)
    set_price(bars, begin + 1, 101, 99)  # closes lower: the fill is at 98, the next open
    set_price(bars, begin + 2, 98, 100)
    set_price(bars, ~inside, 150, 50)
    run = run_of(days, [trade], "SPY")
    found = entry_timing(run, api=Api(bars), now=after(bars))
    signal = found.data["signals"][0]
    assert signal["first_ts"] == second(opens_at)
    assert signal["first_price"] == 101
    assert found.data["own"]["per_signal"] == pytest.approx(0)
    assert found.data["first"]["per_signal"] == pytest.approx(100 * (100 / 101 - 1))
    assert found.data["pullback"]["per_filled"] == pytest.approx(100 * (100 / 98 - 1))
    assert "First price of the session (09:30)" in found.text
    assert "The run's own entry (at the start of a UTC day this is a trade outside" in found.text


def test_a_close_entry_begins_one_day_later() -> None:
    bars = half_hours("2026-01-05", "2026-01-10", NY, (4, 20))
    # The last half hour of Tuesday's UTC day closes at 102, so the bar's close is not its open.
    set_price(bars, bars.index[bars["ts"] == second("2026-01-06 23:30")][0], 100, 102)
    days = daily(bars)
    place = days.index[days["ts"] == second("2026-01-06")][0]
    trade = {"entry_i": int(place), "entry": 102.0, "exit_i": int(place) + 2}
    found = entry_timing(run_of(days, [trade], "SPY"), api=Api(bars), now=after(bars))
    assert found.data["signals"][0]["first_ts"] == second("2026-01-07 14:30")
    # The run bought at a close, so the text may not say that every entry is at an open.
    assert "Every entry is at the open" not in found.text
    assert "The first price and the pullback are the opens of bars" in found.text


def test_a_trade_over_before_the_session_is_left_out_of_all_three() -> None:
    bars, days, trade = stock_run("2026-06-30", "2026-07-09", "2026-07-03", "2026-07-08")
    # In at the first price of Friday 3 July, a holiday, and out at the first price of Monday.
    place = trade["entry_i"]
    both = [{"entry_i": place, "exit_i": place + 1}, trade]
    found = entry_timing(run_of(days, both, "SPY"), api=Api(bars), now=after(bars))
    assert found.data["over_before"] == 1
    assert [found.data[k]["signals"] for k in ("own", "first", "pullback")] == [1, 1, 1]
    assert "1 trade was over before the session began" in found.text


def test_a_price_inside_the_bar_has_no_time_and_is_counted() -> None:
    bars = coin()
    days = daily(bars)
    trades = [*COIN_TRADES, {"entry_i": 2, "exit_i": 2, "exit": 104.321}]
    found = entry_timing(run_of(days, trades, "BTC/USD"), api=Api(bars), now=after(bars))
    assert found.data["inside_bar"] == 1
    # In and out at the same moment: there is no bar before the exit.
    nothing = [*COIN_TRADES, {"entry_i": 2, "exit_i": 2}]
    same = entry_timing(run_of(days, nothing, "BTC/USD"), api=Api(bars), now=after(bars))
    assert (same.data["over_before"], same.data["own"]["signals"]) == (1, 2)
    assert "1 trade enters or leaves at a price inside its bar" in found.text
    assert found.data["own"]["signals"] == 2


def test_prices_from_before_a_split_are_left_out() -> None:
    bars = coin()
    run = run_of(daily(bars), COIN_TRADES, "BTC/USD")
    cut = bars.assign(**{c: bars[c] / 4 for c in ("open", "high", "low", "close")})
    found = entry_timing(run, api=Api(cut), now=after(bars))
    assert "own" not in found.data
    assert "2 trades do not fit the prices of the 30m bars" in found.text
    assert len(read_rows()) == 1


def test_signals_before_the_first_bar_are_told() -> None:
    bars = coin()
    days = daily(bars)
    run = run_of(days, COIN_TRADES, "BTC/USD")
    late = bars[bars["ts"] >= second("2026-03-03")]
    found = entry_timing(run, api=Api(late), now=after(bars))
    line = "1 of 2 signals lie inside the 30m bars, which begin on 2026-03-03."
    assert line in found.text
    assert found.data["own"]["signals"] == 1
    none = entry_timing(
        run, "1h", api=Api(bars[bars["ts"] >= second("2026-03-06")]), now=after(bars)
    )
    assert "0 of 2 signals lie inside the 1h bars, which begin on 2026-03-06." in none.text
    assert "per signal" not in none.text
    # The look without figures adds no row.
    assert [r["kind"] for r in read_rows()] == ["run", "look"]


def test_the_range_uses_blocks_of_weeks_and_says_how_many() -> None:
    bars = half_hours("2026-01-01", "2026-04-01")
    rng = np.random.default_rng(2)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(bars))))
    opened = np.r_[100.0, price[:-1]]
    bars = bars.assign(
        open=opened, close=price, high=np.maximum(opened, price), low=np.minimum(opened, price)
    )
    days = daily(bars)
    trades = [{"entry_i": i, "exit_i": i + 2} for i in range(0, len(days) - 3, 3)]
    run = run_of(days, trades, "BTC/USD")
    found = entry_timing(run, api=Api(bars), now=after(bars))
    difference = found.data["difference"]
    assert difference["block_days"] == 7
    assert difference["blocks"] == 13
    low, high = difference["range"]
    assert low < difference["mean"] < high
    gap = found.data["pullback"]["per_signal"] - found.data["first"]["per_signal"]
    assert difference["mean"] == pytest.approx(gap)
    assert re.search(
        r"Pullback less first price, per signal: [+-]\d+\.\d\d% \(95% range", found.text
    )
    assert "13 blocks of 1 week" in found.text
    assert "Earlier two thirds" in found.text
    assert entry_timing(run, api=Api(bars), now=after(bars)).data["difference"] == difference


def test_what_cannot_be_looked_at_is_one_sentence(walk400) -> None:
    api = Api(coin().iloc[:0])
    assert "No run is recorded yet" in entry_timing(1, api=api).text
    AlphaEngine().run("trades = []", walk400, "TEST", "1d", dict(FREE))
    assert "Run 1 has no trades" in entry_timing(1, api=api).text
    hours = walk400.assign(ts=walk400["ts"].iloc[0] + 3600 * np.arange(400))
    script = "trades = [{'entry_i': 1, 'exit_i': 2}]"
    AlphaEngine().run(script, hours, "TEST", "1h", dict(FREE))
    assert (
        entry_timing(2, api=api).text == "Run 2 uses 1h bars. This look needs a run on daily bars."
    )
    assert "There is no run 9" in entry_timing(9, api=api).text
    AlphaEngine().run(script, walk400, "TEST", "1d", dict(FREE))
    assert entry_timing(3, api=api).text == "LSE sent no 30m bars for TEST."
    assert entry_timing(3, "2m", api=api).text.startswith("Bars can be 5m")
    for wait in (1, 0, 2.5):
        assert (
            "wait= must be a whole number of 2 or more bars"
            in entry_timing(3, wait=wait, api=api).text
        )
    assert len(read_rows()) == 3


def test_a_short_waits_for_a_higher_close() -> None:
    bars = coin()
    run = run_of(daily(bars), [{**COIN_TRADES[0], "side": "short"}], "BTC/USD")
    found = entry_timing(run, wait=3, api=Api(bars), now=after(bars))
    # Sold at 100, bought back at 105. The third half hour closes higher; the fourth opens at 100.
    assert found.data["own"]["per_signal"] == pytest.approx(-5)
    assert found.data["pullback"]["per_filled"] == pytest.approx(-5)
    assert found.data["hours_waited"] == 1.5
    assert entry_timing(run, wait=2, api=Api(bars), now=after(bars)).data["pullback"]["missed"] == 1


def test_one_hour_bars_begin_at_ten_and_wait_one_session() -> None:
    bars = half_hours("2026-01-05", "2026-01-10", NY, (4, 20)).iloc[::2].reset_index(drop=True)
    days = daily(bars)
    trade = {"entry_i": 1, "exit_i": 3}
    run = run_of(days, [trade], "SPY")
    found = entry_timing(run, "1h", api=Api(bars), now=after(bars))
    assert found.data["wait"] == 6
    assert found.data["signals"][0]["first_ts"] == second("2026-01-06 15:00")
    assert "First price of the session (10:00): 1 signal, 1 filled, 0 missed" in found.text
    assert entry_timing(run, api=Api(bars), now=after(bars)).data["wait"] == 13


def test_a_split_between_entry_and_exit_leaves_the_trade_out() -> None:
    bars = coin()
    run = run_of(daily(bars), COIN_TRADES, "BTC/USD")
    prices = ["open", "high", "low", "close"]
    # Only the day on which trade 2 leaves is on another level.
    cut = bars["ts"].between(second("2026-03-05"), second("2026-03-06") - 1)
    bars.loc[cut, prices] /= 4
    found = entry_timing(run, api=Api(bars), now=after(bars))
    assert (found.data["not_fitting"], found.data["own"]["signals"]) == (1, 1)
    assert "1 trade does not fit the prices of the 30m bars" in found.text


def test_earlier_and_recent_signals_and_blocks_as_long_as_the_holding_time() -> None:
    bars = coin()
    trades = [{"entry_i": i, "exit_i": i + 1} for i in range(4)]
    text = entry_timing(run_of(daily(bars), trades, "BTC/USD"), api=Api(bars), now=after(bars)).text
    # The last third begins with day 2. Trade 1 gains 1.06 by waiting, and trade 2 misses a loss of
    # 4.76 (105 to 100). Trade 3 misses a gain of 10, and trade 4 (110 to 110) misses nothing.
    assert "Earlier two thirds of the time: +2.91% (2 signals); last third: -5.00% (2 signals)" in (
        text
    )
    flat = half_hours("2026-01-01", "2026-03-01")
    held = [{"entry_i": i, "exit_i": i + 10} for i in (0, 15, 30, 45)]
    found = entry_timing(run_of(daily(flat), held, "ETH/USD"), api=Api(flat), now=after(flat))
    assert found.data["difference"]["block_days"] == 14
    assert "blocks of 2 weeks" in found.text
