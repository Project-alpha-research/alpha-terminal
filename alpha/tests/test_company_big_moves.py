"""Do big moves without a filing come back: made-up filings on a temporary bars library."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import many
from alpha_terminal.company.big_moves import big_moves
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.terminal_api import TerminalApi
from sec_companies import Companies
from sec_wire import CONTACT

M = 80  # the bar of the big day: Thursday 2018-03-22, in New York's summer time
COUNT = 200
DAYS = pd.date_range("2018-01-01", periods=COUNT)
WITH, WITHOUT = "with a filing", "without a filing"


def bars(moves: dict[int, float], days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    """Changes of +1% and -1% in turn, but for `moves`; the close before bar `M` is 100."""
    change = np.where(np.arange(COUNT) % 2, 0.01, -0.01)
    for bar, size in moves.items():
        change[bar] = size
    close = np.cumprod(1 + change)
    close *= 100 / close[M - 1]
    opened = np.r_[close[0], close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    return pd.DataFrame(prices, index=days)


UP, DOWN = bars({M: 0.05}), bars({M: -0.05})


def filing(bar: int, time: str, number: int = 1, form: str = "8-K", days=DAYS) -> tuple:
    """A filing taken at `time` UTC on the day of `bar`, which is also its filing day."""
    day = f"{days[bar]:%Y-%m-%d}"
    return (number, form, day, f"{day}T{time}:00.000Z", "8.01", "a.htm")


def fill(frames: dict[str, pd.DataFrame], asset_class: str = "stock") -> None:
    known = {Market(name, asset_class): CleanBars(df, 0, {}) for name, df in frames.items()}
    today = max(df.index[-1] for df in frames.values()).date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch):
    owner_settings.save_sec_contact(CONTACT)

    def make(lists: dict[str, list[tuple]]) -> Companies:
        wire = Companies(lists)
        monkeypatch.setattr(many, "SecClient", wire.client)
        return wire

    return make


def groups(result, symbol: str = "AAA") -> dict[int, str]:
    """The group of each big day, by the start of its bar."""
    return {day["match_ts"]: day["group"] for day in result.data["days"].get(symbol, [])}


def start(bar: int, days: pd.DatetimeIndex = DAYS) -> int:
    return int(days[bar].timestamp())


@pytest.mark.parametrize(
    ("bar", "time", "form", "group"),
    [
        (M - 1, "21:05", "8-K", WITH),
        (M - 1, "21:05", "10-Q", WITH),
        (M - 1, "21:05", "10-K", WITH),
        (M - 1, "21:05", "8-K/A", WITHOUT),
        (M - 1, "21:05", "4", WITHOUT),
        (M - 1, "15:00", "8-K", WITHOUT),
        (M, "12:00", "8-K", WITH),
        (M + 1, "00:30", "8-K", WITHOUT),
    ],
)
def test_the_window_of_a_big_day(sec, bar, time, form, group) -> None:
    fill({"AAA": UP})
    sec({"AAA": [filing(bar, time, form=form)]})
    assert groups(big_moves()) == {start(M): f"up, {group}"}


def test_a_friday_evening_filing_counts_for_monday(sec) -> None:
    days = pd.bdate_range("2018-01-01", periods=COUNT)
    assert days[M].day_name() == "Monday"
    fill({"AAA": bars({M: 0.05}, days)})
    sec({"AAA": [filing(M - 1, "21:05", days=days)]})
    assert groups(big_moves()) == {start(M, days): f"up, {WITH}"}


def test_the_size_is_measured_by_the_60_changes_before(sec) -> None:
    # Sixty changes of +1% and -1% have a sample deviation of 1.0084%, so 3 of them are 3.025%.
    frames = {"AAA": bars({M: 0.0302}), "BBB": bars({M: 0.0303}), "CCC": bars({60: 0.05})}
    # A jump one bar before the 60 changes does not count in them.
    frames["DDD"] = bars({M - 61: 0.5, M: 0.0303})
    fill(frames)
    sec({name: [] for name in frames})
    got = big_moves()
    assert groups(got, "AAA") == {}
    assert start(M) in groups(got, "BBB") and start(M) in groups(got, "DDD")
    # Bar 60 has only 59 changes before it.
    assert groups(got, "CCC") == {}


def test_what_buying_after_a_fall_returned(sec) -> None:
    flat = {M + 1: 0.0, M + 2: 0.0, M + 3: 0.0, M + 4: 0.0, M + 5: 0.02}
    frame = bars({M: -0.05} | flat)
    assert frame["open"].iloc[M + 1] == pytest.approx(95)
    assert frame["close"].iloc[M + 5] == pytest.approx(96.9)
    fill({"AAA": frame})
    sec({"AAA": []})
    got = big_moves()
    row = got.data["groups"][f"down, {WITHOUT}"][5]
    assert (row["n"], row["markets"]) == (1, 1)
    assert row["mean"] == pytest.approx(0.018, abs=1e-9)
    counts = {name: rows[5]["n"] for name, rows in got.data["groups"].items()}
    assert counts == {
        f"up, {WITH}": 0,
        f"up, {WITHOUT}": 0,
        f"down, {WITH}": 0,
        f"down, {WITHOUT}": 1,
    }
    text = str(got)
    assert "mean +1.80%" in text and "0.10% a side" in text
    assert "a positive mean after a fall is a move back, after a rise a move on" in text
    assert "No filing does not mean no news." in text and "Chan 2003" in text
    assert "UTC days; stock lists hold survivors only" in text
    assert f"Library's last day: {DAYS[-1]:%Y-%m-%d}." in text
    assert "1 of 1 companies read." in text
    assert "| earlier diff | recent diff" in text and len(text) < 3000
    free = big_moves(commission_pct=0)
    assert free.data["groups"][f"down, {WITHOUT}"][5]["mean"] == pytest.approx(0.02, abs=1e-9)
    assert "not after costs" in str(free)


def test_a_few_big_days_months_apart_have_no_range_and_say_why(sec) -> None:
    fill({"AAA": bars({M: -0.05, M + 70: -0.05})})
    sec({"AAA": []})
    got = big_moves()
    row = got.data["groups"][f"down, {WITHOUT}"][5]
    assert (row["n"], row["range"]) == (2, None) and row["blocks"] >= 2
    assert "(no range, too few big days)" in str(got)


def test_later_bars_and_later_filings_change_no_group(sec) -> None:
    later = DOWN.copy()
    later.iloc[M + 1 :, :4] *= np.linspace(1, 9, COUNT - M - 1)[:, None]
    fill({"AAA": DOWN, "BBB": later, "CCC": DOWN.iloc[: M + 1]})
    sec({"AAA": [], "BBB": [filing(M + 1, "12:00"), filing(M + 1, "21:05", 2)], "CCC": []})
    got = big_moves()
    for name in ("AAA", "BBB", "CCC"):
        first = min(groups(got, name))
        assert (first, groups(got, name)[first]) == (start(M), f"down, {WITHOUT}")


def test_a_big_day_before_the_list_begins_is_in_no_group(sec) -> None:
    days = pd.date_range("2015-08-01", periods=COUNT)  # the lists are read from 2016 on
    late = 170
    assert days[M].year == 2015 and days[late].year == 2016
    fill({"AAA": bars({M: 0.05, late: 0.08}, days)})
    wire = sec({"AAA": [filing(late, "12:00", days=days)]})
    got = big_moves()
    assert groups(got) == {start(late, days): f"up, {WITH}"}
    assert got.data["left_out"]["before_list"] == 1
    assert "1 before the first day of the SEC's list that was read" in str(got)
    assert wire.opened() == [1]


def test_a_big_day_after_the_list_was_read_is_in_no_group(sec) -> None:
    today = pd.Timestamp(datetime.now(UTC).date())
    days = pd.date_range(end=today - pd.Timedelta(days=1), periods=COUNT)
    fill({"AAA": bars({COUNT - 3: 0.05}, days)})
    sec({"AAA": [filing(M, "12:00", days=days)]})
    assert groups(big_moves((1,))) == {start(COUNT - 3, days): f"up, {WITHOUT}"}
    (about,) = state_dir().glob("company/*/filings.json")
    old = (datetime.now(UTC) - timedelta(days=4)).isoformat()
    about.write_text(json.dumps(json.loads(about.read_text()) | {"read_at": old}))
    got = big_moves((1,))
    assert groups(got) == {}
    assert "1 that ended after the SEC's list was read" in str(got)


def test_only_the_filings_near_a_big_day_are_opened(sec) -> None:
    fill({"AAA": UP, "BBB": bars({})})
    rows = [
        filing(M - 30, "12:00", 1),
        filing(M - 4, "12:00", 2),
        filing(M - 1, "21:05", 3),
        filing(M - 1, "21:05", 4, "4"),
        filing(M - 1, "21:05", 5, "8-K/A"),
        filing(M + 3, "12:00", 6),
    ]
    wire = sec({"AAA": rows, "BBB": rows})
    assert groups(big_moves()) == {start(M): f"up, {WITH}"}
    assert wire.opened() == [3]


def test_a_filing_without_its_time_takes_its_day_out(sec) -> None:
    fill({"AAA": UP, "BBB": UP, "CCC": UP})
    near = filing(M, "12:00", 1)
    wire = sec({"AAA": [near], "BBB": [near, filing(M, "13:00", 2)], "CCC": []})
    wire.headers = {1: None}
    got = big_moves()
    assert groups(got, "AAA") == {}
    # Another filing with a time lies in the window, so the day had one.
    assert groups(got, "BBB") == {start(M): f"up, {WITH}"}
    assert groups(got, "CCC") == {start(M): f"up, {WITHOUT}"}
    assert got.data["left_out"]["no_time"] == 1
    assert "1 with a filing near it for which the SEC gave no time" in str(got)
    assert "wait" not in str(got)


def test_an_evening_filing_with_a_day_set_back_is_known_the_next_morning(sec) -> None:
    # 22:10 UTC is 18:10 in New York; the filing day is that same day.
    evening = [filing(M, "22:10")]
    fill({"AAA": UP, "BBB": bars({M + 1: 0.05})})
    sec({"AAA": evening, "BBB": evening})
    got = big_moves()
    assert groups(got, "AAA") == {start(M): f"up, {WITHOUT}"}
    assert groups(got, "BBB") == {start(M + 1): f"up, {WITH}"}


def test_a_company_that_waits_is_in_no_figure(sec, monkeypatch) -> None:
    fill({"AAA": UP, "BBB": UP})
    near = [filing(M - 1, "21:05", 1), filing(M, "12:00", 2)]
    wire = sec({"AAA": near, "BBB": near})
    monkeypatch.setattr(many, "monotonic", lambda: wire.now)
    # The tickers, two lists and three headers: the time is used before the fourth.
    got = big_moves(seconds=0.9)
    assert list(got.data["days"]) == ["AAA"] and got.data["markets"] == 1
    assert got.data["waiting"] == {"BBB": 1}
    assert (
        "1 company waits and is not in the figures yet: 1 filing must still be opened to see when "
        "the SEC took it, at most 5 a second, so at least 1 second. Ask again to go on." in str(got)
    )
    assert len(wire.opened()) == 3
    second = big_moves()
    assert len(wire.opened()) == 4
    assert list(second.data["days"]) == ["AAA", "BBB"] and second.data["waiting"] == {}


def test_a_refused_header_ends_the_reading_and_is_told(sec) -> None:
    fill({"AAA": UP, "BBB": UP})
    wire = sec({"AAA": [filing(M, "12:00")], "BBB": [filing(M, "12:00")]})
    many.filings_of(["AAA", "BBB"], 100)
    wire.status = 403
    before = len(read_rows())
    text = str(big_moves())
    assert "2 companies wait and are not in the figures yet: 2 filings must still" in text
    assert text.count("The SEC's server refused the request.") == 1
    assert "no figures" in text and len(read_rows()) == before


def test_one_ledger_row_counts_the_four_groups(sec) -> None:
    fill({"AAA": UP, "BBB": DOWN})
    sec({"AAA": [], "BBB": []})
    before = len(read_rows())
    got = big_moves(horizons=(5, 20, 60))
    rows = read_rows()
    assert len(rows) == before + 1
    assert (rows[-1]["kind"], rows[-1]["variants"]) == ("setup_many", 2 * 3 * 4)
    assert rows[-1]["options"]["name"] == "big moves"
    assert f"Recorded as run {got.data['run_id']}, 24 tries." in str(got)


def test_bars_that_cannot_be_read_and_unknown_companies_are_counted(sec) -> None:
    fill({"AAA": UP, "BBB": UP, "ZZZ": UP})
    wire = sec({"AAA": [], "BBB": [filing(M, "12:00")]})
    (path,) = state_dir().rglob("BBB*.csv.gz")
    path.write_bytes(b"broken")
    got = big_moves()
    assert list(got.data["days"]) == ["AAA"] and got.data["markets"] == 1
    assert wire.opened() == []
    assert "The bars of 1 company could not be read." in str(got)
    assert "2 of 3 companies read, 1 unknown to the SEC or not readable." in str(got)


def test_a_company_that_files_none_of_these_forms_is_told(sec) -> None:
    fill({"AAA": UP, "BBB": UP})
    sec({"AAA": [filing(M, "12:00", form="6-K")], "BBB": [filing(M - 30, "12:00")]})
    got = big_moves()
    assert groups(got, "AAA") == groups(got, "BBB") == {start(M): f"up, {WITHOUT}"}
    assert "1 company has no 8-K, 10-Q or 10-K in its list, as most foreign ones do" in str(got)


def test_without_stocks_or_a_usable_horizon_it_is_one_sentence(sec) -> None:
    wire = sec({"AAA": []})
    assert "bars library is empty" in str(big_moves())
    assert "1 or more" in str(big_moves(horizons=(0,)))
    fill({"AAA": UP}, "etf")
    assert "holds no stocks" in str(big_moves())
    assert wire.calls == []


def test_a_long_text_loses_its_parts_first_and_says_so(sec) -> None:
    fill({"AAA": UP, "BBB": DOWN})
    near = [filing(M, "12:00")]
    sec({"AAA": near, "BBB": near})
    text = str(big_moves(horizons=tuple(range(1, 9))))
    assert len(text) < 3000
    assert "The earlier and recent parts are left out to keep this short" in text
    assert "earlier diff" not in text and "h=8 n=1" in text
    text = str(big_moves(horizons=tuple(range(1, 31))))
    assert len(text) < 3000 and "more lines of the table are left out" in text
