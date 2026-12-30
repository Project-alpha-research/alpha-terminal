"""Do stocks keep moving after a report: made-up filings on a temporary bars library."""

from __future__ import annotations

import os
import statistics
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import many
from alpha_terminal.company.after_report import after_report, sorted_reports
from alpha_terminal.company.filings import is_earnings
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.terminal_api import TerminalApi
from sec_companies import Companies
from sec_wire import CONTACT

M = 80  # the bar of the report
COUNT = 200
DAYS = pd.date_range("2018-01-01", periods=COUNT)


def report(bar: int, number: int = 1, time: str = "21:05", filed: int = 0) -> tuple:
    """A results filing on `bar` with its filing day `filed` bars later."""
    day, shown = (f"{DAYS[b]:%Y-%m-%d}" for b in (bar, bar + filed))
    return (number, "8-K", shown, f"{day}T{time}:00.000Z", "2.02,9.01", "a.htm")


def bars(level: float, last: float, m: int = M) -> pd.DataFrame:
    """Small moves before the report, then `level` from bar `m` and `last` from bar `m + 7`."""
    close = np.where(np.arange(COUNT) % 2, 99.9, 100.1)
    close[m - 1] = 100.0
    close[m:] = level
    close[m + 7 :] = last
    opened = np.r_[100.0, close[:-1]]
    opened[m] = level
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    return pd.DataFrame(prices, index=DAYS)


def fill(frames: dict[str, pd.DataFrame], asset_class: str = "stock") -> None:
    known = {Market(symbol, asset_class): CleanBars(f, 0, {}) for symbol, f in frames.items()}
    today = max(f.index[-1] for f in frames.values()).date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch):
    owner_settings.save_sec_contact(CONTACT)

    def make(lists: dict[str, list[tuple]]) -> Companies:
        wire = Companies(lists)
        monkeypatch.setattr(many, "SecClient", wire.client)
        return wire

    return make


def row(result, group: str, horizon: int) -> dict:
    return result.data["groups"][group][horizon]


@pytest.mark.parametrize(
    ("level", "last", "group", "mean"),
    [(105.0, 107.1, "up, larger", 0.018), (95.0, 93.1, "down, larger", -0.022)],
)
def test_the_drift_after_a_large_move(sec, level, last, group, mean) -> None:
    fill({"AAA": bars(level, last)})
    sec({"AAA": [report(M)]})
    before = len(read_rows())
    got = after_report()
    found = row(got, group, 5)
    assert (found["n"], found["markets"]) == (1, 1)
    assert found["mean"] == pytest.approx(mean, abs=1e-12)
    others = [name for name in got.data["groups"] if name != group]
    assert [row(got, name, 5)["n"] for name in others] == [0, 0, 0]
    text = str(got)
    assert f"{mean * 100:+.2f}%" in text
    assert "Bernard and Thomas 1989" in text and "Martineau 2022" in text
    assert "survivors only" in text and "0.10% a side" in text
    assert len(text) < 3000
    rows = read_rows()
    assert len(rows) == before + 1
    assert (rows[-1]["kind"], rows[-1]["variants"]) == ("setup_many", 1 * 3 * 4)
    assert rows[-1]["options"]["name"] == "after report"


def test_a_few_reports_months_apart_have_no_range_and_say_why(sec) -> None:
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(105.0, 107.1, m=M + 70)})
    sec({"AAA": [report(M)], "BBB": [report(M + 70)]})
    got = after_report()
    found = row(got, "up, larger", 5)
    assert (found["n"], found["range"]) == (2, None) and found["blocks"] >= 2
    assert "(no range, too few reports)" in str(got)


def test_the_groups_use_facts_up_to_the_third_day_only() -> None:
    frame = bars(105.0, 107.1).reset_index(drop=True)
    frame.insert(0, "ts", DAYS.as_unit("s").asi8)
    moments = pd.Series([pd.Timestamp(f"{DAYS[M]:%Y-%m-%d} 21:05", tz="UTC")])
    first, _ = sorted_reports(frame, moments, moments)
    (told,) = first
    assert (told["group"], told["bars"]) == ("up, larger", 3)
    assert told["match_ts"] == frame["ts"][M + 2]
    assert told["reaction"] == pytest.approx(0.05)
    later = frame.copy()
    later.loc[M + 3 :, ["open", "high", "low", "close"]] = 1.0
    assert sorted_reports(later, moments, moments)[0] == first
    assert sorted_reports(frame.iloc[: M + 3], moments, moments)[0] == first
    on_it = frame.copy()
    on_it.loc[M + 2, "close"] = 100.1
    assert sorted_reports(on_it, moments, moments)[0][0]["group"] == "up, not larger"
    on_it.loc[M + 2, "close"] = 95.0
    assert sorted_reports(on_it, moments, moments)[0][0]["group"] == "down, larger"


def test_the_usual_move_is_worked_out_from_the_60_changes_before(sec) -> None:
    frame = bars(105.0, 107.1).reset_index(drop=True)
    frame.insert(0, "ts", DAYS.as_unit("s").asi8)
    # A jump one bar before the 60 changes and one bar after them: neither may count.
    frame.loc[: M - 62, "close"] = 50.0
    close = frame["close"].tolist()
    by_hand = [close[i] / close[i - 1] - 1 for i in range(M - 60, M)]
    moments = pd.Series([pd.Timestamp(f"{DAYS[M]:%Y-%m-%d} 21:05", tz="UTC")])
    ((told,), _) = sorted_reports(frame, moments, moments)
    assert told["usual"] == pytest.approx(statistics.stdev(by_hand) * 3**0.5)
    # Bar 61 is the first report with 60 changes before its reaction.
    for bar, few in ((61, 0), (60, 1)):
        early = pd.Series([pd.Timestamp(f"{DAYS[bar]:%Y-%m-%d} 21:05", tz="UTC")])
        assert sorted_reports(frame, early, early)[1]["few_changes"] == few


def test_an_evening_report_begins_before_the_day_it_was_taken(sec) -> None:
    # Taken on bar M at 23:10 UTC and shown the next morning; the price jumped on bar M.
    fill({"AAA": bars(105.0, 107.1)})
    sec({"AAA": [report(M, time="23:10", filed=1)]})
    got = after_report(horizons=(5,))
    (told,) = got.data["reports"]["AAA"]
    assert (told["group"], told["bars"]) == ("up, larger", 4)
    # The match is bar M + 3, so the entry is the open of bar M + 4.
    assert told["match_ts"] == int(DAYS[M + 3].timestamp())
    (market,) = got.data["markets_of"]["up, larger"]
    assert market["horizons"][5]["entry_ts"] == [int(DAYS[M + 4].timestamp())]


def test_what_cannot_be_sorted_is_counted(sec) -> None:
    fill({"AAA": bars(105.0, 107.1)})
    sec({"AAA": [report(30, 1), report(M, 2), report(COUNT - 2, 3)]})
    got = after_report(horizons=(5,))
    assert got.data["left_out"] == {"few_changes": 1, "not_over": 1, "outside": 0, "no_time": 0}
    text = str(got)
    assert "1 with fewer than 60 daily changes before it" in text
    assert "1 whose first three days are not over" in text


def test_the_clock_of_the_list_changes_no_figure(sec) -> None:
    # The list of BBB shows its report in New York time: read as UTC it is 5 hours too early.
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(105.0, 107.1)})
    wire = sec({"AAA": [report(M, 1)], "BBB": [report(M, 2, time="02:10", filed=0)]})
    wire.listed = {2: f"{DAYS[M - 1]:%Y-%m-%d}T21:10:00.000Z"}
    reports = after_report(horizons=(5,)).data["reports"]
    # Taken at 02:10 UTC on bar M, the evening of bar M - 1 in New York: both moments are on M.
    assert reports["AAA"][0]["match_ts"] == reports["BBB"][0]["match_ts"]
    assert reports["AAA"][0]["bars"] == reports["BBB"][0]["bars"] == 3


def test_a_report_without_its_time_is_left_out_and_counted(sec) -> None:
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(105.0, 107.1)})
    wire = sec({"AAA": [report(M, 1)], "BBB": [report(M, 2)]})
    wire.headers = {2: None}
    got = after_report(horizons=(5,))
    assert list(got.data["reports"]) == ["AAA"]
    assert got.data["left_out"]["no_time"] == 1
    assert "1 for which the SEC gave no time" in str(got)
    assert "waits" not in str(got)


def test_a_company_waits_until_all_its_reports_are_opened(sec, monkeypatch) -> None:
    names = ["AAA", "BBB"]
    fill({name: bars(105.0, 107.1) for name in names})
    wire = sec({name: [report(M), report(M + 40, 2)] for name in names})
    monkeypatch.setattr(many, "monotonic", lambda: wire.now)
    # The tickers, two lists and three headers: the time is used before the fourth.
    got = after_report(horizons=(5,), seconds=0.9)
    assert list(got.data["reports"]) == ["AAA"]
    assert got.data["waiting"] == {"BBB": 1}
    text = str(got)
    assert (
        "1 company waits and is not in the figures yet: 1 report must still be opened to see when "
        "the SEC took it, at most 5 a second, so at least 1 second. Ask again to go on." in text
    )
    opened = len(wire.opened())
    second = after_report(horizons=(5,))
    assert len(wire.opened()) == opened + 1 == 4
    assert list(second.data["reports"]) == names and second.data["waiting"] == {}
    # Now all is on disk.
    calls = len(wire.calls)
    assert after_report(horizons=(5,), seconds=0).data["reports"] == second.data["reports"]
    assert len(wire.calls) == calls


def test_copies_on_disk_are_answered_without_time(sec) -> None:
    names = ["AAA", "BBB", "CCC"]
    fill({name: bars(105.0, 107.1) for name in names})
    wire = sec({name: [report(M)] for name in names})
    many.timed_filings_of(["AAA", "CCC"], lambda found: is_earnings(found.table), 100)
    # The list of tickers may be old by now; the copies still count, and nothing is asked.
    tickers = state_dir() / "company" / "tickers.json"
    os.utime(tickers, (1, 1))
    asked = len(wire.calls)
    got = after_report(horizons=(5,), seconds=0)
    assert len(wire.calls) == asked
    assert row(got, "up, larger", 5)["markets"] == 2
    assert "2 of 3 companies read, 1 left. Ask again for the rest." in str(got)
    found, _, left = many.filings_of(["AAA", "CCC"], 0)
    old = replace(found["CCC"], read_at=found["CCC"].read_at - timedelta(days=5))
    lines = many.reading_lines({"AAA": found["AAA"], "CCC": old}, [], left)
    assert lines[-1] == f"The oldest copy of a list is from {old.read_at:%Y-%m-%d}."
    assert "The oldest copy of a list is from " in str(got)


def test_a_server_that_refuses_ends_the_reading_and_is_told_once(sec) -> None:
    names = ["AAA", "BBB", "CCC", "DDD"]
    fill({name: bars(105.0, 107.1) for name in names})
    wire = sec({name: [report(M)] for name in names})
    wire.refuse_after = 1
    got = after_report(horizons=(5,))
    assert wire.asked() == ["AAA", "BBB"]
    text = str(got)
    assert "1 of 4 companies read, 3 left. Ask again for the rest." in text
    assert text.count("The SEC's server refused the request.") == 1


def test_a_refused_header_ends_the_reading_of_times(sec) -> None:
    names = ["AAA", "BBB", "CCC"]
    fill({name: bars(105.0, 107.1) for name in names})
    wire = sec({name: [report(M)] for name in names})
    many.filings_of(names, 100)
    wire.status = 403
    got = after_report(horizons=(5,))
    assert len(wire.opened()) == 1
    assert got.data["reports"] == {}
    text = str(got)
    assert "3 companies wait and are not in the figures yet: 3 reports must still be opened" in text
    assert text.count("The SEC's server refused the request.") == 1


def test_an_unknown_company_and_one_without_reports_are_counted(sec) -> None:
    fill({name: bars(105.0, 107.1) for name in ("AAA", "BBB", "ZZZ")})
    sec({"AAA": [report(M)], "BBB": []})
    text = str(after_report(horizons=(5,)))
    assert "2 of 3 companies read, 1 unknown to the SEC or not readable." in text
    assert "1 company files no results as an 8-K with item 2.02" in text


def test_a_missing_contact_is_one_sentence_and_no_request(sec) -> None:
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(105.0, 107.1)})
    wire = sec({"AAA": [report(M)], "BBB": [report(M)]})
    owner_settings.save_sec_contact("")
    before = read_rows()
    text = str(after_report())
    assert text.count(owner_settings.SEC_CONTACT_MISSING) == 1
    assert "no figures" in text
    assert wire.calls == [] and read_rows() == before


def test_only_stocks_are_read_and_an_empty_library_says_so(sec) -> None:
    wire = sec({"AAA": [report(M)]})
    assert "bars library is empty" in str(after_report())
    fill({"AAA": bars(105.0, 107.1)}, "etf")
    assert "holds no stocks" in str(after_report())
    assert wire.calls == []


def test_horizons_below_one_are_one_sentence(sec) -> None:
    assert "1 or more" in str(after_report(horizons=(0,)))


def test_a_commission_that_cannot_be_used_is_told(sec) -> None:
    fill({"AAA": bars(105.0, 107.1)})
    sec({"AAA": [report(M)]})
    assert "The option commission_pct was -1" in str(after_report((5,), commission_pct=-1))
    free = after_report((5,), commission_pct=0)
    assert row(free, "up, larger", 5)["mean"] == pytest.approx(0.02)
    assert "not after costs" in str(free)


def test_every_look_counts_and_the_same_look_counts_once(sec) -> None:
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(95.0, 93.1)})
    sec({"AAA": [report(M)], "BBB": [report(M)]})
    after_report(horizons=(5,))
    after_report(horizons=(5,))
    once = earlier_looks(read_rows(), "LIBRARY|1d", "")[0]
    assert once == 2 * 1 * 4
    after_report(horizons=(5, 20))
    assert earlier_looks(read_rows(), "LIBRARY|1d", "")[0] == once + 2 * 2 * 4


def test_new_bars_name_the_first_run(sec) -> None:
    frames = {"AAA": bars(105.0, 107.1), "BBB": bars(95.0, 93.1)}
    fill({symbol: frame.iloc[:-1] for symbol, frame in frames.items()})
    sec({"AAA": [report(M)], "BBB": [report(M)]})
    run = after_report(horizons=(5,)).data["run_id"]
    fill(frames)
    said = f"The same test was made before on older bars: run {run} on"
    assert said in str(after_report(horizons=(5,)))
    assert said not in str(after_report(horizons=(20,)))


def test_a_long_text_loses_its_parts_first_and_says_so(sec) -> None:
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(95.0, 93.1)})
    sec({"AAA": [report(M), report(M + 40, 2)], "BBB": [report(M), report(M + 40, 2)]})
    text = str(after_report(horizons=tuple(range(1, 8))))
    assert len(text) < 3000
    assert "earlier" not in text.replace("earlier and recent", "")
    assert "The earlier and recent parts are left out to keep this short" in text


def test_many_horizons_still_fit_and_say_what_is_left_out(sec) -> None:
    fill({"AAA": bars(105.0, 107.1), "BBB": bars(95.0, 93.1)})
    sec({"AAA": [report(M), report(M + 40, 2)], "BBB": [report(M), report(M + 40, 2)]})
    got = after_report(horizons=tuple(range(1, 31)))
    text = str(got)
    assert len(text) < 3000
    assert "more lines of the table are left out; they are in .data." in text
    assert "survivors only" in text and "Recorded as run" in text
    assert len(got.data["groups"]["down, not larger"]) == 30


def test_faults_in_the_bars_are_told(sec) -> None:
    broken, jumped = bars(105.0, 107.1), bars(105.0, 107.1)
    broken.iloc[150, broken.columns.get_loc("open")] = 0.0
    jumped.iloc[150:, :4] *= 3
    fill({"AAA": bars(105.0, 107.1), "BBB": broken, "CCC": jumped})
    sec({name: [report(M)] for name in ("AAA", "BBB", "CCC")})
    got = after_report(horizons=(5,))
    assert row(got, "up, larger", 5)["markets"] == 2
    text = str(got)
    assert "Skipped: 1 with a missing or zero open price." in text
    assert "1 of 2 markets has a one-day move over 50% up or 30% down: CCC" in text


def test_the_last_day_is_that_of_the_whole_library(sec) -> None:
    fill({"AAA": bars(105.0, 107.1).iloc[:-1], "BBB": bars(105.0, 107.1)})
    sec({"AAA": [report(M)], "BBB": []})
    assert f"Library's last day: {DAYS[-1]:%Y-%m-%d}." in str(after_report(horizons=(5,)))
