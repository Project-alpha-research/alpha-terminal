"""What does this market do around Fed, inflation and jobs days? A made-up calendar and market.

The fake terminal answers the calendar route as theirs does: `event` is contained in the title in
any case, `start` is inclusive, and a call gives at most `limit` rows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.research.us_calendar import sessions
from alpha_terminal.setup_lab import SetupLabError, event_days
from alpha_terminal.terminal_api import TerminalApi

NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)
FED = "Fed Interest Rate Decision"


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def weekdays(count: int, start: str = "2021-01-04") -> pd.DatetimeIndex:
    return sessions(start, "2035-12-31")[:count]


def release(day, title: str = FED, clock: str = "19:00:00", **figures) -> dict:
    return {"event": title, "datetime": f"{day:%Y-%m-%d}T{clock}Z", "region": "US", **figures}


class Terminal:
    """Flat bars at 100, but the bars of `up` rise 1% from their open to their close."""

    def __init__(self, days: pd.DatetimeIndex, calendar: list[dict], up=(), cap: int = 5000):
        self.days, self.calendar, self.up, self.cap = days, calendar, set(up), cap
        self.asked: list[dict] = []

    def _calendar(self, params: dict) -> list[dict]:
        self.asked.append(params)
        rows = [
            row
            for row in self.calendar
            if row["region"] == params.get("region", row["region"])
            and params.get("event", "").lower() in row["event"].lower()
            and row["datetime"] >= params.get("start", "")
        ]
        rows.sort(key=lambda row: row["datetime"], reverse=params.get("order") == "desc")
        return rows[: min(int(params.get("limit", 5000)), self.cap)]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[{"symbol": "SPY", "category": "ETFs"}])
        if request.url.path == "/api/economic-calendar":
            return httpx.Response(200, json=self._calendar(dict(request.url.params)))
        candles = []
        for day in self.days:
            top = 101.0 if day in self.up else 100.0
            candles.append([int(day.timestamp()), 100.0, top, 100.0, top, 1000.0])
        return httpx.Response(200, json={"candles": candles})

    def ask(self, event: str = "fed", **options):
        client = httpx.Client(transport=httpx.MockTransport(self), base_url="http://127.0.0.1")
        return event_days("SPY", event, api=TerminalApi(client=client), now=NOW, **options)


def planted() -> Terminal:
    """30 releases 21 bars apart; the first one's match bar is the first bar."""
    days = weekdays(640)
    dates = days[1 : 1 + 30 * 21 : 21]
    return Terminal(days, [release(day) for day in dates], up=dates)


def match_days(result) -> list[str]:
    """The days of the match bars, as the study's own first day and bars give them."""
    return [str(day) for day in result.data["match_dates"]]


def test_planted_release_days_give_one_percent_less_costs() -> None:
    terminal = planted()
    result = terminal.ask()
    row = result.data["horizons"][1]
    assert row["n"] == 30
    assert row["mean"] == pytest.approx(0.008)
    assert row["random_mean"] == pytest.approx(30 / 639 * 0.01 - 0.002, abs=0.0005)
    assert list(result.data["horizons"]) == [1, 3, 5, 10]
    # The last bar before a Monday release is that of the session before it, the Friday.
    dates = terminal.days[1 : 1 + 30 * 21 : 21]
    assert any(day.day_of_week == 0 for day in dates)
    assert match_days(result) == [f"{day:%Y-%m-%d}" for day in terminal.days[: 30 * 21 : 21]]
    assert result.data["lookahead"]["flags"] == []
    kept = read_rows()[-1]["readings"]
    assert kept == {
        "alphaLookaheadChecked": result.data["lookahead"]["checked"],
        "alphaLookaheadFlags": 0,
    }
    assert f"30 release days found, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}" in result.text
    assert "known in advance" in result.text
    assert "0.10% a side (default)" in result.text


def test_the_size_of_move_stands_beside_all_other_days() -> None:
    result = planted().ask()
    assert result.data["moves"]["release"] == {"n": 30, "mean": pytest.approx(0.01)}
    assert result.data["moves"]["other"] == {"n": 610, "mean": pytest.approx(0.0)}
    assert "release days: 1.00% (n=30)\n  all other days: 0.00% (n=610)" in result.text


def test_an_evening_and_a_night_release_fall_on_their_utc_day() -> None:
    days = weekdays(60)
    calendar = [release(days[10], clock="19:00:00"), release(days[30], clock="00:30:00")]
    result = Terminal(days, calendar).ask()
    assert match_days(result) == [f"{days[9]:%Y-%m-%d}", f"{days[29]:%Y-%m-%d}"]


def test_the_released_figures_change_nothing() -> None:
    texts = []
    for figures in ({"actual": "5.5%", "consensus": "5.25%"}, {"actual": None}, {}):
        terminal = planted()
        terminal.calendar = [{**row, **figures} for row in terminal.calendar]
        texts.append(terminal.ask().text)
        assert all("released" not in asked for asked in terminal.asked)
    first = "Each horizon counted as one try (run 1)."
    again = "The same look was made before, so it adds no try (run {})."
    assert texts == [texts[0], *(texts[0].replace(first, again.format(run)) for run in (2, 3))]
    assert first in texts[0]


def test_later_bars_and_releases_do_not_move_earlier_matches() -> None:
    whole = planted()
    cut = Terminal(whole.days[:300], whole.calendar, whole.up)
    before = match_days(cut.ask())
    assert len(before) == 15
    assert match_days(whole.ask())[: len(before)] == before


def test_a_weekly_release_keeps_every_third_one() -> None:
    days = weekdays(501)
    result = Terminal(days, [release(day, "Initial Jobless Claims") for day in days[1::5]]).ask(
        "jobless claims"
    )
    assert result.data["match_bars"] == list(range(0, 500, 15))
    assert result.data["horizons"][1]["n"] == 34
    assert "100 release days found" in result.text
    assert "the study uses 34. Left out: 66 closer than 10 bars to the one before." in result.text
    assert result.data["moves"]["release"]["n"] == 100


def test_the_two_fed_days_nobody_knew_are_left_out_of_the_study_only() -> None:
    days = weekdays(120, "2020-01-01")
    dates = [datetime(2020, 1, 29), datetime(2020, 3, 3), datetime(2020, 3, 15)]
    calendar = [release(day) for day in [*dates, datetime(2020, 4, 29)]]
    result = Terminal(days, calendar, up=[pd.Timestamp("2020-03-03")]).ask()
    assert match_days(result) == ["2020-01-28", "2020-04-28"]
    assert "2 not known in advance" in result.text
    assert sum("2020-03-03 and 2020-03-15" in line for line in result.text.splitlines()) == 1
    # 2020-03-15 is a Sunday without a bar.
    assert result.data["moves"]["release"] == {"n": 3, "mean": pytest.approx(0.01 / 3)}
    assert "1 release day has no bar" in result.text


def test_releases_outside_the_bars_add_no_match() -> None:
    days = weekdays(100)
    dates = [days[0] - timedelta(days=3), days[0], days[40], days[-1] + timedelta(days=60)]
    result = Terminal(days, [release(day) for day in dates]).ask()
    assert match_days(result) == [f"{days[39]:%Y-%m-%d}"]
    assert "4 release days found" in result.text
    assert "Left out: 3 not within the bars of SPY." in result.text
    # Random dates come from the years of the releases: the bars before the first match are cut.
    assert result.data["bar_count"] == 61
    assert f"start at the first match bar, {days[39]:%Y-%m-%d}" in result.text


def test_a_release_still_to_come_is_not_counted() -> None:
    days = weekdays(100)
    terminal = Terminal(days, [release(days[40]), release(NOW + timedelta(days=9))])
    assert "1 release day found" in terminal.ask().text


@pytest.mark.parametrize(
    ("event", "used", "not_used"),
    [
        ("fed", "Fed Interest Rate Decision JAN", "Next Fed Interest Rate Decision Odds"),
        ("cpi", "Inflation Rate YoY DEC", "Core Inflation Rate YoY DEC"),
        ("Jobs ", "Non Farm Payrolls DEC", "Non Farm Payrolls Annual Revision"),
    ],
)
def test_each_short_name_reads_its_own_titles(event: str, used: str, not_used: str) -> None:
    days = weekdays(100)
    abroad = release(days[70], used) | {"region": "GB"}
    twice = release(days[20], used, "12:30:00")
    calendar = [release(days[20], used), twice, release(days[50], not_used), abroad]
    result = Terminal(days, calendar).ask(event)
    assert match_days(result) == [f"{days[19]:%Y-%m-%d}"]
    assert "The dates of these scheduled releases are known in advance." in result.text


def test_any_other_text_says_when_its_dates_are_known() -> None:
    days = weekdays(100)
    text = Terminal(days, [release(days[20], "FOMC Minutes")]).ask("fomc minutes").text
    assert (
        "The dates are taken as known in advance; that is true for scheduled releases only." in text
    )
    assert "2020-03-03" not in text


def test_the_calendar_is_read_to_its_end_also_in_short_pages() -> None:
    terminal = planted()
    terminal.cap = 7
    assert len(match_days(terminal.ask())) == 30
    assert {asked["region"] for asked in terminal.asked} == {"US"}


def test_no_date_found_is_one_sentence_with_three_near_titles() -> None:
    days = weekdays(100)
    titles = ["Non Farm Payrolls JAN", "Non Farm Payrolls FEB", "ADP Employment Change"]
    titles += ["Farm Payrolls Total", "Nonfarm Payrolls Private", "Crude Oil Stocks"]
    result = Terminal(days, [release(days[9], title) for title in titles]).ask("nonfarm payrols")
    assert result.text == (
        'The calendar holds no past US release for "nonfarm payrols"; the closest titles are '
        '"Non Farm Payrolls", "Nonfarm Payrolls Private", "Farm Payrolls Total".'
    )
    assert read_rows() == []


def test_no_release_within_the_bars_is_one_sentence_and_no_try() -> None:
    days = weekdays(100)
    text = Terminal(days, [release(days[0] - timedelta(days=30))]).ask().text
    assert text.startswith('No release day of "fed" that was known in advance falls within')
    assert "\n" not in text
    assert read_rows() == []


def test_an_empty_event_is_named() -> None:
    with pytest.raises(SetupLabError, match="Name the event"):
        planted().ask("  ")


def test_one_ledger_row_with_its_own_kind() -> None:
    result = planted().ask()
    (row,) = read_rows()
    assert (row["source"], row["kind"], row["market"]) == ("setup_lab", "event_days", "SPY|1d")
    assert row["variants"] == 4
    assert row["options"]["event"] == "fed"
    assert runs_frame([row])["kind"].tolist() == [13]
    assert list(KIND_CODES.values()).count(13) == 1
    assert headline_lines(row)[0].startswith("Last run: run 1, Event days, ")
    assert not set(FORBIDDEN_WORDS) & set(result.text.lower().replace(".", " ").split())
    planted().ask(commission_pct=0)
    first, second = read_rows()
    assert first["look_key"] != second["look_key"]


def test_a_ledger_that_cannot_be_written_still_gives_the_result() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = planted().ask(commission_pct=0).text
    assert "Not recorded; not in the try count." in text
    assert "mean +1.00%" in text
    assert "not after costs" in text
