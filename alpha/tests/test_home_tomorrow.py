"""The "Next trading day" part of the daily brief: setups that match now, releases, and what came.

Every case saves ideas through the real calls, answers the terminal's calendar from a list, and
reads the lines and the notes file. 2026-12-18 is a Friday and 2026-12-21 a Monday.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.home.brief import brief_lines
from alpha_terminal.home.matches import SetupToday
from alpha_terminal.home.tomorrow import tomorrow, tomorrow_lines
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.notes import my_call, my_score, notes, what_happened
from alpha_terminal.notes.score import score_notes
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import index, refresh
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

SATURDAY = datetime(2026, 12, 19, 0, 30, tzinfo=UTC)  # the scan of Friday's bars
TUESDAY = datetime(2026, 12, 22, 0, 30, tzinfo=UTC)
MONDAY_HEAD = "Next trading day (Monday 2026-12-21, UTC)."
MATCHED = "matches on SPY on the bar of 2026-12-18. The rule enters at the open of 2026-12-21."
MATCH = "def rule(df):\n    return df['close'] > 0"
NO_MATCH = "def rule(df):\n    return pd.Series(np.zeros(len(df), dtype=bool))"
BROKEN = "def rule(df):\n    return df['nothing'] > 0"
# True only when the last bar the rule sees is the market's own last bar: 60 bars, close 160.
SEES_60 = "def rule(df):\n    return [len(df) == 60 and df['close'].iloc[-1] == 160.0] * len(df)"


def row(number: int, title: str, time: str, consensus=None, actual=None, previous="2.9%") -> dict:
    figures = {"consensus": consensus, "actual": actual, "previous": previous}
    return {"id": f"r{number}", "event": title, "datetime": time, **figures}


class Terminal(TerminalApi):
    """60 weekday bars up to Friday 2026-12-18 for each market, and a calendar a test may set."""

    def __init__(self) -> None:
        self.calendar: list[dict] | Exception = []
        self.last = "2026-12-18"
        self.stopped: dict[str, str] = {}  # the last day of a market that ends before the others
        self.category = "ETFs"

    def get(self, path: str, params=None, **_more):
        if path == "/api/economic-calendar":
            if isinstance(self.calendar, Exception):
                raise self.calendar
            assert (params["region"], params["order"], params["limit"]) == ("US", "asc", 5000)
            return [r for r in self.calendar if params["start"] <= r["datetime"] <= params["end"]]
        if path == "/api/instruments":
            return [{"symbol": params["query"], "category": self.category}]
        if path == "/api/candles":
            days = sessions("2026-01-01", self.stopped.get(params["symbol"], self.last))[-60:]
            closes = [101.0 + i for i in range(60)]
            rows = zip(days, closes, strict=True)
            return {"candles": [[d.timestamp(), c, c + 1, c - 1, c, 1.0] for d, c in rows]}
        raise TerminalApiError(f"No answer for {path}.", 404)

    def post(self, path: str, body, **_more):
        raise TerminalApiError("No pages here.", 404)

    def close(self) -> None:
        pass


@pytest.fixture
def api(state: Path) -> Terminal:
    return Terminal()


def at(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    monkeypatch.setattr(clean, "clock", lambda: moment)


def scan_lines(api: Terminal, monkeypatch: pytest.MonkeyPatch, moment: datetime) -> list[str]:
    """What a scan at `moment` puts in the brief; it stores the releases."""
    at(monkeypatch, moment)
    return tomorrow_lines(api, moment, store=True)


def save(api: Terminal, name: str, code: str, symbol: str = "SPY", **options) -> int:
    """Record a Setup Lab run and save it with the rule text `code`; its number in the ledger."""
    days = sessions("2026-01-01", "2026-12-18")[-60:]
    closes = [101.0 + i for i in range(60)]
    frame = {"ts": days.as_unit("s").asi8, **dict.fromkeys(("open", "high", "low"), closes)}
    df = pd.DataFrame({**frame, "close": closes, "volume": 1.0})
    made = setup_lab(df, lambda bars: bars.index % 20 == 5, symbol=symbol, **options)
    save_idea(name, run=made.data["run_id"], code=code, api=api)
    return made.data["run_id"]


def journal(state: Path) -> Path:
    return state / "notes" / "journal.jsonl"


# --- the day described ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("moment", "day"),
    [
        ("2026-12-23T22:00", "Thursday 2026-12-24"),  # 17:00 in New York
        ("2026-12-23T21:00", "Thursday 2026-12-24"),  # 16:00, the close itself
        ("2026-12-23T20:59", "Wednesday 2026-12-23"),
        ("2026-12-23T00:30", "Wednesday 2026-12-23"),
        ("2026-12-26T15:00", "Monday 2026-12-28"),
        ("2026-07-01T20:00", "Thursday 2026-07-02"),  # summer time: the close is at 20:00 UTC
        ("2026-07-01T19:59", "Wednesday 2026-07-01"),
    ],
)
def test_the_day_is_the_first_weekday_whose_new_york_close_is_to_come(
    api: Terminal, monkeypatch: pytest.MonkeyPatch, moment: str, day: str
) -> None:
    at(monkeypatch, datetime.fromisoformat(moment).replace(tzinfo=UTC))
    assert tomorrow(api=api).startswith(f"Next trading day ({day}, UTC): no saved setup")


def test_after_the_close_the_releases_of_the_next_day_are_there(api: Terminal) -> None:
    api.calendar = [
        row(1, "CPI over", "2026-12-23T13:30:00Z", "1%"),
        row(2, "GDP", "2026-12-24T13:30:00Z", "3.1%"),
        row(3, "PPI later", "2026-12-25T00:00:00Z", "1%"),
    ]
    assert tomorrow_lines(api, datetime(2026, 12, 23, 22, tzinfo=UTC)) == [
        "Next trading day (Thursday 2026-12-24, UTC).",
        "Thu 2026-12-24 13:30 UTC, GDP: consensus 3.1%, previous 2.9%.",
    ]


def test_a_match_names_its_bar_and_the_day_it_enters(api: Terminal) -> None:
    save(api, "Pullback", MATCH, symbol="AAPL")
    api.last = "2026-12-22"
    (match,) = [
        line
        for line in tomorrow_lines(api, datetime(2026, 12, 23, 22, tzinfo=UTC))
        if " matches on " in line
    ]
    assert match.startswith(
        "Pullback matches on AAPL on the bar of 2026-12-22. "
        "The rule enters at the open of 2026-12-23. "
    )


def test_the_last_line_names_the_newest_bar_that_was_read(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 12, 20, 15, tzinfo=UTC))
    assert tomorrow(api=api).endswith("\nUTC daily bars; survivors only.")
    save(api, "Quiet", NO_MATCH)
    assert tomorrow(api=api).endswith("\nUTC daily bars; last bar 2026-12-18; survivors only.")


# --- setups --------------------------------------------------------------------------------------


def test_a_match_a_miss_and_an_error_are_told_apart_and_nothing_is_recorded(api: Terminal) -> None:
    run = save(api, "Pullback", MATCH)
    save(api, "Quiet", NO_MATCH)
    save(api, "Broken", BROKEN, symbol="QQQ")
    ledger = ledger_path().read_bytes()
    lines = tomorrow_lines(api, SATURDAY)
    assert lines[0] == MONDAY_HEAD
    (match,) = [line for line in lines if " matches on " in line]
    assert match.startswith(f"Pullback {MATCHED} Saved run {run}: mean ")
    assert match.endswith("commission 0.10% a side.")
    (error,) = [line for line in lines if line.startswith("Broken on QQQ")]
    assert "KeyError" in error
    assert not [line for line in lines if "Quiet" in line or "No saved setup" in line]
    assert ledger_path().read_bytes() == ledger


def test_the_figures_are_those_of_the_saved_row(api: Terminal) -> None:
    save(api, "Pullback", MATCH)
    path = ledger_path()
    stored = json.loads(path.read_text())
    stored["readings"]["horizons"]["5"] |= {"mean": 0.0041, "random_mean": 0.0019}
    path.write_text(json.dumps(stored) + "\n")
    assert (
        f"Pullback {MATCHED} Saved run 1: mean +0.4% "
        "after 5 bars, random dates +0.2%, commission 0.10% a side."
    ) in tomorrow_lines(api, SATURDAY)


def test_a_run_without_five_bars_gives_its_first_horizon(api: Terminal) -> None:
    save(api, "Slow", MATCH, horizons=(20, 10), commission_pct=0)
    (match,) = [line for line in tomorrow_lines(api, SATURDAY) if "matches" in line]
    assert "after 20 bars" in match and "commission 0, not after costs" in match


def test_a_row_without_figures_says_so(api: Terminal) -> None:
    save(api, "Bare", MATCH)
    path = ledger_path()
    stored = json.loads(path.read_text())
    del stored["readings"]
    path.write_text(json.dumps(stored) + "\n")
    (match,) = [line for line in tomorrow_lines(api, SATURDAY) if "matches" in line]
    assert match.endswith("Saved run 1 keeps no figures.")


def test_a_damaged_ledger_is_said_and_the_match_stays(api: Terminal) -> None:
    save(api, "Pullback", MATCH)
    ledger_path().write_text("not json\n")
    lines = tomorrow_lines(api, SATURDAY)
    assert f"Pullback {MATCHED}" in lines
    assert any(line.startswith("Saved runs: ") and "damaged" in line for line in lines)


def test_the_rule_does_not_get_the_added_bar(api: Terminal) -> None:
    save(api, "Counts", SEES_60)
    assert f"Counts {MATCHED}" in " ".join(tomorrow_lines(api, SATURDAY))


def test_no_match_says_how_many_were_looked_at(api: Terminal) -> None:
    for name in ("One", "Two", "Three"):
        save(api, name, NO_MATCH)
    assert tomorrow_lines(api, SATURDAY) == [
        MONDAY_HEAD,
        "No saved setup matches on the newest bar (3 looked at).",
    ]


def test_an_old_newest_bar_is_dated_on_a_weekday_and_each_day_for_crypto(api: Terminal) -> None:
    save(api, "Pullback", MATCH)
    dated = "Newest bar older than {}: SPY 2026-12-18."
    sunday, tuesday = datetime(2026, 12, 20, 0, 30, tzinfo=UTC), TUESDAY
    assert "Newest bar older than" not in " ".join(tomorrow_lines(api, sunday))
    assert dated.format("2026-12-21") in tomorrow_lines(api, tuesday)
    api.category = "Crypto"
    assert dated.format("2026-12-19") in tomorrow_lines(api, sunday)


DECEMBER_2 = datetime(2026, 12, 2, 0, 30, tzinfo=UTC)  # the scan of the bars of 2026-12-01
OLD_MATCH = "Old matches, not for the next trading day: Stopped fund on EWZ, bar of 2026-11-12."


@pytest.mark.parametrize(
    ("others", "matching"),
    [
        (
            {"Pullback": MATCH, "Quiet": NO_MATCH},
            ["Pullback matches on SPY on the bar of 2026-12-01."],
        ),
        ({"Quiet": NO_MATCH}, ["No saved setup matches on the newest bar (1 looked at)."]),
        ({}, []),
    ],
    ids=["beside a new match", "beside a quiet setup", "alone"],
)
def test_an_old_match_is_told_as_old_and_never_as_news(
    api: Terminal, others: dict[str, str], matching: list[str]
) -> None:
    api.last = "2026-12-01"
    api.stopped = {"EWZ": "2026-11-12"}
    for name, code in others.items():
        save(api, name, code)
    save(api, "Stopped fund", MATCH, symbol="EWZ")  # the newest, so it is read first
    lines = tomorrow_lines(api, DECEMBER_2)
    told = [line for line in lines if " matches on " in line]
    assert len(told) == len(matching)
    assert all(line.startswith(start) for line, start in zip(told, matching, strict=True))
    assert lines[-2:] == ["Newest bar older than 2026-12-01: EWZ 2026-11-12.", OLD_MATCH]


def test_a_quiet_setup_on_an_old_bar_is_no_old_match(api: Terminal) -> None:
    api.last = "2026-11-12"
    save(api, "Quiet", NO_MATCH)
    assert tomorrow_lines(api, DECEMBER_2)[1:] == [
        "Newest bar older than 2026-12-01: SPY 2026-11-12."
    ]


def test_a_held_small_stock_is_judged_on_the_terminals_newest_bar(api: Terminal) -> None:
    api.last = "2026-12-11"
    for ago in range(7):  # a small stock is read on one day of the week
        today = date(2026, 12, 12) + timedelta(days=ago)
        refresh(api, [Market("TINY", "stock", "small")], Pacer(), today=today)
    assert [held["last"] for held in index(group="small")] == ["2026-12-11"]
    api.last = "2026-12-18"
    for name, day in (("Fresh", "2026-12-18"), ("Stale", "2026-12-11")):
        only_then = f"def rule(df):\n    return df['ts'] == pd.Timestamp('{day}').timestamp()"
        save(api, name, only_then, symbol="TINY")
    lines = tomorrow_lines(api, SATURDAY)
    (match,) = [line for line in lines if " matches on " in line]
    assert match.startswith("Fresh matches on TINY on the bar of 2026-12-18.")
    assert not [line for line in lines if "Newest bar older than" in line]


def test_the_oldest_of_many_ideas_is_looked_at(api: Terminal) -> None:
    for number in range(21):
        save(api, f"Idea {number}", MATCH if number == 0 else NO_MATCH)
    lines = tomorrow_lines(api, SATURDAY)
    (match,) = [line for line in lines if " matches on " in line]
    assert match.startswith(f"Idea 0 {MATCHED}")
    assert not [line for line in lines if "not looked at" in line]


@pytest.mark.parametrize(
    ("left_out", "said"),
    [
        (1, "1 older saved setup is not looked at."),
        (2, "2 older saved setups are not looked at."),
    ],
)
def test_setups_that_were_not_reached_are_counted(api: Terminal, left_out: int, said: str) -> None:
    quiet = SetupToday("a", "Quiet", "SPY", 1, "2026-12-18")
    assert tomorrow_lines(api, SATURDAY, setups=([quiet], left_out))[-1] == said


def test_a_damaged_file_of_ideas_is_one_line(api: Terminal, state: Path) -> None:
    state.mkdir(parents=True, exist_ok=True)
    (state / "saved-ideas.json").write_text("{")
    (said,) = tomorrow_lines(api, SATURDAY)[1:]
    assert "saved-ideas.json cannot be used" in said


# --- releases ------------------------------------------------------------------------------------


def test_the_window_runs_from_the_scan_to_the_end_of_the_next_weekday(api: Terminal) -> None:
    api.calendar = [
        row(1, "CPI early", "2026-12-19T00:15:00Z", "1%"),
        row(2, "GDP Sunday", "2026-12-20T23:00:00Z", "3.1%"),
        row(3, "Retail Sales Monday", "2026-12-21T23:59:00Z"),
        row(4, "PPI Tuesday", "2026-12-22T00:00:00Z", "1%"),
        row(5, "Crude Oil Stocks", "2026-12-21T15:30:00Z", "1M"),
    ]
    assert tomorrow_lines(api, SATURDAY) == [
        MONDAY_HEAD,
        "Sun 2026-12-20 23:00 UTC, GDP Sunday: consensus 3.1%, previous 2.9%.",
        "Mon 2026-12-21 23:59 UTC, Retail Sales Monday: no consensus, previous 2.9%.",
    ]


def test_twelve_releases_are_shown_and_stored_those_with_a_consensus_first(
    api: Terminal, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.calendar = [
        row(n, f"CPI {n}", f"2026-12-21T{n:02}:00:00Z", "1%" if n >= 10 else None)
        for n in range(1, 16)
    ]
    lines = scan_lines(api, monkeypatch, SATURDAY)
    shown = [line for line in lines if " UTC, CPI" in line]
    assert [line.split("CPI ")[1].split(":")[0] for line in shown] == [
        *("10", "11", "12", "13", "14", "15"),
        *("1", "2", "3", "4", "5", "6"),
    ]
    assert "3 not shown." in lines
    assert len(journal(state).read_text().splitlines()) == 12


# --- what came -----------------------------------------------------------------------------------


def test_the_consensus_people_had_before_the_release_stays(
    api: Terminal, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    time = "2026-12-21T13:30:00Z"
    api.calendar = [row(1, "CPI YoY", time, "3.1%")]
    scan_lines(api, monkeypatch, SATURDAY)
    before = journal(state).read_bytes()
    api.calendar = [row(1, "CPI YoY", time, "3.0%", "3.3%")]
    lines = scan_lines(api, monkeypatch, TUESDAY)
    assert lines == [
        "What came on Monday 2026-12-21 (UTC).",
        "CPI YoY: expected 3.1%, came 3.3%, above.",
    ]
    assert journal(state).read_bytes() == before


def test_only_a_new_consensus_or_time_adds_a_line_and_the_last_before_the_release_counts(
    api: Terminal, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    time = "2026-12-21T13:30:00Z"
    sunday = datetime(2026, 12, 20, 0, 30, tzinfo=UTC)
    monday = datetime(2026, 12, 21, 0, 30, tzinfo=UTC)
    for moment, consensus in ((SATURDAY, "3.1%"), (sunday, "3.1%"), (monday, "3.2%")):
        api.calendar = [row(1, "CPI YoY", time, consensus)]
        scan_lines(api, monkeypatch, moment)
    assert len(journal(state).read_text().splitlines()) == 2
    # A line written after the release is not what people had before it.
    late = datetime(2026, 12, 21, 14, tzinfo=UTC)
    at(monkeypatch, late)
    api.calendar = [row(1, "CPI YoY", time, "9.9%")]
    tomorrow_lines(api, monday, store=True)
    assert len(journal(state).read_text().splitlines()) == 3
    api.calendar = [row(1, "CPI YoY", time, "9.9%", "3.2%")]
    assert "CPI YoY: expected 3.2%, came 3.2%, as expected." in scan_lines(
        api, monkeypatch, TUESDAY
    )
    assert "The chain is whole: 0 notes and 3 releases." in notes()


@pytest.mark.parametrize(
    ("consensus", "actual", "said"),
    [
        ("180K", "57K", "expected 180K, came 57K, below."),
        ("6.5", "6.8", "expected 6.5, came 6.8, above."),
        ("-149.7B", "-150B", "expected -149.7B, came -150B, below."),
        ("3.50%", "3.5%", "expected 3.50%, came 3.5%, as expected."),
        ("57K", "3.5%", "expected 57K, came 3.5%."),
        ("57K", None, "expected 57K, no figure yet."),
        (None, "57K", "no consensus, came 57K."),
    ],
)
def test_two_figures_compare_only_with_the_same_unit(
    api: Terminal, monkeypatch: pytest.MonkeyPatch, consensus, actual, said: str
) -> None:
    time = "2026-12-21T13:30:00Z"
    api.calendar = [row(1, "Nonfarm Payrolls", time, consensus)]
    scan_lines(api, monkeypatch, SATURDAY)
    api.calendar = [row(1, "Nonfarm Payrolls", time, consensus, actual)]
    assert f"Nonfarm Payrolls: {said}" in tomorrow_lines(api, TUESDAY)


def test_without_a_scan_the_day_before_nothing_is_said(api: Terminal) -> None:
    api.calendar = [row(1, "CPI YoY", "2026-12-21T13:30:00Z", "3.0%", "3.3%")]
    assert tomorrow_lines(api, TUESDAY) == []


# --- trouble -------------------------------------------------------------------------------------


def test_a_calendar_that_does_not_answer_is_one_line_and_the_setups_stay(api: Terminal) -> None:
    save(api, "Pullback", MATCH)
    api.calendar = TerminalApiError("The terminal refused (502): try again.", 502)
    lines = tomorrow_lines(api, SATURDAY)
    assert any("Pullback matches" in line for line in lines)
    assert [line for line in lines if "calendar" in line] == [
        "Releases: the calendar cannot be read. The terminal refused (502): try again."
    ]


def _no_answer(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (
            lambda _request: httpx.Response(
                409, json={"detail": "Enter your LSE API key to view the economic calendar."}
            ),
            "Enter your LSE API key to view the economic calendar.",
        ),
        (
            lambda _request: httpx.Response(500, text="Internal Server Error"),
            "The terminal refused GET /api/economic-calendar (500): Internal Server Error",
        ),
        (
            _no_answer,
            "ALPHA Terminal does not answer at http://127.0.0.1. "
            "Start it with alpha-terminal, then run this command again.",
        ),
    ],
)
def test_a_calendar_that_refuses_gives_its_own_sentence_when_it_has_one(
    state: Path, answer, said: str
) -> None:
    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
    lines = tomorrow_lines(TerminalApi(client=client), SATURDAY)
    assert lines[1:] == [f"Releases: the calendar cannot be read. {said}"]


def test_a_damaged_line_is_named_and_the_others_are_used(
    api: Terminal, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    time = "2026-12-21T13:30:00Z"
    api.calendar = [row(1, "CPI YoY", time, "3.1%"), row(2, "GDP", time, "2.0%")]
    scan_lines(api, monkeypatch, SATURDAY)
    journal(state).write_text(journal(state).read_text().replace("3.1%", "3.4%"))
    api.calendar = [row(1, "CPI YoY", time, "3.1%", "3%"), row(2, "GDP", time, "2.0%", "1.0%")]
    lines = scan_lines(api, monkeypatch, TUESDAY)
    assert "GDP: expected 2.0%, came 1.0%, below." in lines
    assert not [line for line in lines if line.startswith("CPI")]
    assert any(line.startswith("Line 1 of the note journal") for line in lines)


def test_a_journal_that_cannot_be_used_still_shows_the_releases(
    api: Terminal, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal(state).mkdir(parents=True)
    api.calendar = [row(1, "CPI YoY", "2026-12-21T13:30:00Z", "3.1%")]
    lines = scan_lines(api, monkeypatch, SATURDAY)
    assert any("CPI YoY: consensus 3.1%" in line for line in lines)
    assert len([line for line in lines if "note journal" in line]) == 1


# --- the brief, the notes and the printed part ---------------------------------------------------


def test_the_brief_takes_the_lines_before_its_footer_and_none_changes_nothing() -> None:
    day = pd.Timestamp("2026-12-18")
    plain = brief_lines({}, {}, day)
    assert brief_lines({}, {}, day, [MONDAY_HEAD]) == [*plain[:-1], MONDAY_HEAD, plain[-1]]
    assert brief_lines({}, {}, day, []) == plain


def test_notes_leave_the_releases_out_and_a_release_takes_no_outcome(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.calendar = [row(1, "CPI YoY", "2026-12-21T13:30:00Z", "3.1%")]
    scan_lines(api, monkeypatch, SATURDAY)
    monkeypatch.setattr("alpha_terminal.notes.write.TerminalApi", lambda **_options: api)
    my_call("SPY higher in 20 days", chance=60)
    said = notes()
    assert said.startswith("The chain is whole: 1 note and 1 release.\n2 | ")
    assert "CPI" not in said
    assert "Nothing is stored: note 1 is a release" in what_happened(1, "it rose")


def test_a_chain_with_a_score_and_a_release_counts_each_kind(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.calendar = [row(1, "CPI YoY", "2026-12-21T13:30:00Z", "3.1%")]
    scan_lines(api, monkeypatch, SATURDAY)
    monkeypatch.setattr("alpha_terminal.notes.write.TerminalApi", lambda **_options: api)
    my_call("SPY higher in 1 day", chance=60)
    api.last = "2026-12-21"
    assert score_notes(api, Pacer(), TUESDAY) == []
    assert "1 call scored, 0 open" in str(my_score())
    said = notes()
    assert said.startswith("The chain is whole: 1 note, 1 score and 1 release.\n2 | ")
    assert "scored: moved" in said
    assert "Nothing is stored: note 1 is a release" in what_happened(1, "it rose")
    assert "Nothing is stored: note 3 says what happened to note 2" in what_happened(3, "it rose")


def test_the_call_prints_the_same_part_and_stores_nothing(
    api: Terminal, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number in range(20):
        save(api, f"A long name for an idea that matches {number} " + "x" * 60, MATCH)
    api.calendar = [
        row(n, f"CPI {n} " + "y" * 90, f"2026-12-21T{n:02}:00:00Z", "1%") for n in range(1, 16)
    ]
    at(monkeypatch, SATURDAY)
    text = tomorrow(api=api)
    assert text.startswith(MONDAY_HEAD)
    assert text.endswith("UTC daily bars; last bar 2026-12-18; survivors only.")
    assert "more lines are not shown." in text
    assert len(text) < 3000
    assert not journal(state).exists()
    assert not [word for word in FORBIDDEN_WORDS if f" {word}" in text.lower()]


def test_with_nothing_to_say_the_call_says_that(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, SATURDAY)
    assert "no saved setup and no key US release" in tomorrow(api=api)
