"""The owner's notes in the part "Next trading day": open news, ending calls, and past news.

Every case writes notes through the real calls at a set clock, reads bars the test made by hand, and
reads the lines of the brief. 2026-12-18 is a Friday; a brief of a day is written just after it.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import append_row, ledger_path
from alpha_terminal.home.tomorrow import tomorrow, tomorrow_lines
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.notes import catalyst, my_call, what_happened, write
from alpha_terminal.notes.score import score_notes
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import index, refresh
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

MONDAY_NOTE = datetime(2026, 12, 14, 15, tzinfo=UTC)
CATEGORY = {"NVDA": "Stocks", "GLD": "ETFs", "BTC/USD": "Crypto"}
FELL = (
    "The news was expected to push it up. It fell 2.1% since the last close before your note. "
    "The price did not follow."
)


class Terminal(TerminalApi):
    """Closes at 100 on every day up to 2027-01-24, but for the closes a test sets."""

    def __init__(self) -> None:
        self.closes: dict[str, dict[str, float]] = {symbol: {} for symbol in CATEGORY}
        self.holidays: set[str] = set()

    def get(self, path: str, params=None, **_more):
        if path == "/api/economic-calendar":
            return []
        if path == "/api/instruments":
            symbol = params["query"]
            return [{"symbol": symbol, "category": CATEGORY[symbol]}] if symbol in CATEGORY else []
        assert path == "/api/candles"
        symbol = params["symbol"]
        if symbol not in CATEGORY:
            raise TerminalApiError("This market is not known.", 404)
        candles = []
        # Stocks get their weekend stub bars too, as the feed sends them.
        for day in pd.date_range("2026-09-24", "2027-01-24"):
            if (name := f"{day:%Y-%m-%d}") not in self.holidays:
                close = self.closes[symbol].get(name, 100.0)
                candles.append([day.timestamp(), close, close, close, close, 1.0])
        return {"candles": candles[-params["limit"] :]}

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def api(state: Path, monkeypatch: pytest.MonkeyPatch) -> Terminal:
    terminal = Terminal()
    monkeypatch.setattr(write, "TerminalApi", lambda **_options: terminal)
    at(monkeypatch, MONDAY_NOTE)
    return terminal


def at(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    monkeypatch.setattr(clean, "clock", lambda: moment)


def brief(api: Terminal, day: str) -> str:
    """What the scan puts in the brief of `day`, half an hour after that day has ended."""
    moment = datetime.fromisoformat(day).replace(tzinfo=UTC) + timedelta(days=1, minutes=30)
    return "\n".join(tomorrow_lines(api, moment, store=True))


def journal(state: Path) -> Path:
    return state / "notes" / "journal.jsonl"


# --- what happened, and the price beside it ------------------------------------------------------


def test_a_fall_against_the_news_is_said_with_its_figure(api: Terminal) -> None:
    catalyst("NVDA", "new chip shown", kind="rumour", expected="up", until="2026-12-18")
    api.closes["NVDA"] = {"2026-12-11": 200.0, "2026-12-18": 195.8}  # 195.8 / 200 is 2.1% less
    assert brief(api, "2026-12-18").splitlines() == [
        "News you noted whose day has come (UTC).",
        "NVDA, new chip shown (rumour): what happened? Tell the assistant: "
        f"what_happened(1, ...). {FELL}",
    ]


@pytest.mark.parametrize(
    ("expected", "close", "said"),
    [
        ("up", 204.2, "It rose 2.1% since the last close before your note."),
        ("down", 195.8, "It fell 2.1% since the last close before your note."),
        ("up", 199.99, "It moved 0.0% since the last close before your note."),
    ],
)
def test_a_move_that_is_not_against_the_news_stands_alone(
    api: Terminal, expected: str, close: float, said: str
) -> None:
    catalyst("NVDA", "new chip", kind="fact", expected=expected, until="2026-12-18")
    api.closes["NVDA"] = {"2026-12-11": 200.0, "2026-12-18": close}
    assert brief(api, "2026-12-18").endswith(f"what_happened(1, ...). {said}")


def test_a_rise_against_news_expected_to_push_it_down(api: Terminal) -> None:
    catalyst("NVDA", "lawsuit", kind="view", expected="down", until="2026-12-18")
    api.closes["NVDA"] = {"2026-12-11": 200.0, "2026-12-18": 204.2}
    assert brief(api, "2026-12-18").endswith(
        "The news was expected to push it down. It rose 2.1% since the last close before your "
        "note. The price did not follow."
    )


def test_news_without_a_direction_has_no_price_line(api: Terminal) -> None:
    catalyst("NVDA", "new chip", kind="fact", until="2026-12-18")
    assert brief(api, "2026-12-18").endswith("(fact): what happened? Tell the assistant: "
                                             "what_happened(1, ...).")  # fmt: skip


def test_the_question_comes_on_three_days_and_goes_with_the_answer(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalyst("NVDA", "new chip", kind="fact", expected="up", until="2026-12-18")
    asked = {
        day: "what happened?" in brief(api, f"2026-12-{day}") for day in (17, 18, 19, 20, 21, 22)
    }
    assert asked == {17: False, 18: True, 19: True, 20: True, 21: False, 22: False}
    # On a weekend the move ends at Friday's close, and the line says so.
    assert brief(api, "2026-12-20").endswith("Newest close: 2026-12-18.")
    at(monkeypatch, datetime(2026, 12, 19, 9, tzinfo=UTC))
    what_happened(1, "it was shown")
    assert brief(api, "2026-12-19") == ""


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize(
    ("symbol", "last_close"), [("NVDA", "2026-12-11"), ("BTC/USD", "2026-12-13")]
)
def test_the_move_starts_at_the_last_close_before_the_note_and_ends_at_the_day(
    api: Terminal, symbol: str, last_close: str, held: bool
) -> None:
    catalyst(symbol, "news", kind="fact", expected="up", until="2026-12-18")
    api.closes[symbol] = {
        **{f"2026-12-{day}": 50.0 for day in range(17, 25)},
        last_close: 200.0,
        "2026-12-18": 195.8,
    }
    if held:
        markets = [Market("NVDA", "stock"), Market("BTC/USD", "crypto")]
        quiet = Pacer(clock=lambda: 0.0, sleep=lambda _seconds: None)
        # The library was refreshed later than the day of the brief, so it holds newer bars.
        refresh(api, markets, quiet, today=datetime(2026, 12, 29, tzinfo=UTC).date())
    before = brief(api, "2026-12-18")
    assert FELL in before
    if held:
        return
    api.closes[symbol] |= {f"2026-12-{day}": 900.0 for day in range(26, 32)}
    assert brief(api, "2026-12-18") == before


def test_the_move_of_a_small_stock_ends_at_the_terminals_newest_close(api: Terminal) -> None:
    catalyst("NVDA", "news", kind="fact", expected="up", until="2026-12-18")
    quiet = Pacer(clock=lambda: 0.0, sleep=lambda _seconds: None)
    for ago in range(7):  # a small stock is read on one day of the week, here before the 18th
        today = date(2026, 12, 12) + timedelta(days=ago)
        refresh(api, [Market("NVDA", "stock", "small")], quiet, today=today)
    assert [row["symbol"] for row in index(group="small")] == ["NVDA"]
    api.closes["NVDA"] = {"2026-12-11": 200.0, "2026-12-18": 195.8}
    assert brief(api, "2026-12-18").endswith(FELL)


def test_without_a_close_since_the_note_no_move_is_given(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 12, 19, 9, tzinfo=UTC))
    catalyst("NVDA", "news", kind="fact", expected="up", until="2026-12-19")
    assert brief(api, "2026-12-19").endswith("NVDA has no close since your note.")


# --- open news -----------------------------------------------------------------------------------


def test_open_news_is_shown_when_its_day_is_in_the_window(api: Terminal) -> None:
    catalyst("NVDA", "new chip shown", "rumour", "up", "2026-12-21", "no word by then")
    catalyst("GLD", "rates talk", "view", "", "2026-12-19")
    catalyst("GLD", "too late", "view", "", "2026-12-22")
    assert brief(api, "2026-12-18").splitlines() == [
        "Next trading day (Monday 2026-12-21, UTC).",
        "News 2, GLD (view): rates talk. Until 2026-12-19.",
        "News 1, NVDA (rumour): new chip shown. Expected up. Until 2026-12-21. "
        "Wrong if: no word by then.",
    ]


def test_a_long_text_shows_that_it_was_cut(api: Terminal) -> None:
    long = "a" * 97 + "bcd."  # 100 characters without its full stop, so it stays whole
    catalyst("NVDA", long, "rumour", "", "2026-12-21", "c" * 80 + ".\n")
    catalyst("NVDA", long + "e", "rumour", "", "2026-12-21", "c" * 78 + " not")
    catalyst("NVDA", long + "e", "rumour", "", "2026-12-18")
    assert brief(api, "2026-12-18").splitlines()[1:] == [
        f"News 2, NVDA (rumour): {'a' * 97}... Until 2026-12-21. Wrong if: {'c' * 77}...",
        f"News 1, NVDA (rumour): {'a' * 97}bcd. Until 2026-12-21. Wrong if: {'c' * 80}.",
        "News you noted whose day has come (UTC).",
        f"NVDA, {'a' * 97}... (rumour): what happened? Tell the assistant: what_happened(3, ...).",
    ]


def test_news_without_a_last_day_is_open_for_thirty_days(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 11, 19, 0, 31, tzinfo=UTC))
    catalyst("NVDA", "chip", kind="rumour")
    assert "News 1, NVDA (rumour): chip." in brief(api, "2026-12-18")
    assert brief(api, "2026-12-19") == ""


def test_at_most_eight_are_shown_and_the_rest_counted(api: Terminal) -> None:
    for number in range(10):
        catalyst("NVDA", f"event {number}", kind="fact")
    lines = brief(api, "2026-12-18").splitlines()
    assert len([line for line in lines if line.startswith("News ")]) == 8
    assert lines[-1] == "2 more open news notes; notes() lists them."


# --- calls that end ------------------------------------------------------------------------------


def test_a_call_that_ends_with_the_next_bar_is_named_and_a_later_one_is_not(api: Terminal) -> None:
    # Written on Monday the 14th, so Tuesday's bar is the first: Friday's is the 4th.
    my_call("GLD higher in 4 days", chance=70)
    my_call("GLD higher in 5 days", chance=65)
    my_call("GLD higher in 6 days", chance=60)
    assert brief(api, "2026-12-18").splitlines() == [
        "Next trading day (Monday 2026-12-21, UTC).",
        "Call 2 (GLD higher in 5 days, 65%) ends with the next bar.",
    ]


def test_a_holiday_moves_the_end_of_a_call_on_as_the_score_does(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    my_call("GLD higher in 5 days", chance=65)
    api.holidays = {"2026-12-18"}
    named = "Call 1 (GLD higher in 5 days, 65%) ends with the next bar."
    # The newest bar is Thursday's, the 3rd; Monday's is the 4th and Tuesday's the 5th.
    assert named not in brief(api, "2026-12-18")
    assert named in brief(api, "2026-12-21")
    moment = datetime(2026, 12, 23, 0, 30, tzinfo=UTC)
    at(monkeypatch, moment)
    assert score_notes(api, Pacer(), moment) == []
    assert brief(api, "2026-12-22") == ""


def test_a_call_written_today_does_not_end_with_the_bar_of_today(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    my_call("GLD higher in 1 day", chance=65)
    assert "Call 1" not in tomorrow(api=api)
    at(monkeypatch, datetime(2026, 12, 15, 15, tzinfo=UTC))
    assert "Call 1 (GLD higher in 1 day, 65%) ends with the next bar." in tomorrow(api=api)


def test_a_call_on_bars_that_are_old_says_their_day(api: Terminal) -> None:
    my_call("GLD higher in 5 days", chance=65)
    api.holidays = {f"2026-12-{day}" for day in (21, 22)}
    api.holidays |= {"2026-12-18"}
    my_call("GLD higher in 4 days", chance=60)
    assert (
        "Call 2 (GLD higher in 4 days, 60%) ends with the next bar. Its newest bar is of "
        "2026-12-17."
    ) in brief(api, "2026-12-22")


def test_the_last_line_names_a_bar_that_only_a_note_read(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    my_call("GLD higher in 5 days", chance=65)
    at(monkeypatch, datetime(2026, 12, 20, 15, tzinfo=UTC))
    text = tomorrow(api=api)
    assert "Call 1 (GLD higher in 5 days, 65%) ends with the next bar." in text
    # The terminal has bars to 2027-01-24 here; none after the day before is read.
    assert text.endswith("UTC daily bars; last bar 2026-12-18; survivors only.")


# --- trouble, and what stays as it was -----------------------------------------------------------


def test_a_market_without_bars_is_named_and_the_rest_is_written(api: Terminal) -> None:
    catalyst("GONE", "merger", kind="fact", expected="up", until="2026-12-18")
    catalyst("NVDA", "chip", kind="fact", until="2026-12-18")
    my_call("GONE higher in 5 days", chance=65)
    said = brief(api, "2026-12-18")
    assert "what_happened(1, ...). The move is not known: no price for GONE." in said
    assert "NVDA, chip (fact): what happened?" in said
    assert (
        "Call 3 (GONE higher in 5 days, 65%): its last bar is not known, no price for GONE." in said
    )


def test_an_empty_file_gives_the_brief_of_before(api: Terminal, state: Path) -> None:
    assert brief(api, "2026-12-18") == ""
    journal(state).parent.mkdir(parents=True, exist_ok=True)
    journal(state).write_bytes(b"")
    assert brief(api, "2026-12-18") == ""


def test_a_damaged_line_is_named_and_the_other_news_stays(api: Terminal, state: Path) -> None:
    catalyst("NVDA", "chip", kind="fact", until="2026-12-18")
    catalyst("GLD", "rates", kind="fact", until="2026-12-18")
    journal(state).write_text(journal(state).read_text().replace("chip", "ship"))
    said = brief(api, "2026-12-18")
    assert "ship" not in said and "GLD, rates (fact): what happened?" in said
    assert "Line 1 of the note journal" in said


def test_nothing_is_stored_and_no_try_is_counted(api: Terminal, state: Path) -> None:
    append_row({"kind": "backtest", "symbol": "SPY"})
    catalyst("NVDA", "chip", kind="fact", expected="up", until="2026-12-18")
    catalyst("NVDA", "chip", kind="rumour", until="2026-12-21")
    my_call("GLD higher in 5 days", chance=65)
    kept, ledger = journal(state).read_bytes(), ledger_path().read_bytes()
    assert len(brief(api, "2026-12-18").splitlines()) == 5
    assert journal(state).read_bytes() == kept
    assert ledger_path().read_bytes() == ledger


def test_the_printed_text_cuts_the_open_news_first(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number in range(9):
        long = "w" * 300
        catalyst("NVDA", f"open {number} {long}", "rumour", "up", "2026-12-21", long)
    for number in range(6):
        catalyst("NVDA", f"past {number} {'v' * 40}", "rumour", "up", "2026-12-18")
    my_call("GLD higher in 5 days", chance=65)
    at(monkeypatch, datetime(2026, 12, 19, 0, 30, tzinfo=UTC))
    text = tomorrow(api=api)
    assert len(text) < 3000
    shown = text.count("\nNews ") - text.count("\nNews you noted")
    assert 0 < shown < 8
    assert f"{8 - shown} more lines are not shown." in text
    assert "1 more open news note; notes() lists it." in text
    assert text.count("what happened?") == 6
    assert "Call 16 (GLD higher in 5 days, 65%) ends with the next bar." in text
    assert text.index("Call 16") < text.index("\nNews 9,") < text.index("past 0")
    assert text.endswith("UTC daily bars; last bar 2026-12-18; survivors only.")
    assert not [word for word in FORBIDDEN_WORDS if f" {word}" in text.lower()]
