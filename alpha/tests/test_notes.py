"""Dated notes: calls, signals taken or skipped, expected events, and what happened.

Every case writes through the public calls and reads the file and the printed text. The clock and
the terminal are replaced; expected days are read off a calendar (2026-12-28 is a Monday).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.notes import catalyst, my_call, notes, skip, took, what_happened, write
from alpha_terminal.own_trades.plan import plans
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

MONDAY = datetime(2026, 12, 28, 15, tzinfo=UTC)
SATURDAY = datetime(2026, 12, 26, 12, tzinfo=UTC)
CATEGORY = {
    "SPY": "ETFs",
    "GLD": "ETFs",
    "NVDA": "Stocks",
    "BTC/USD": "Crypto",
    "EUR/USD": "Forex",
}


class Terminal(TerminalApi):
    """Knows the class of five markets, and has a bar for each day up to the one still forming."""

    def __init__(self) -> None:
        self.answers = True

    def get(self, path: str, params=None, **_more):
        if not self.answers:
            raise TerminalApiError("ALPHA Terminal does not answer.")
        if path == "/api/instruments":
            symbol = params["query"]
            return [{"symbol": symbol, "category": CATEGORY[symbol]}] if symbol in CATEGORY else []
        assert path == "/api/candles"
        if params["symbol"] not in CATEGORY:
            return {"candles": []}
        today = clean.clock().replace(hour=0, minute=0)
        days = [today - timedelta(days=back) for back in range(9, -1, -1)]
        return {"candles": [[day.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for day in days]}

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def terminal(state: Path, monkeypatch: pytest.MonkeyPatch) -> Terminal:
    """The terminal every call of `notes` opens, with the clock at Monday 15:00 UTC."""
    api = Terminal()
    monkeypatch.setattr(write, "TerminalApi", lambda **_options: api)
    at(monkeypatch, MONDAY)
    return api


def at(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    monkeypatch.setattr(clean, "clock", lambda: moment)


def journal(state: Path) -> Path:
    return state / "notes" / "journal.jsonl"


def lines(state: Path) -> list[dict]:
    if not journal(state).exists():
        return []
    return [json.loads(line) for line in journal(state).read_text().splitlines()]


# --- calls ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "symbol", "direction", "bars"),
    [
        ("SPY higher in 20 days", "SPY", "higher", 20),
        ("spy lower in 2 weeks", "SPY", "lower", 10),
        ("BTC/USD up in a month", "BTC/USD", "higher", 30),
        ("BTC/USD up in a week", "BTC/USD", "higher", 7),
        ("GLD down in 1 day", "GLD", "lower", 1),
        ("GLD higher in a month", "GLD", "higher", 21),
        ("EUR/USD up in a week", "EUR/USD", "higher", 6),
        ("EUR/USD up in 2 months", "EUR/USD", "higher", 52),
    ],
)
def test_a_call_is_read_and_stored(
    state: Path, text: str, symbol: str, direction: str, bars: int
) -> None:
    my_call(text, chance=60, why="trend is up")
    (row,) = lines(state)
    assert (row["symbol"], row["direction"], row["bars"]) == (symbol, direction, bars)
    assert (row["n"], row["type"], row["text"]) == (1, "call", text)
    assert (row["chance"], row["why"]) == (60, "trend is up")
    assert row["at"] == "2026-12-28T15:00:00+00:00"


@pytest.mark.parametrize(
    ("text", "chance"),
    [
        ("SPY to the moon", 60),
        ("SPY higher in 0 days", 60),
        ("SPY higher in 20 days", 0),
        ("SPY higher in 20 days", 100),
        ("SPY higher in 20 days", "sixty"),
        ("SPY higher in 20 days", float("nan")),
        ("SPY higher in 20 days", True),
    ],
)
def test_what_cannot_be_read_gives_one_sentence_with_an_example(
    state: Path, text: str, chance: object
) -> None:
    said = my_call(text, chance=chance)
    assert said.startswith("Nothing is stored") and said.count(". ") == 0
    assert 'my_call("SPY higher in 20 days", chance=60)' in said
    assert lines(state) == []


@pytest.mark.parametrize(
    ("moment", "symbol", "first"),
    [
        (MONDAY, "SPY", "2026-12-29"),
        (SATURDAY, "SPY", "2026-12-28"),
        (SATURDAY, "BTC/USD", "2026-12-27"),
        # A Sunday bar of a currency is real trading (`markets.universe.WEEKEND_DROPPED`).
        (SATURDAY, "EUR/USD", "2026-12-27"),
        # A day that begins at the very second of the note does not begin after it.
        (datetime(2026, 12, 29, tzinfo=UTC), "SPY", "2026-12-30"),
    ],
)
def test_a_call_counts_from_the_first_bar_after_now(
    monkeypatch: pytest.MonkeyPatch, moment: datetime, symbol: str, first: str
) -> None:
    at(monkeypatch, moment)
    assert (
        f"It counts from the open of the first daily bar after now ({first}, when the market is "
        "open that day) to the close of the 20th daily bar."
    ) in my_call(f"{symbol} higher in 20 days", chance=60)


def test_a_call_of_one_day_ends_with_the_bar_it_starts_in() -> None:
    assert "(2026-12-29, when the market is open that day) to the close of that bar." in my_call(
        "GLD down in 1 day", chance=60
    )


def test_the_last_bar_is_the_newest_completed_one(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    my_call("BTC/USD up in a month", chance=60)
    my_call("SPY up in a month", chance=60)
    # The stub bars of Christmas Day, Friday 25, and of the weekend after it are no bars of SPY; the
    # one of today is forming.
    assert [row["last_bar"] for row in lines(state)] == ["2026-12-27", "2026-12-24"]


def test_without_the_terminal_the_bars_library_tells_the_class(
    state: Path, terminal: Terminal
) -> None:
    terminal.answers = False
    row = {"symbol": "ETH/USD", "asset_class": "crypto", "last": "2026-12-26"}
    (state / "bars").mkdir(parents=True)
    (state / "bars" / "index.json").write_text(json.dumps({"markets": [row]}))
    assert "is not known" not in my_call("ETH/USD up in a month", chance=60)
    (row,) = lines(state)
    assert (row["bars"], row["last_bar"]) == (30, "2026-12-26")


@pytest.mark.parametrize("answers", [True, False])
def test_a_market_nobody_knows_is_stored_and_the_answer_says_how_it_is_counted(
    state: Path, terminal: Terminal, answers: bool
) -> None:
    terminal.answers = answers
    said = my_call("ZZZ up in a month", chance=60)
    assert "The kind of market of ZZZ is not known" in said
    assert "No completed daily bar of ZZZ was found" in said
    assert (lines(state)[0]["bars"], lines(state)[0]["last_bar"]) == (21, "")


def test_a_terminal_that_is_off_is_not_the_symbols_fault(state: Path, terminal: Terminal) -> None:
    known, unknown = (my_call(f"{name} up in a month", chance=65) for name in ("GLD", "GOLDX"))
    terminal.answers = False
    off = my_call("GLD up in a month", chance=65)
    reason = "The market could not be looked up: ALPHA Terminal does not answer."
    assert "GLD (an ETF) higher, 65% chance." in known
    assert "Check the symbol" not in known and "looked up" not in known
    assert "GOLDX higher, 65% chance." in unknown
    assert "Check the symbol." in unknown and "looked up" not in unknown
    assert off.count(reason) == 1 and "Check the symbol" not in off
    assert "a week is counted as 5 bars" in off
    for said in (skip("GLD"), took("GLD")):
        assert said.count(reason) == 1 and "Check the symbol" not in said
    assert len(lines(state)) == 5


def test_a_refusal_of_bars_does_not_hide_that_the_symbol_is_unknown(
    terminal: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    get = terminal.get

    def refusing(path: str, params=None, **more):
        if path == "/api/candles":
            raise TerminalApiError("The terminal refused it (404).", 404)
        return get(path, params, **more)

    monkeypatch.setattr(terminal, "get", refusing)
    assert "Check the symbol." in my_call("GOLDX up in a month", chance=65)
    said = my_call("GLD up in a month", chance=65)
    assert "could not be looked up: The terminal refused it (404)." in said


def test_the_answer_names_the_kind_of_market_it_took() -> None:
    assert "NVDA (a stock) higher, 65% chance." in my_call("nvda up in a month", chance=65)


def test_a_call_longer_than_the_longest_is_refused(state: Path) -> None:
    said = my_call("SPY higher in 9999 months", chance=60)
    assert said == (
        "Nothing is stored: a call lasts at most 9999 daily bars, and this one has 209979."
    )
    assert lines(state) == []
    assert my_call("SPY higher in 9999 days", chance=60).startswith("Note 1 is stored")


# --- signals and events --------------------------------------------------------------------------


def test_a_skipped_and_a_taken_signal_keep_hold_and_direction(state: Path) -> None:
    skip("nvda", why="too close to earnings")
    took("SPY", why="plan", hold=5, direction="short")
    first, second = lines(state)
    assert (first["type"], first["symbol"], first["hold"]) == ("skip", "NVDA", 10)
    assert (first["direction"], first["why"]) == ("long", "too close to earnings")
    assert (second["type"], second["hold"], second["direction"]) == ("took", 5, "short")


def test_an_event_keeps_its_fields(state: Path) -> None:
    catalyst(
        "NVDA",
        "new chip shown",
        kind="rumour",
        expected="up",
        until="2027-01-20",
        wrong_if="no word by then",
    )
    (row,) = lines(state)
    assert (row["type"], row["symbol"], row["text"]) == ("catalyst", "NVDA", "new chip shown")
    assert (row["kind"], row["expected"]) == ("rumour", "up")
    assert (row["until"], row["wrong_if"]) == ("2027-01-20", "no word by then")


def test_a_last_day_that_is_over_is_refused_and_today_is_not(state: Path) -> None:
    said = catalyst("NVDA", "new chip", kind="fact", until="2026-12-27")
    assert said == (
        "Nothing is stored: the last day 2026-12-27 is before today, which is 2026-12-28 (UTC)."
    )
    assert lines(state) == []
    catalyst("NVDA", "new chip", kind="fact", until="2026-12-28")
    assert lines(state)[0]["until"] == "2026-12-28"


def test_a_wrong_field_is_named_and_nothing_is_stored(state: Path) -> None:
    said = catalyst("NVDA", "new chip", kind="gossip")
    assert all(word in said for word in ("rumour", "fact", "view"))
    assert "up, down or empty" in catalyst("NVDA", "new chip", kind="fact", expected="big")
    assert "2027-01-20" in catalyst("NVDA", "new chip", kind="fact", until="soon")
    assert "text" in catalyst("NVDA", " ", kind="fact")
    assert "hold" in skip("NVDA", hold=0)
    assert "long or short" in took("NVDA", direction="up")
    assert "symbol" in skip("")
    assert lines(state) == []


def test_what_happened_adds_a_line_and_leaves_the_note(state: Path) -> None:
    for _ in range(3):
        skip("NVDA")
    before = journal(state).read_bytes()
    what_happened(3, "it rose 4%")
    assert journal(state).read_bytes().startswith(before)
    last = lines(state)[-1]
    assert (last["n"], last["type"], last["note"], last["text"]) == (4, "outcome", 3, "it rose 4%")


def test_a_note_number_sent_as_text_is_that_number(state: Path) -> None:
    skip("NVDA")
    assert "what happened to note 1," in what_happened("1", "it rose 4%")
    assert lines(state)[-1]["note"] == 1


def test_what_happened_needs_a_note_that_is_there(state: Path) -> None:
    skip("NVDA")
    what_happened(1, "it rose")
    assert what_happened(99, "it rose").startswith("Nothing is stored: there is no note 99")
    assert "note 1" in what_happened(2, "it rose")  # an answer is not a note to answer
    assert len(lines(state)) == 2


# --- the list ------------------------------------------------------------------------------------


def test_the_list_shows_the_newest_first_with_its_state(monkeypatch: pytest.MonkeyPatch) -> None:
    assert notes() == "There are no notes yet."
    my_call("SPY higher in 2 days", chance=60, why="trend is up")  # bars of 29 and 30 December
    my_call("SPY higher in 3 days", chance=60)  # and of the 31st
    catalyst("NVDA", "new chip", kind="view", until="2026-12-30")
    skip("NVDA", why="earnings")
    what_happened(4, "it fell")
    at(monkeypatch, datetime(2026, 12, 31, 1, tzinfo=UTC))
    said = notes().splitlines()
    assert said[0] == "The chain is whole: 5 notes."
    assert [line.split(" | ")[0] for line in said[1:6]] == ["5", "4", "3", "2", "1"]
    assert [line.split(" | ")[-1] for line in said[2:6]] == ["answered", "ended", "open", "ended"]
    assert "2026-12-28 | SPY higher in 2 days, 60%: trend is up" in said[5]
    only = notes(symbol="nvda", open_only=True)
    assert "No note fits" in only
    only = notes(open_only=True)
    assert "SPY higher in 3 days" in only and "2 days" not in only
    assert "it fell" in notes("NVDA") and "SPY" not in notes("NVDA")


def test_one_long_note_is_shown_at_length_and_stays_short() -> None:
    took("SPY", why="a long reason " * 400)
    assert 2000 < len(notes()) < 3000


def test_at_most_25_are_shown_and_the_text_stays_short() -> None:
    for _ in range(41):
        took("SPY", why="a long reason " * 40)
    said = notes()
    assert said.startswith("The chain is whole: 41 notes.")
    assert sum(" | " in line for line in said.splitlines()) == 25
    assert "16 more notes" in said
    assert len(said) < 3000


@pytest.mark.parametrize("number", [1, 3, 5])
def test_a_changed_character_is_named_and_the_others_are_used(state: Path, number: int) -> None:
    for _ in range(5):
        skip("NVDA", why="earnings")
    rows = journal(state).read_bytes().splitlines(keepends=True)
    rows[number - 1] = rows[number - 1].replace(b"earnings", b"earningz")
    changed = b"".join(rows)
    journal(state).write_bytes(changed)
    said = notes()
    assert said.startswith(f"Note {number} was changed after it was written.")
    assert said.count("was changed") == 1 and "The chain is whole" not in said
    assert sum(" | " in line for line in said.splitlines()) == 4
    assert journal(state).read_bytes() == changed
    skip("SPY")
    assert lines(state)[-1]["n"] == 6
    assert journal(state).read_bytes().startswith(changed)


@pytest.mark.parametrize("number", [1, 3])
def test_a_removed_line_is_named(state: Path, number: int) -> None:
    for _ in range(5):
        skip("NVDA")
    rows = journal(state).read_bytes().splitlines(keepends=True)
    del rows[number - 1]
    journal(state).write_bytes(b"".join(rows))
    assert notes().startswith(f"Note {number} is missing.")
    skip("NVDA")
    assert lines(state)[-1]["n"] == 6


def test_a_note_cut_from_the_end_is_named(state: Path) -> None:
    for _ in range(5):
        skip("NVDA")
    rows = journal(state).read_bytes().splitlines(keepends=True)
    journal(state).write_bytes(b"".join(rows[:-1]))
    cut = "1 line was cut from the end of the note journal after line 4."
    for said in (notes(), notes("SPY"), plans()):
        assert said.startswith(f"{cut} 4 notes can be used.") and "whole" not in said
    skip("NVDA")
    assert notes().startswith(f"{cut} 5 notes can be used.")


def test_a_journal_with_every_note_cut_does_not_only_say_there_are_none(state: Path) -> None:
    skip("NVDA")
    journal(state).write_bytes(b"")
    cut = "1 line was cut from the end of the note journal after line 0."
    assert notes() == f"{cut} There are no notes yet."
    assert plans() == f"{cut} There are no plans yet."


def test_a_line_written_again_with_a_new_hash_is_named(state: Path) -> None:
    for _ in range(3):
        skip("NVDA", why="earnings")
    rows = journal(state).read_bytes().splitlines(keepends=True)
    row = json.loads(rows[1]) | {"why": "a better reason"}
    del row["sha256"]
    text = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    rows[1] = json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    journal(state).write_bytes(b"".join(rows))
    assert notes().startswith("Note 3 does not follow note 2")


def test_many_damaged_lines_keep_the_text_short(state: Path) -> None:
    for _ in range(200):
        skip("NVDA", why="earnings " * 20)
    rows = journal(state).read_bytes().splitlines(keepends=True)
    rows[:150] = [row.replace(b"earnings", b"earningz") for row in rows[:150]]
    journal(state).write_bytes(b"".join(rows))
    for said in (notes(), notes("SPY")):
        assert "Notes 1, 2, 3" in said and "130 more" in said
        assert len(said) < 3000


# --- what stays as it is -------------------------------------------------------------------------

WRITE = """from alpha_terminal.notes import skip
for _ in range(20):
    assert skip("NVDA", why="busy").startswith("Note ")
"""


def test_two_processes_at_once_write_40_whole_lines(state: Path) -> None:
    (state / "bars").mkdir(parents=True)
    row = {"symbol": "NVDA", "asset_class": "stock", "last": "2026-12-24"}
    (state / "bars" / "index.json").write_text(json.dumps({"markets": [row]}))
    both = [subprocess.Popen([sys.executable, "-c", WRITE]) for _ in range(2)]
    assert [process.wait(timeout=120) for process in both] == [0, 0]
    assert [row["n"] for row in lines(state)] == list(range(1, 41))
    assert notes().startswith("The chain is whole: 40 notes.")


def test_a_note_writes_no_ledger_row(state: Path) -> None:
    my_call("SPY higher in 20 days", chance=60)
    took("SPY")
    assert read_rows() == []
    assert [path.name for path in state.iterdir()] == ["notes"]


def test_a_journal_that_cannot_be_used_is_one_sentence(state: Path) -> None:
    journal(state).mkdir(parents=True)
    assert "cannot be used" in skip("NVDA")
    assert "cannot be used" in notes()


def test_it_loads_no_broker_code() -> None:
    code = (
        "import sys, alpha_terminal.notes\n"
        "print([m for m in sys.modules if 'broker' in m.lower() or 'brueconnect' in m.lower()])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
