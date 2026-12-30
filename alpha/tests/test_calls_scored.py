"""Scoring the dated notes: what the daily scan writes, and what `my_score` prints.

Every case writes notes through the public calls, lets `score_notes` read bars from a real bars
library (or from the terminal, for a market that is not in it), and reads the journal file and the
printed text. The hand-made market opens every day at 100 and closes at 101, but at 99 on every
fourth day, so a one-day call on "higher" has a usual chance of 75%.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.notes import my_call, my_score, notes, skip, took, what_happened, write
from alpha_terminal.notes.score import score_notes
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import index, refresh
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

MONDAY = datetime(2026, 12, 28, 15, tzinfo=UTC)
FRIDAY = datetime(2027, 1, 8, 21, tzinfo=UTC)
LATER = datetime(2027, 2, 27, 1, tzinfo=UTC)
CLASSES = {
    "SPY": ("etf", "ETFs"),
    "NVDA": ("stock", "Stocks"),
    "BTC/USD": ("crypto", "Crypto"),
    "EUR/USD": ("forex", "Forex"),
}


def quiet() -> Pacer:
    return Pacer(clock=lambda: 0.0, sleep=lambda _seconds: None)


class Terminal(TerminalApi):
    """Serves the hand-made bars that have begun by the test's clock."""

    def __init__(self) -> None:
        old = sessions("2026-01-01", "2026-12-24")[-200:]
        days = [*old, *sessions("2026-12-28", "2027-02-26")]
        self.bars = {
            symbol: {f"{day:%Y-%m-%d}": (100.0, 99.0 if i % 4 == 0 else 101.0)
                     for i, day in enumerate(days)}
            for symbol in CLASSES
        }  # fmt: skip
        self.broken: set[str] = set()
        self.knows_classes = True

    def get(self, path: str, params=None, **_more):
        if path == "/api/instruments":
            symbol = params["query"]
            if not self.knows_classes or symbol not in CLASSES:
                return []
            return [{"symbol": symbol, "category": CLASSES[symbol][1]}]
        assert path == "/api/candles"
        if params["symbol"] in self.broken:
            raise TerminalApiError("The history of this market is closed.", 502)
        candles = []
        for day, (first, last) in sorted(self.bars.get(params["symbol"], {}).items()):
            begins = datetime.fromisoformat(day).replace(tzinfo=UTC)
            if begins <= clean.clock():
                low, high = min(first, last), max(first, last)
                candles.append([begins.timestamp(), first, high, low, last, 1.0])
        return {"candles": candles[-params["limit"] :]}

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def api(state: Path, monkeypatch: pytest.MonkeyPatch) -> Terminal:
    terminal = Terminal()
    monkeypatch.setattr(write, "TerminalApi", lambda **_options: terminal)
    at(monkeypatch, MONDAY)
    return terminal


def at(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    monkeypatch.setattr(clean, "clock", lambda: moment)


def fill(state: Path, api: Terminal, *symbols: str) -> None:
    """A bars library with these markets, read anew at the test's clock."""
    shutil.rmtree(state / "bars", ignore_errors=True)
    markets = [Market(symbol, CLASSES[symbol][0]) for symbol in symbols]
    refresh(api, markets, quiet(), today=clean.clock().date())


def scan_notes(api: Terminal) -> list[str]:
    return score_notes(api, quiet(), clean.clock())


def lines(state: Path, kind: str = "score") -> list[dict]:
    text = (state / "notes" / "journal.jsonl").read_text()
    return [row for row in map(json.loads, text.splitlines()) if row["type"] == kind]


# --- ending a note -------------------------------------------------------------------------------


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize(("span", "end"), [("1 day", "2027-01-11"), ("2 days", "2027-01-12")])
def test_a_friday_evening_call_starts_at_mondays_open(
    state: Path,
    api: Terminal,
    monkeypatch: pytest.MonkeyPatch,
    held: bool,
    span: str,
    end: str,
) -> None:
    at(monkeypatch, FRIDAY)
    my_call(f"SPY higher in {span}", chance=60)
    # Stub bars of the weekend, which the terminal keeps when it cannot say the class.
    api.bars["SPY"] |= {"2027-01-09": (1.0, 1.0), "2027-01-10": (1.0, 1.0)}
    api.bars["SPY"]["2027-01-11"] = (200.0, 210.0)
    api.bars["SPY"]["2027-01-12"] = (300.0, 190.0)
    at(monkeypatch, LATER)
    if held:
        fill(state, api, "SPY")
    api.knows_classes = False
    assert scan_notes(api) == []
    (row,) = lines(state)
    assert (row["note"], row["start"], row["end"]) == (1, "2027-01-11", end)
    one_day = span == "1 day"
    assert (row["open"], row["close"]) == (200, 210 if one_day else 190)
    assert row["move"] == pytest.approx(5 if one_day else -5)
    assert row["right"] is one_day


def test_a_bar_on_a_closed_day_does_not_count_when_the_class_is_not_known(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2027, 1, 15, 21, tzinfo=UTC))  # the Friday before Martin Luther King
    my_call("SPY higher in 1 day", chance=60)
    api.bars["SPY"]["2027-01-18"] = (1.0, 1.0)
    at(monkeypatch, LATER)
    api.knows_classes = False
    assert scan_notes(api) == []
    (row,) = lines(state)
    assert (row["start"], row["end"]) == ("2027-01-19", "2027-01-19")


def test_a_sunday_bar_of_a_currency_counts(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, FRIDAY)
    my_call("EUR/USD higher in 1 day", chance=60)
    api.bars["EUR/USD"]["2027-01-10"] = (100.0, 102.0)
    at(monkeypatch, LATER)
    scan_notes(api)
    assert (lines(state)[0]["start"], lines(state)[0]["close"]) == ("2027-01-10", 102)


def test_a_call_whose_last_bar_is_not_complete_stays_open(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    my_call("SPY higher in 2 days", chance=60)  # the bars of 29 and 30 December
    at(monkeypatch, datetime(2026, 12, 30, 23, tzinfo=UTC))
    assert scan_notes(api) == [] and lines(state) == []
    at(monkeypatch, datetime(2026, 12, 31, 0, 1, tzinfo=UTC))
    scan_notes(api)
    assert lines(state)[0]["end"] == "2026-12-30"


def test_a_call_on_a_small_stock_is_scored_from_fresh_bars(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, FRIDAY)
    for ago in range(6, -1, -1):  # a small stock is read on one day of the week
        today = clean.clock().date() - timedelta(days=ago)
        refresh(api, [Market("NVDA", "stock", "small")], quiet(), today=today)
    assert [row["symbol"] for row in index(group="small")] == ["NVDA"]
    my_call("NVDA higher in 2 days", chance=60)
    at(monkeypatch, datetime(2027, 1, 13, 1, tzinfo=UTC))
    assert scan_notes(api) == []
    (row,) = lines(state)
    assert (row["start"], row["end"]) == ("2027-01-11", "2027-01-12")


def test_an_end_equal_to_the_start_is_right_for_neither_direction(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    my_call("SPY higher in 1 day", chance=60)
    my_call("SPY lower in 1 day", chance=60)
    api.bars["SPY"]["2026-12-29"] = (100.0, 100.0)
    at(monkeypatch, LATER)
    scan_notes(api)
    assert [(row["move"], row["right"]) for row in lines(state)] == [(0, False), (0, False)]


def test_a_scored_note_is_never_scored_again(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    append_row({"kind": "run"})
    before = read_rows()
    my_call("SPY higher in 1 day", chance=60)
    what_happened(1, "it rose")  # an answer in words does not take a call out of the score
    at(monkeypatch, LATER)
    fill(state, api, "SPY")
    scan_notes(api)
    first = lines(state)
    scan_notes(api)
    api.bars["SPY"]["2026-12-29"] = (100.0, 50.0)
    fill(state, api, "SPY")
    scan_notes(api)
    assert lines(state) == first and len(first) == 1
    assert notes().startswith("The chain is whole: 2 notes and 1 score.")
    assert read_rows() == before


@pytest.mark.parametrize("level", [1.0, 0.5])
def test_a_split_changes_neither_the_move_nor_the_result(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch, level: float
) -> None:
    my_call("SPY higher in 3 days", chance=60)
    api.bars["SPY"] |= {"2026-12-29": (100.0, 90.0), "2026-12-31": (90.0, 104.0)}
    api.bars["SPY"] = {
        day: (first * level, last * level) for day, (first, last) in api.bars["SPY"].items()
    }
    at(monkeypatch, LATER)
    fill(state, api, "SPY")
    scan_notes(api)
    (row,) = lines(state)
    assert (row["move"], row["right"]) == (pytest.approx(4), True)


def test_one_market_that_cannot_be_read_does_not_stop_the_others(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    for symbol in ("NVDA", "BTC/USD", "EUR/USD", "SPY"):
        my_call(f"{symbol} higher in 1 day", chance=60)
    api.bars["EUR/USD"]["2026-12-29"] = (0.0, 101.0)  # an open that gives no move
    at(monkeypatch, MONDAY + timedelta(days=1))
    my_call("EUR/USD higher in 1 day", chance=60)  # the next bar has an open
    at(monkeypatch, LATER)
    fill(state, api, "BTC/USD", "SPY")
    (state / "bars" / "BTC%2FUSD.csv.gz").write_bytes(b"not bars")
    api.broken = {"NVDA"}
    said = scan_notes(api)
    assert [(row["symbol"], row["note"]) for row in lines(state)] == [("EUR/USD", 5), ("SPY", 4)]
    assert len(said) == 3
    assert "NVDA" in said[0] and "The history of this market is closed." in said[0]
    assert "BTC/USD" in said[1] and "Note 3 on EUR/USD" in said[2]
    api.broken = set()
    scan_notes(api)
    assert [row["note"] for row in lines(state)] == [5, 4, 1]


# --- the usual chance ----------------------------------------------------------------------------


@pytest.mark.parametrize(("direction", "usual"), [("higher", 75), ("lower", 25)])
def test_no_bar_after_the_last_known_one_enters_the_usual_chance(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch, direction: str, usual: float
) -> None:
    my_call(f"SPY {direction} in 1 day", chance=60)
    assert lines(state, "call")[0]["last_bar"] == "2026-12-24"
    at(monkeypatch, LATER)
    scan_notes(api)
    call_line = (state / "notes" / "journal.jsonl").read_bytes().splitlines(keepends=True)[0]
    (before,) = lines(state)
    (state / "notes" / "journal.jsonl").write_bytes(call_line)
    api.bars["SPY"] = {
        day: (first, last) if day <= "2026-12-24" else (last, first)
        for day, (first, last) in api.bars["SPY"].items()
    }
    scan_notes(api)
    (after,) = lines(state)
    assert before["usual"] == after["usual"] == pytest.approx(usual)
    assert before["right"] is not after["right"]


@pytest.mark.parametrize(("bars", "usual"), [(101, 75), (102, None)])
def test_fewer_than_100_starts_give_no_usual_chance(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch, bars: int, usual: float | None
) -> None:
    # 200 bars before the call: 100 stretches of 101 bars end in them, and 99 of 102 bars.
    my_call(f"SPY higher in {bars} days", chance=60)
    for day in sessions("2027-03-01", "2027-12-31")[:80]:
        api.bars["SPY"][f"{day:%Y-%m-%d}"] = (100.0, 101.0)
    at(monkeypatch, datetime(2027, 6, 26, tzinfo=UTC))
    scan_notes(api)
    assert lines(state)[0]["usual"] == usual


# --- my_score ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chance", "brier", "said", "place"),
    [(60, 0.24, "40 to 60", "on the line"), (90, 0.33, "above 80", "below the line")],
)
def test_a_made_up_forecaster(
    api: Terminal,
    monkeypatch: pytest.MonkeyPatch,
    chance: float,
    brier: float,
    said: str,
    place: str,
) -> None:
    api.bars["SPY"]["2026-12-29"] = (100.0, 101.0)
    for i in range(100):
        my_call(f"SPY {'higher' if i < 60 else 'lower'} in 1 day", chance=chance)
    at(monkeypatch, LATER)
    scan_notes(api)
    score = my_score()
    text = str(score)
    assert score.data["brier"] == pytest.approx(brier)
    # The usual chance is 75% for the 60 calls that came true and 25% for the 40 that did not.
    assert score.data["brier_usual"] == pytest.approx(0.0625)
    assert f"Brier score: {brier:.3f}" in text and "always saying 50% gives 0.25" in text
    assert "0.062" in text or "0.063" in text
    (group,) = score.data["groups"]
    assert (group["said"], group["calls"], group["happened"]) == (said, 100, 60)
    assert (group["low"], group["high"]) == pytest.approx((0.502, 0.691), abs=0.0005)
    assert group["place"] == place
    assert f"When you said {chance}%, it happened 60 of 100 times (range 50% to 69%)." in text
    (row,) = [line for line in text.splitlines() if line.startswith(said)]
    assert row.endswith(place)
    assert "100 calls scored, 0 open; 60 of 100 were right (60%)." in text


def test_a_group_can_lie_above_the_line_and_a_border_belongs_to_the_lower_group(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.bars["SPY"]["2026-12-29"] = (100.0, 101.0)
    for chance in (20, 20, 20, 20, 21, 80, 81):
        my_call("SPY higher in 1 day", chance=chance)
    at(monkeypatch, LATER)
    scan_notes(api)
    groups = my_score().data["groups"]
    assert [(g["said"], g["calls"]) for g in groups] == [
        ("up to 20", 4),
        ("20 to 40", 1),
        ("60 to 80", 1),
        ("above 80", 1),
    ]
    # 4 of 4: the Wilson range begins at 4 / (4 + 1.96**2) = 0.51, above the 20% said.
    assert groups[0]["place"] == "above the line"


def test_calls_without_a_usual_chance_are_left_out_of_the_comparison(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.bars["NVDA"] = {day: b for day, b in api.bars["NVDA"].items() if day > "2026-12-01"}
    for symbol in ("SPY", "NVDA"):
        api.bars[symbol]["2026-12-29"] = (100.0, 101.0)
    my_call("SPY higher in 1 day", chance=60)
    my_call("NVDA higher in 1 day", chance=90)
    at(monkeypatch, LATER)
    scan_notes(api)
    score = my_score()
    assert score.data["brier"] == pytest.approx((0.16 + 0.01) / 2)
    assert (score.data["with_usual"], score.data["brier_same"]) == (1, pytest.approx(0.16))
    assert "On the 1 of 2 calls that have a usual chance" in str(score)
    assert "0.160" in str(score)
    assert my_score("nvda").data["calls"] == 1


def test_calls_that_share_their_days_do_not_stand_alone(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(20):
        my_call("SPY higher in 20 days", chance=60)
    my_call("NVDA higher in 20 days", chance=60)  # a span that holds the two after it
    my_call("NVDA higher in 5 days", chance=60)  # 29 December to 5 January
    at(monkeypatch, datetime(2027, 1, 5, 12, tzinfo=UTC))
    my_call("NVDA higher in 5 days", chance=60)  # 6 to 12 January
    at(monkeypatch, LATER)
    scan_notes(api)
    assert my_score("SPY").data["alone"] == 1
    assert my_score("NVDA").data["alone"] == 2
    text = str(my_score())
    assert "23 calls, 3 of them do not overlap." in text
    assert "Calls that overlap share the same days, so the ranges look too narrow." in text
    assert "Too few calls to tell yet." in text


def test_20_calls_that_stand_alone_are_not_called_too_few(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    for back in range(20):
        at(monkeypatch, MONDAY + timedelta(days=back))
        my_call("BTC/USD higher in 1 day", chance=60)
        api.bars["BTC/USD"][f"{MONDAY + timedelta(days=back + 1):%Y-%m-%d}"] = (100.0, 101.0)
    at(monkeypatch, LATER)
    scan_notes(api)
    assert my_score().data["alone"] == 20
    assert "Too few" not in str(my_score())


def test_what_was_taken_stands_beside_what_was_left_out(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.bars["SPY"] |= {"2026-12-29": (100.0, 103.0), "2026-12-30": (100.0, 98.0)}
    skip("SPY", hold=1)  # up 3%
    skip("SPY", hold=2)  # down 2%
    took("SPY", hold=2, direction="short")  # down 2% is 2% made
    took("SPY", hold=1, direction="short")  # up 3% is 3% lost
    took("SPY", hold=2, direction="short")
    at(monkeypatch, LATER)
    scan_notes(api)
    score = my_score()
    # 0.10% a side, two sides: (3 - 2) / 2 - 0.2 = 0.3 and (2 - 3 + 2) / 3 - 0.2 = 0.1333.
    assert score.data["skipped"] == {"signals": 2, "mean": pytest.approx(0.3)}
    assert score.data["taken"] == {"signals": 3, "mean": pytest.approx(0.1333, abs=1e-4)}
    text = str(score)
    assert "What you left out made 0.30% on average (2), what you took 0.13% (3)" in text
    assert "The difference is -0.17 points: too few to tell." in text
    assert "0.10% commission a side" in text


def test_ten_of_each_are_not_called_too_few(api: Terminal, monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(10):
        skip("SPY", hold=1)
        took("SPY", hold=1)
    at(monkeypatch, LATER)
    scan_notes(api)
    assert "too few" not in str(my_score()).lower()


def test_the_text_stays_short_and_grades_nobody(
    state: Path, api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert str(my_score()) == "There are no calls or signals yet."
    my_call("SPY higher in 1 day", chance=10)
    assert "No call is scored yet; 1 is open." in str(my_score())
    for chance in (30, 50, 70, 90):
        my_call("SPY higher in 1 day", chance=chance)
    skip("SPY", hold=1)
    at(monkeypatch, LATER)
    scan_notes(api)
    text = str(my_score())
    assert "No taken signal is scored yet." in text
    assert len(text) < 3000
    assert not set(FORBIDDEN_WORDS) & set(text.lower().split())
    assert "UTC days with extended hours; survivors only." in text
    journal = state / "notes" / "journal.jsonl"
    journal.write_bytes(journal.read_bytes().replace(b'"chance":10.0', b'"chance":95.0'))
    assert "1 line of the journal is not as it was written" in str(my_score())
    assert my_score().data["calls"] == 4


# --- the list ------------------------------------------------------------------------------------


def test_the_list_shows_a_scored_note_with_its_result(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.bars["SPY"]["2026-12-29"] = (100.0, 101.5)
    my_call("SPY higher in 1 day", chance=60)
    my_call("SPY lower in 1 day", chance=60)
    skip("SPY", hold=1)
    took("SPY", hold=400)
    at(monkeypatch, LATER)
    scan_notes(api)
    said = notes().splitlines()
    assert said[0] == "The chain is whole: 4 notes and 3 scores."
    assert [line.split(" | ")[-1] for line in said[1:5]] == [
        "open",
        "scored: moved +1.50%",
        "scored: moved +1.50%, not right",
        "scored: moved +1.50%, right",
    ]
    assert "note 5 says what happened to note 1" in what_happened(5, "it rose")


def test_a_long_list_of_scored_notes_stays_short(
    api: Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(25):
        my_call("SPY lower in 1 day", chance=60, why="a long reason " * 40)
    at(monkeypatch, LATER)
    scan_notes(api)
    assert sum(" | " in line for line in notes().splitlines()) == 25
    assert len(notes()) < 3000
