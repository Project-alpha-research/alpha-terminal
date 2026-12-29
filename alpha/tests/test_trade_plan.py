"""A plan written before a trade, and the closed trade beside it; each figure is worked out by hand.

The clock and the terminal are replaced. 2026-12-28 is a Monday.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import book, followed
from alpha_terminal.notes import my_call, notes, skip, what_happened, write
from alpha_terminal.own_trades import plan
from alpha_terminal.own_trades.plan import plan_kept, plan_trade, plans
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

MONDAY = datetime(2026, 12, 28, 15, tzinfo=UTC)
TUESDAY = MONDAY + timedelta(days=1)
WRONG = "closes below the 50-day average"
CATEGORY = {"NVDA": "Stocks", "BTC/USD": "Crypto"}


class Terminal(TerminalApi):
    """Knows the class of two markets and has no bars."""

    def __init__(self) -> None:
        self.answers = True

    def get(self, path: str, params=None, **_more):
        if not self.answers:
            raise TerminalApiError("ALPHA Terminal does not answer.")
        if path == "/api/candles":
            return {"candles": []}
        assert path == "/api/instruments"
        symbol = params["query"]
        return [{"symbol": symbol, "category": CATEGORY[symbol]}] if symbol in CATEGORY else []

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def terminal(state: Path, monkeypatch: pytest.MonkeyPatch) -> Terminal:
    api = Terminal()
    monkeypatch.setattr(write, "TerminalApi", lambda **_options: api)
    monkeypatch.setattr(plan, "TerminalApi", lambda **_options: api)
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


def planned(symbol: str = "NVDA", **changed: object) -> str:
    """The plan of the examples: long at 100, stop 94, out after 10 days."""
    given = {"entry": 100, "stop": 94, "exit": "after 10 days", "wrong_if": WRONG, **changed}
    return plan_trade(symbol, **given)


# --- writing a plan -------------------------------------------------------------------------------


def test_a_plan_is_stored_and_its_risk_is_given(state: Path) -> None:
    said = planned("nvda", qty=50, why="pullback")
    assert "6.00 a share, 6.0% of the entry" in said
    assert "300.00 in money" in said
    assert "NVDA" in said and "after 10 days" in said and WRONG in said and "pullback" in said
    assert "Wrong if: it falls. Risk" in planned(wrong_if="it falls.") and len(lines(state)) == 2
    row = lines(state)[0]
    assert (row["n"], row["type"], row["symbol"], row["direction"]) == (1, "plan", "NVDA", "long")
    assert (row["entry"], row["stop"], row["days"], row["qty"]) == (100, 94, 10, 50)
    assert (row["target"], row["wrong_if"], row["why"]) == (None, WRONG, "pullback")
    assert row["at"] == "2026-12-28T15:00:00+00:00"


def test_a_short_is_the_mirror(state: Path) -> None:
    said = planned(stop=106, direction="short", qty=50)
    assert "6.00 a share, 6.0% of the entry" in said and "300.00 in money" in said
    assert "Nothing is stored" in planned(direction="short")
    assert len(lines(state)) == 1


def test_a_small_price_keeps_its_figures() -> None:
    assert "0.005 a share, 0.5% of the entry" in planned("EUR/USD", entry=1.085, stop=1.08)


@pytest.mark.parametrize(
    ("changed", "word"),
    [
        ({"stop": 106}, "below the entry"),
        ({"stop": 100}, "below the entry"),
        ({"entry": 0}, "above 0"),
        ({"stop": -1}, "above 0"),
        ({"stop": "low"}, "above 0"),
        ({"entry": float("nan")}, "above 0"),
        ({"direction": "up"}, "long or short"),
        ({"target": 90}, "above the entry"),
        ({"days": 0}, "whole number"),
        ({"days": 2.5}, "whole number"),
        ({"qty": 0}, "above 0"),
        ({"symbol": ""}, "symbol"),
    ],
)
def test_what_cannot_be_a_plan_is_one_sentence(state: Path, changed: dict, word: str) -> None:
    said = planned(**changed)
    assert word in said and said.endswith(".") and said.count(". ") == 0
    assert lines(state) == []


def test_stop_exit_and_what_proves_him_wrong_are_needed(state: Path) -> None:
    assert planned(wrong_if=" ") == "Say what would show that you are wrong."
    assert plan_trade("NVDA", 100, 94, "after 10 days") == planned(wrong_if="")
    assert "stop" in planned(stop=None) and "leave" in planned(exit="")
    assert lines(state) == []


@pytest.mark.parametrize(
    ("changed", "days"),
    [
        ({"exit": "10 days"}, 10),
        ({"exit": "After 1 day."}, 1),
        ({"exit": "after 10 days", "days": 5}, 5),
        ({"exit": "below the low of 10 days"}, None),
        ({"exit": "when the trend ends"}, None),
    ],
)
def test_the_days_are_read_from_the_exit(state: Path, changed: dict, days: int | None) -> None:
    planned(**changed)
    assert lines(state)[0]["days"] == days


# --- the list -------------------------------------------------------------------------------------


def test_the_list_is_newest_first_and_holds_plans_only(monkeypatch: pytest.MonkeyPatch) -> None:
    assert plans() == "There are no plans yet."
    planned()
    skip("SPY")
    at(monkeypatch, TUESDAY)
    planned("BTC/USD", exit="when the trend ends", target=130, days=20)
    said = plans().splitlines()
    assert said[0] == "The chain is whole: 3 notes."
    assert "3" in said[2] and "2026-12-29" in said[2] and "BTC/USD" in said[2]
    assert "when the trend ends, target 130, at most 20 days" in said[2]
    assert "2026-12-28" in said[3] and "94" in said[3] and "after 10 days" in said[3]
    assert WRONG in said[3] and "SPY" not in plans()
    assert "BTC/USD" not in plans("nvda")
    assert "No plan fits" in plans("SPY")


def test_an_open_plan_is_one_without_an_answer() -> None:
    planned()
    planned("BTC/USD")
    what_happened(1, "stopped out")
    said = plans(open_only=True)
    assert "BTC/USD" in said and "NVDA" not in said
    assert "NVDA" in plans()


def test_at_most_15_plans_are_shown_and_the_text_stays_short() -> None:
    for _ in range(18):
        planned("A" * 20, exit="a long way out " * 40, wrong_if="a long reason " * 40)
    said = plans()
    assert len(said) < 3000
    assert "3 more plans are not shown." in said
    assert len(planned(why="long " * 2000, wrong_if="long " * 2000)) < 3000


def test_a_changed_plan_is_named_and_the_file_stays_one_chain(state: Path) -> None:
    skip("NVDA")
    planned()
    my_call("NVDA higher in 20 days", chance=60)
    planned("BTC/USD")
    assert notes().startswith("The chain is whole: 4 notes.")
    assert plans().startswith("The chain is whole: 4 notes.")
    assert "2 | 2026-12-28 | NVDA long plan at 100: stop 94, out after 10 days" in notes()
    text = journal(state).read_text()
    journal(state).write_text(text.replace("50-day", "40-day", 1))
    assert plans().startswith("Note 2 was changed after it was written.")
    assert "NVDA" not in plans().split("\n", 1)[1]


def test_notes_shows_a_plan_as_open_until_it_is_answered() -> None:
    planned()
    assert notes().splitlines()[1].endswith("| open")
    assert "NVDA long plan" in notes(open_only=True)
    what_happened(1, "stopped out")
    assert "| answered" in notes()


# --- the trades beside their plans ----------------------------------------------------------------

# The weekdays after Tuesday 29 December: 4 end on 4 January, 10 on the 12th, 15 on the 19th.
BARS = {4: "2027-01-04", 9: "2027-01-11", 10: "2027-01-12", 11: "2027-01-13", 15: "2027-01-19"}


def kept(tmp_path: Path, *fills: str, start: str | None = None):
    path = tmp_path / "mine.csv"
    path.write_text("\n".join(["time,symbol,side,qty,price", *fills]) + "\n")
    return plan_kept(str(path), start)


def held(exit_at: float, day: str, symbol: str = "NVDA", opened: str = "2026-12-29") -> list[str]:
    """A long of 10 bought at 101 and sold on `day`, both at 15:00 UTC."""
    return [
        f"{opened}T15:00:00Z,{symbol},buy,10,101",
        f"{day}T15:00:00Z,{symbol},sell,10,{exit_at}",
    ]


@pytest.mark.parametrize(
    ("exit_at", "bars", "facts"),
    [
        (92, 4, ["left beyond the stop by 2.0% of the entry"]),
        (94.2, 4, ["left at the stop (94.2)"]),
        (93.8, 4, ["left at the stop (93.8)"]),
        (104, 4, ["left earlier than planned (4 bars, planned 10)"]),
        (104, 9, ["left earlier than planned (9 bars, planned 10)"]),
        (104, 10, ["left on the planned day (10 bars)"]),
        (104, 11, ["left on the planned day (11 bars)"]),
        (104, 15, ["held longer than planned (15 bars, planned 10)"]),
        (92, 15, ["left beyond the stop by 2.0% of the entry", "held longer than planned"]),
    ],
)
def test_what_a_trade_did_of_its_plan(
    tmp_path: Path, exit_at: float, bars: int, facts: list[str]
) -> None:
    planned()
    found = kept(tmp_path, *held(exit_at, BARS[bars]))
    assert found.text.startswith("1 closed trade, 1 with a plan.")
    assert all(fact in found.text for fact in facts)
    assert len(found.data["trades"][0]["facts"]) == len(facts)
    assert "+1.0%" in found.text  # 101 paid for a planned 100
    assert WRONG in found.text


def test_a_target_is_reached(tmp_path: Path) -> None:
    planned(target=110)
    assert "reached the target (110.5)" in kept(tmp_path, *held(110.5, BARS[4])).text
    assert "earlier" not in kept(tmp_path, *held(110.5, BARS[4])).text


def test_a_short_is_judged_the_other_way(tmp_path: Path) -> None:
    planned(stop=106, direction="short", exit="when it stops falling", target=90)
    fills = ["2026-12-29T15:00:00Z,NVDA,sell,10,99", "2027-01-04T15:00:00Z,NVDA,buy,10,{}"]
    assert "beyond the stop by 2.0%" in kept(tmp_path, fills[0], fills[1].format(108)).text
    assert "reached the target (89)" in kept(tmp_path, fills[0], fills[1].format(89)).text


def test_an_exit_the_plan_cannot_measure_says_so(tmp_path: Path) -> None:
    planned(exit="when the trend ends")
    assert "a reason the plan does not measure" in kept(tmp_path, *held(104, BARS[4])).text


def test_crypto_counts_every_day_and_an_unknown_market_is_named(
    tmp_path: Path, terminal: Terminal
) -> None:
    planned("BTC/USD")
    fills = held(104, "2027-01-08", "BTC/USD")  # 10 days, 8 of them weekdays
    text = kept(tmp_path, *fills).text
    assert "left on the planned day (10 bars)" in text and "not known, counted" not in text
    terminal.answers = False
    text = kept(tmp_path, *fills).text
    assert "left earlier than planned (8 bars, planned 10)" in text
    assert "Kind of market not known, counted in weekdays: BTC/USD." in text


def test_a_plan_written_after_the_opening_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, TUESDAY + timedelta(minutes=1))
    planned()
    planned(direction="short", stop=106)
    found = kept(tmp_path, *held(104, BARS[4]))
    assert found.text.startswith("1 closed trade, 0 with a plan.")
    assert "1 plan was written after the trade was opened. It is not used." in found.text
    planned()
    planned()
    text = kept(tmp_path, *held(104, BARS[4])).text
    assert "3 plans were written after the trade was opened." in text


def test_the_newest_plan_counts_and_an_old_one_is_not_given_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planned()
    at(monkeypatch, MONDAY + timedelta(hours=1))
    planned()
    first = held(104, "2026-12-30")
    second = held(104, "2027-01-12", opened="2027-01-08")
    found = kept(tmp_path, *first, *second)
    plans_used = [one["plan"] and one["plan"]["n"] for one in found.data["trades"]]
    assert plans_used == [None, 2]
    near = held(104, "2027-01-12", opened="2027-01-07")  # 10 days after the first plan
    found = kept(tmp_path, *first, *near)
    assert [one["plan"]["n"] for one in found.data["trades"]] == [1, 2]
    # A plan that an earlier trade used is not free because the list begins later.
    found = kept(tmp_path, *first, *near, start="2027-01-01")
    assert [one["plan"]["n"] for one in found.data["trades"]] == [1]


def test_the_counts_and_the_two_means(tmp_path: Path) -> None:
    planned()
    text = kept(
        tmp_path,
        *held(111.1, BARS[10]),  # +10%
        *held(90.9, BARS[4], "SPY"),  # -10%
        *held(106.05, BARS[4], "QQQ"),  # +5%
    ).text
    assert "Trades with a plan: 1. Of these: left on the planned day 1." in text
    assert "with a plan +10.00% (1), without a plan -2.50% (2)." in text
    assert "Trades with a plan may differ in other ways too." in text
    assert text.index("2027-01-12") < text.index("2027-01-04")
    for word in ("mistake", "discipline", "should", "good", "bad "):
        assert word not in text.lower()


def test_at_most_12_trades_are_shown_and_the_text_stays_short(tmp_path: Path) -> None:
    fills = []
    for number in range(20):
        name = f"MARKET{number}LONGNAME"
        planned(name, wrong_if="a long reason " * 40)
        fills += held(92, BARS[15], name)
    text = kept(tmp_path, *fills).text
    assert len(text) < 3000
    shown = text.count("2027-01-19")
    assert 5 <= shown <= 12 and f"{20 - shown} more trades are not shown." in text
    assert "left beyond the stop 20, held longer than planned 20" in text


def test_what_cannot_be_read_is_one_sentence(tmp_path: Path) -> None:
    assert plan_kept(str(tmp_path / "none.csv")).text.count(".") <= 3
    assert "first day to count" in kept(tmp_path, *held(104, BARS[4]), start="soon").text
    assert kept(tmp_path).text.startswith("0 closed trades")


# --- under a followed idea ------------------------------------------------------------------------


def followed_from(moment: datetime) -> None:
    line = {"type": "start", "follow": "f1", "idea": "i1", "name": "My idea", "symbol": "NVDA",
            "run": 1, "hold": None, "start": "2026-12-24", "options": {"commission_pct": 0.1},
            "at": moment.isoformat()}  # fmt: skip
    book.journal().add(lambda _rows: [line])


def test_a_followed_idea_shows_the_plan_it_began_with(monkeypatch: pytest.MonkeyPatch) -> None:
    followed_from(MONDAY + timedelta(hours=1))
    assert "Plan of" not in followed()
    at(monkeypatch, MONDAY - timedelta(days=11))
    planned(idea="My idea", stop=91)
    assert "Plan of" not in followed()  # too old
    at(monkeypatch, MONDAY + timedelta(hours=2))
    planned(idea="My idea", stop=92)
    planned(idea="Another", stop=90)
    at(monkeypatch, TUESDAY)
    planned(idea="My idea", stop=93)
    said = followed()
    assert f"Plan of 2026-12-28: stop 92, out after 10 days, wrong if {WRONG}." in said
    assert "1 later plan." in said and "stop 93" not in said and "stop 90" not in said


def test_the_plan_before_the_follow_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    followed_from(MONDAY + timedelta(hours=1))
    planned(idea="  My   idea ", stop=94)
    at(monkeypatch, TUESDAY)
    planned(idea="My idea", stop=93)
    planned(idea="My idea", stop=92)
    assert "Plan of 2026-12-28: stop 94, out after 10 days" in followed()
    assert "2 later plans." in followed()


def test_a_plan_finds_its_follow_also_in_other_capitals() -> None:
    planned(idea="my IDEA", stop=94)
    followed_from(MONDAY + timedelta(hours=1))
    assert "Plan of 2026-12-28: stop 94" in followed()


# --- what stays as it is --------------------------------------------------------------------------


def test_nothing_goes_to_the_ledger(tmp_path: Path, state: Path) -> None:
    planned()
    plans()
    kept(tmp_path, *held(104, BARS[4]))
    assert read_rows() == []
    assert [path.name for path in state.iterdir()] == ["notes"]


def test_it_loads_no_broker_code() -> None:
    code = (
        "import sys, alpha_terminal.own_trades.plan\n"
        "print([m for m in sys.modules if 'broker' in m.lower() or 'brueconnect' in m.lower()])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
