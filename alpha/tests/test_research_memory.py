"""Lessons and the queue: what was learned is kept, and each reading says if its ground has moved.

The runs go through the app; the bars library is written as the scan writes it.
"""

from __future__ import annotations

import gzip
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.engine.datastore import frame_bytes
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.ideas import memory
from alpha_terminal.ideas.memory import lessons, note_lesson, queue
from alpha_terminal.ideas.memory_records import LessonStates, read_lessons
from alpha_terminal.ideas.records import notes_path, read_notes
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient

SCRIPT = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, len(df) - 5, 25)]'
SAID = "Breakouts on gold lost their gain after costs"
NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(memory, "clock", lambda: NOW)
    return tmp_path / "state"


@pytest.fixture
def client(walk400: pd.DataFrame) -> TestClient:
    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
            return walk400.copy()

    app = build_app()
    app.state.registry.register(Bars())
    return TestClient(app, base_url="http://127.0.0.1")


def backtest(client: TestClient, symbol: str = "GLD", timeframe: str = "1d", **options) -> int:
    body = {"provider": "lse", "symbol": symbol, "timeframe": timeframe, "script": SCRIPT}
    client.post("/api/backtest", json={**body, **options})
    return read_rows()[-1]["run_index"]


def library(state: Path, bars: pd.DataFrame, symbol: str = "GLD") -> None:
    folder = state / "bars"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{symbol}.csv.gz").write_bytes(gzip.compress(frame_bytes(bars), mtime=0))


def times_changed(bars: pd.DataFrame, factor: float, part: slice = slice(None)) -> pd.DataFrame:
    changed = bars.copy()
    for column in ("open", "high", "low", "close"):
        changed.loc[changed.index[part], column] *= factor
    return changed


def later(bars: pd.DataFrame, count: int) -> pd.DataFrame:
    more = bars.tail(count).assign(ts=[bars.ts.iloc[-1] + 86400 * (i + 1) for i in range(count)])
    return pd.concat([bars, more], ignore_index=True)


# --- lessons -------------------------------------------------------------------------------------


def test_a_lesson_keeps_its_run_and_what_the_run_rested_on(client: TestClient) -> None:
    run = backtest(client)
    before = ledger_path().read_bytes()
    said = note_lesson(f"  {SAID}\n", runs=[run], scope="daily bars")
    sharpe = read_rows()[0]["readings"]["sharpeRatio"]
    rests = f"run 1 (Sharpe {sharpe:.2f}, 0.10% a side)"
    assert said == f'Stored as lesson 1: "{SAID}" It rests on {rests}.'
    (row,), damaged = read_notes("lessons")
    assert (row["text"], row["market"], row["scope"], damaged) == (SAID, "GLD", "daily bars", 0)
    (kept,) = row["runs"]
    assert kept["engine_version"] == ENGINE_VERSION
    assert kept["candles"] == read_rows()[0]["data"][0]["sha256"]
    assert kept["sharpe"] == sharpe
    assert lessons().startswith(f"Lesson 1, 2026-12-09 (GLD, daily bars): {SAID} [{rests}] State: ")
    assert ledger_path().read_bytes() == before


def test_a_newer_engine_makes_a_lesson_old_and_nothing_is_stored(
    client: TestClient, state: Path, walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    note_lesson(SAID, runs=[backtest(client)])
    library(state, walk400)
    stored = notes_path("lessons").read_bytes()
    assert lessons().endswith("State: holds as noted.")
    with monkeypatch.context() as patch:
        patch.setattr("alpha_terminal.engine.ENGINE_VERSION", ENGINE_VERSION + 2)
        assert lessons().endswith(
            f"State: old: run 1 used engine {ENGINE_VERSION}, today it is {ENGINE_VERSION + 2}. "
            "Run it again to see if it still holds."
        )
    assert lessons().endswith("State: holds as noted.")
    assert notes_path("lessons").read_bytes() == stored


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda b: times_changed(b, 1.01, slice(100, 101)), "old: 1 earlier close was changed"),
        (lambda b: times_changed(b, 0.5), "holds as noted."),
        (lambda b: times_changed(b, 0.5, slice(0, 200)), "holds as noted."),
        (lambda b: later(b, 10), "holds as noted; 10 new bars since."),
        (lambda b: later(b, 1), "holds as noted; 1 new bar since."),
        (lambda b: b.iloc[5:], "holds as noted."),
        (lambda b: b.assign(ts=b.ts + 86400 * 1000), "holds as noted; data not compared."),
    ],
    ids=["one close", "split", "split inside", "ten later", "one later", "lost days", "no overlap"],
)
def test_only_changed_earlier_closes_make_a_lesson_old(
    client: TestClient, state: Path, walk400: pd.DataFrame, change, said: str
) -> None:
    note_lesson(SAID, runs=[backtest(client)])
    library(state, change(walk400))
    assert f"State: {said}" in lessons()


def test_new_bars_are_left_out_for_a_text_that_must_not_change_each_day(
    client: TestClient, state: Path, walk400: pd.DataFrame
) -> None:
    note_lesson(SAID, runs=[backtest(client)])
    library(state, later(walk400, 10))
    (lesson,), _ = read_lessons()
    assert LessonStates(count_new_bars=False).of(lesson) == "holds as noted"
    assert LessonStates().of(lesson) == "holds as noted; 10 new bars since"


def test_the_changed_days_are_counted_and_the_first_is_named(
    client: TestClient, state: Path, walk400: pd.DataFrame
) -> None:
    note_lesson(SAID, runs=[backtest(client), backtest(client)])
    library(state, times_changed(walk400, 1.01, slice(100, 103)))
    # Bar 100 of bars that begin on 2010-01-01.
    said = "old: 3 earlier closes were changed by the source, the first on 2010-04-11."
    assert f"State: {said}" in lessons()


def test_a_run_that_cannot_be_compared_says_so(
    client: TestClient, state: Path, walk400: pd.DataFrame
) -> None:
    library(state, walk400)
    library(state, walk400, "TLT")
    for run in (backtest(client, "SPY"), backtest(client, timeframe="1h")):
        note_lesson("Not in the library, or no daily bars", runs=[run])
    append_row({"kind": "setup_lab", "market": "TLT|1d", "engine_version": ENGINE_VERSION})
    note_lesson("Three quiet days", runs=[3])
    assert lessons().count("State: holds as noted; data not compared.") == 3


def test_a_run_on_the_owners_own_file_is_not_compared(
    client: TestClient, state: Path, walk400: pd.DataFrame
) -> None:
    backtest(client)
    own = {k: v for k, v in read_rows()[0].items() if k not in ("schema", "run_index")}
    append_row({**own, "readings": {"alphaDataSource": "My Data file 'GLD', a local file"}})
    library(state, times_changed(walk400, 1.01, slice(100, 101)))
    note_lesson(SAID, runs=[1])
    note_lesson("From a file of my own", runs=[2])
    own_file, source = lessons().split("\n")
    assert own_file.endswith("State: holds as noted; data not compared.")
    assert "State: old: 1 earlier close was changed" in source


def test_a_lesson_on_two_runs_tells_the_least_that_is_true_of_both(
    client: TestClient, state: Path, walk400: pd.DataFrame
) -> None:
    note_lesson("Both fell", runs=[backtest(client), backtest(client, "SPY")])
    library(state, later(walk400, 10))
    assert "State: holds as noted; data not compared." in lessons()
    library(state, later(walk400, 3), "SPY")
    assert "State: holds as noted; 3 new bars since." in lessons()


def test_a_figure_without_a_commission_says_so() -> None:
    append_row({"kind": "run", "market": "GLD|1d", "costs": {"pct": 0.0},
                "readings": {"sharpeRatio": None, "netProfit": 1234.4}})  # fmt: skip
    said = note_lesson(SAID, runs=[1])
    assert "It rests on run 1 (net profit 1,234, not after costs)." in said


def test_a_run_with_its_own_last_day_has_no_new_bars(
    client: TestClient, state: Path, walk400: pd.DataFrame
) -> None:
    note_lesson(SAID, runs=[backtest(client, options={"to": "2010-12-31"})])
    assert read_rows()[0]["options"]["to"] == "2010-12-31"
    library(state, walk400)
    assert "State: holds as noted." in lessons()


def test_a_lesson_without_a_run_is_a_view_and_an_unknown_run_stores_nothing() -> None:
    assert note_lesson(SAID, runs=[1]) == "Nothing is stored: there are no runs yet."
    assert "your view, not from a run" in note_lesson("Fridays are noisy", market="gld")
    append_row({"kind": "run", "market": "GLD|1d"})
    append_row({"kind": "run", "market": "SPY|1d"})
    assert note_lesson(SAID, runs=[1, 9]) == (
        "Nothing is stored: there is no run 9, and the newest run is 2."
    )
    assert note_lesson("  ") == "Nothing is stored. Write the lesson in one sentence."
    assert len(read_notes("lessons")[0]) == 1
    # The runs share no market, so none is taken from them; each still finds the lesson.
    note_lesson("Both fell", runs=[1, 2])
    assert read_notes("lessons")[0][-1]["market"] == ""
    assert "Both fell" in lessons("spy")
    assert "Fridays" not in lessons("spy")
    assert "Both fell" not in lessons(text="friday")
    assert lessons("QQQ") == "No lesson is noted for QQQ yet."


def test_a_run_on_many_markets_names_no_market() -> None:
    append_row({"kind": "setup_scan", "market": "LIBRARY|1d"})
    append_row({"kind": "panel", "market": "PANEL:stock|1d"})
    append_row({"kind": "run", "market": "GLD|1d"})
    note_lesson("Quiet days are common", runs=[1])
    note_lesson("Rankings turn over fast", runs=[2])
    note_lesson("Both agree", runs=[1, 3])
    append_row({"kind": "mix", "market": "MIX|1d"})
    note_lesson("Equal parts did as well", runs=[4])
    markets = [row["market"] for row in read_notes("lessons")[0]]
    assert markets == ["", "", "", ""]
    assert "LIBRARY" not in lessons() and "PANEL" not in lessons()
    assert [lesson.markets for lesson in read_lessons()[0]] == [(), ("GLD",), (), ()]


def test_a_lesson_on_many_runs_names_four_and_counts_the_rest() -> None:
    for _ in range(6):
        append_row({"kind": "run", "market": "GLD|1d"})
    assert note_lesson(SAID, runs=range(1, 6)).endswith("run 1, run 2, run 3, run 4, 1 more run.")
    assert note_lesson(SAID, runs=range(1, 7)).endswith("run 4, 2 more runs.")


def test_a_replaced_lesson_is_kept_and_marked() -> None:
    note_lesson("Gold rises in January")
    said = "Nothing is stored: there is no lesson 7 to replace."
    assert note_lesson("Gold falls", replaces=7) == said
    first = notes_path("lessons").read_bytes()
    assert "It replaces lesson 1" in note_lesson("Only before 2015", replaces=1)
    assert notes_path("lessons").read_bytes().startswith(first)
    newest, oldest = lessons().split("\n")
    assert newest.startswith("Lesson 2") and newest.endswith("State: holds as noted.")
    assert oldest.startswith("Lesson 1") and oldest.endswith("State: replaced by lesson 2.")


# --- the queue -----------------------------------------------------------------------------------


def test_the_queue_groups_by_state_with_what_is_due_first() -> None:
    before = (NOW - timedelta(days=1)).date().isoformat()
    day = NOW.date().isoformat()
    queue("Late", "revisit", "earnings are over", "QQQ", until=day)
    queue("Set down", "set aside", "too few trades", "spy")
    queue("Waits", "Waiting for data", "needs bars before 2016", "GLD", until=before)
    queue("Look into", "investigate", "why only in 2020?")
    queue("Eye on", "watch", "it is quiet")
    assert queue() == "\n".join(
        [
            "Due now:",
            f"- Waits | waiting for data | GLD | needs bars before 2016 | {day} | until {before}",
            "Watch:",
            f"- Eye on | it is quiet | {day}",
            "Investigate:",
            f"- Look into | why only in 2020? | {day}",
            "Set aside:",
            f"- Set down | SPY | too few trades | {day}",
            "Revisit:",
            # `until` is today: it is due after that day.
            f"- Late | QQQ | earnings are over | {day} | until {day}",
        ]
    )


def test_the_last_state_counts_and_earlier_times_are_told() -> None:
    queue("Gold in January", "set aside", "too few trades", "GLD")
    queue("gold  in january", "watch", "January is near")
    said = queue("Gold in January", "set aside", "no better than random dates", until="2027-03-01")
    assert said == (
        '"Gold in January" is now in the state set aside: no better than random dates. '
        "It stands under Due now after 2027-03-01. This is a note. A test of it runs as always."
    )
    text = queue()
    assert text.count("- Gold in January") == 1
    assert "GLD | no better than random dates" in text
    assert "Set aside more than once: Gold in January 2 times." in text
    # The same state again needs no new reason, and it is not a third time.
    queue("Gold in January", "set aside", until="2027-04-01")
    assert "no better than random dates | 2026-12-09 | until 2027-04-01" in queue()
    assert "2 times" in queue()


def test_what_is_missing_is_asked_for_and_nothing_is_stored() -> None:
    assert queue() == "No idea waits in the queue."
    five = "The five states: watch, investigate, waiting for data, set aside, revisit."
    assert queue("A", "parked", "x") == f'Nothing is stored. "parked" is not a state. {five}'
    assert queue("A") == f"Nothing is stored. Give the idea a state. {five}"
    assert queue("A", "watch") == 'Nothing is stored. Why is "A" now in the state watch?'
    for until in ("March", "2027-3-1", "20270301", "2027-02-30"):
        assert "Write it as YYYY-MM-DD" in queue("A", "watch", "x", until=until)
    assert not notes_path("queue").exists()
    queue("A", "watch", "x")
    assert "Why is" in queue("A", "revisit")
    assert "the day is not kept" in queue("A", "investigate", "y", until="2020-01-01")
    assert "Due now" not in queue()


# --- both ----------------------------------------------------------------------------------------


def test_a_damaged_line_is_counted_and_the_rest_is_shown() -> None:
    note_lesson(SAID)
    queue("A", "watch", "x")
    for name in ("lessons", "queue"):
        with notes_path(name).open("ab") as fh:
            fh.write(b'{"text": "cut sh\n{"text": 3}\n')
    assert SAID in lessons() and "2 lines of the lessons cannot be read." in lessons()
    assert "- A | x" in queue() and "2 lines of the queue cannot be read." in queue()


def test_two_processes_lose_no_line() -> None:
    code = (
        "import sys; from alpha_terminal.ideas.memory import note_lesson, queue\n"
        "for i in range(20): note_lesson(f'{sys.argv[1]} {i}'); "
        "queue(f'{sys.argv[1]} {i}', 'watch', 'x')"
    )
    both = [subprocess.Popen([sys.executable, "-c", code, who]) for who in "ab"]
    assert [one.wait(120) for one in both] == [0, 0]
    for name in ("lessons", "queue"):
        rows, damaged = read_notes(name)
        assert sorted(row["n"] for row in rows) == list(range(1, 41))
        assert damaged == 0


def test_long_lists_stay_short_and_say_what_is_left_out() -> None:
    append_row({"kind": "run", "market": "GLD|1d"})
    before = ledger_path().read_bytes()
    for number in range(100):
        note_lesson(f"{number} " + "word " * 300, runs=[1])
        queue(f"{number} " + "name " * 50, "watch", "why " * 200, until="2026-01-01")
    for text, name in ((lessons(), "older lessons"), (queue(), "older ideas")):
        assert len(text) < 3000
        shown = text.count("\nLesson ") + text.startswith("Lesson ") + text.count("\n- ")
        assert shown > 5
        assert f"{100 - shown} {name} not shown." in text
    assert lessons().startswith("Lesson 100,")
    assert ledger_path().read_bytes() == before


def test_short_lists_show_fifteen_lessons_and_twenty_five_ideas() -> None:
    queue("Old but due", "watch", "x", until="2026-01-01")
    for number in range(30):
        note_lesson(f"L{number}")
        queue(f"N{number}", "watch", "x")
    assert "15 older lessons not shown." in lessons()
    text = queue()
    assert text.count("\n- ") == 25 and "6 older ideas not shown." in text
    assert "Old but due" in text


def test_the_panel_lists_the_calls() -> None:
    calls = {tool.call for tool in load_tools()}
    assert {
        f"alpha_terminal.ideas.memory:{n}" for n in ("note_lesson", "lessons", "queue")
    } <= calls
