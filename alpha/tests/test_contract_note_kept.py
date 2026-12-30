"""An answer that shows a kept figure of a future says that the joining of contracts is not known.

One made-up market is read under two names, `W05.F` and `W05`, so the name alone makes the
difference. The tests themselves are in `test_contract_note.py`, the closer looks at a run in
`test_contract_note_looks.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean, runs_table
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.follow import follow, followed, update_follows
from alpha_terminal.follow_rival import pause_and_rival
from alpha_terminal.ideas.card import add_run
from alpha_terminal.ideas.know import what_do_we_know
from alpha_terminal.ideas.know_parts import market_parts_of
from alpha_terminal.ideas.memory import note_lesson
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.story import Code, Table, idea_story, story_parts
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.notes import my_call, my_score, notes, took, write
from alpha_terminal.notes.score import score_notes
from alpha_terminal.reports.market_pages import market_document
from alpha_terminal.reports.page import idea_document
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import eye as eye_module
from alpha_terminal.setup_lab import eye_score, eye_test, setup_lab
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT
from alpha_terminal.trade_filter import study as filter_study
from alpha_terminal.trade_filter.study import trade_filter
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

SAID = "How LSE joins one contract to the next is not known"
SENTENCE = f"{SAID}; a jump at a change of contract can be in these returns."
FILE = "My Data file 'W05.F', a local file and not LSE market data"
ONE_AND_OTHER = [("W05.F", 1), ("W05", 0)]
TRADES = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(2, len(df) - 12, 7)]'
FIRST_DAY = "2020-01-01"


def market(count: int = 400, seed: int = 5) -> pd.DataFrame:
    """A walk that rises by 7% at each 61st bar, as at a change of contract."""
    moves = np.random.default_rng(seed).uniform(-0.012, 0.012, count)
    moves[60::61] = 0.07
    close = 100 * np.cumprod(1 + moves)
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close) * 1.002, np.minimum(opened, close) * 0.998
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    ts = pd.date_range(FIRST_DAY, periods=count).as_unit("s").asi8
    return pd.DataFrame({"ts": ts, **prices})


def library(*names: str, count: int = 1500) -> None:
    """These markets, which move apart; a name that ends with `.F` is a future."""
    known = {}
    for seed, name in enumerate(names, 5):
        frame = market(count, seed).drop(columns="ts")
        frame.index = pd.date_range(FIRST_DAY, periods=count)
        known[Market(name, "futures" if name.endswith(".F") else "etf")] = CleanBars(frame, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2045, 1, 1), known=known)


def run_on(symbol: str, script: str = TRADES, **options: object) -> int:
    AlphaEngine().run(script, market(), symbol, "1d", {"commission_pct": 0.1, **options})
    return len(read_rows())


def check(text: str, times: int) -> None:
    assert text.count(SAID) == text.count(SENTENCE) == times
    assert len(text) < MAX_TEXT


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


# --- the answers on kept runs ----------------------------------------------------------------


@pytest.mark.parametrize(("symbol", "times"), ONE_AND_OTHER)
def test_the_answers_on_a_kept_run_say_it_once(api: TerminalApi, symbol: str, times: int) -> None:
    run = run_on(symbol)
    note_lesson("It works in spring", runs=[run])
    check(idea_story(str(run), api=api), times)
    check(what_do_we_know(symbol), times)
    check(runs_table.tested_ideas(), times)


def test_the_story_says_it_directly_behind_the_result(api: TerminalApi) -> None:
    line = idea_story(str(run_on("W05.F")), api=api).splitlines()[1]
    assert line.startswith("Newest result: ") and line.endswith(f"a side. {SENTENCE}")


def test_a_file_named_like_a_future_gets_no_sentence(api: TerminalApi) -> None:
    run = run_on("W05.F", alpha_data_source=FILE)
    for text in (
        idea_story(str(run), api=api), what_do_we_know("W05.F"), runs_table.tested_ideas()
    ):  # fmt: skip
        assert "W05.F" in text
        check(text, 0)


def test_a_run_without_a_figure_brings_no_sentence() -> None:
    row = {"kind": "run", "market": "W05.F|1d", "readings": {}, "costs": {"on": True, "pct": 0.1}}
    append_row({**row, "labels": ["error"], "error": "broken"})
    text = what_do_we_know("W05.F")
    assert "it ended with an error" in text
    check(text, 0)
    check(runs_table.tested_ideas(), 0)
    append_row({**row, "kind": "look", "look": "real_costs", "options": {"run": 1}})
    assert "no Sharpe" in runs_table.tested_ideas()
    check(runs_table.tested_ideas(), 0)


# --- the list of runs ------------------------------------------------------------------------


def kept(symbol: str, sharpe: float | None = 1.0, **more: object) -> int:
    row = {"kind": "run", "market": f"{symbol}|1d", "costs": {"on": True, "pct": 0.1}}
    readings = {} if sharpe is None else {"sharpeRatio": sharpe}
    return append_row({**row, "labels": [], "readings": readings, **more})["run_index"]


def test_the_list_says_it_for_a_ranking_of_the_class_and_for_a_mix() -> None:
    kept("PANEL:etf", kind="panel")
    check(runs_table.tested_ideas(), 0)
    kept("PANEL:futures", kind="panel")
    check(runs_table.tested_ideas(), 1)
    kept("MIX", kind="mix", options={"runs": [1, 1]})
    check(runs_table.tested_ideas(newest=1), 0)
    kept("MIX", kind="mix", options={"runs": [1, 2]})
    check(runs_table.tested_ideas(newest=1), 1)


@pytest.mark.parametrize(("future_at", "times"), [("newest", 1), ("oldest", 0)])
def test_a_list_that_is_cut_says_it_for_the_lines_it_shows(future_at: str, times: int) -> None:
    long = {"options": {"name": "x" * 60}}
    count = 60
    for n in range(count):
        kept("W05.F" if n == (count - 1 if future_at == "newest" else 0) else "W05", **long)
    text = runs_table.tested_ideas(newest=count)
    assert "older runs are not shown." in text
    check(text, times)


# --- the pages -------------------------------------------------------------------------------


def story_words(name: str) -> str:
    said = []
    for part in story_parts(name):
        for item in part.items:
            if isinstance(item, Table):
                said += ["  ".join(row) for row in item.rows]
            else:
                said.append(item.text if isinstance(item, Code) else item)
    return "\n".join(said)


def page_words(blocks: list[dict]) -> str:
    """The text of a page without its line breaks."""
    return " ".join(" ".join(block.get("text", "") for block in blocks).split())


@pytest.mark.parametrize(
    ("symbols", "times"),
    [(["W05.F", "W05"], 1), (["W06", "W05"], 0), (["W05.F"], 1), (["W05", "W05.F"], 1)],
)
def test_the_pages_of_one_script_say_it_once(symbols: list[str], times: int) -> None:
    for symbol in symbols:
        add_run("Two markets", run_on(symbol))
    assert story_words("Two markets").count(SENTENCE) == times
    assert page_words(idea_document("script-1", read_rows())).count(SENTENCE) == times


def test_the_story_of_a_setup_on_a_future_says_it_once() -> None:
    setup_lab(market(), lambda df: df.index % 25 == 3, symbol="W05.F")
    assert story_words("1").count(SENTENCE) == 1


@pytest.mark.parametrize(("symbol", "times"), ONE_AND_OTHER)
def test_the_research_page_says_it_once(symbol: str, times: int) -> None:
    run_on(symbol)
    blocks = market_document(symbol, market_parts_of([symbol]), read_rows())
    assert page_words(blocks).count(SENTENCE) == times


# --- the followed ideas ----------------------------------------------------------------------


class Lse:
    """The provider: the first `shown` bars of the market, under any name."""

    name, shown = "lse", 300

    def configured(self) -> bool:
        return True

    def candles(self, _symbol: str, _timeframe: str, **_: object) -> pd.DataFrame:
        return market().iloc[: self.shown]


class Paper:
    """Ideas that are followed on `Lse`, each named by its market."""

    def __init__(self) -> None:
        self.bars, app = Lse(), build_app()
        app.state.registry.register(self.bars)
        self.client = TestClient(app, base_url="http://127.0.0.1")
        self.api = TerminalApi(client=self.client)

    def tested(self, symbol: str) -> int:
        asked = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": TRADES}
        self.client.post("/api/backtest", json={**asked, "options": {"commission_pct": 0.1}})
        return len(read_rows())

    def follow(self, symbol: str, challenger: str | None = None) -> None:
        save_idea(symbol, run=self.tested(symbol), api=self.api)
        beside = {} if challenger is None else {"challenger": self.tested(challenger)}
        assert "is followed on paper" in follow(symbol, api=self.api, **beside)

    def days(self, count: int) -> None:
        self.bars.shown += count
        update_follows(self.api, Pacer(clock=lambda: 0.0, sleep=lambda _s: None))


@pytest.fixture
def paper() -> Paper:
    return Paper()


def test_followed_says_it_once_when_a_future_has_a_paper_day(paper: Paper) -> None:
    for symbol in ("W05.F", "W06.F", "W05"):
        paper.follow(symbol)
    check(followed(), 0)
    paper.days(5)
    check(followed(), 1)


def test_followed_says_nothing_of_contracts_for_a_fund(paper: Paper) -> None:
    paper.follow("W05")
    paper.days(5)
    check(followed(), 0)


@pytest.mark.parametrize(
    ("idea", "challenger", "times"),
    [("W05", "W05.F", 1), ("W05.F", "W05", 1), ("W05.F", "W06.F", 1), ("W05", "W06", 0)],
)
def test_the_idea_and_its_challenger_say_it_once(
    paper: Paper, idea: str, challenger: str, times: int
) -> None:
    paper.follow(idea, challenger)
    paper.days(5)
    check(str(pause_and_rival(idea)), times)


def test_a_challenger_without_a_common_day_shows_no_figure(paper: Paper) -> None:
    paper.follow("W05", "W05.F")
    check(str(pause_and_rival("W05")), 0)


@pytest.mark.parametrize(("symbol", "times"), ONE_AND_OTHER)
def test_the_story_says_it_for_the_paper_return_alone(
    paper: Paper, monkeypatch: pytest.MonkeyPatch, symbol: str, times: int
) -> None:
    """The run it was saved with has no figure on record any more."""
    paper.follow(symbol)
    paper.days(5)
    bare = [{**row, "readings": {}} for row in read_rows()]
    monkeypatch.setattr("alpha_terminal.ideas.story_records.read_rows", lambda: bare)
    text = story_words(symbol)
    assert "paper return" in text
    assert text.count(SENTENCE) == times


# --- the notes -------------------------------------------------------------------------------

MONDAY = datetime(2026, 12, 28, 15, tzinfo=UTC)


class Flat(TerminalApi):
    """Bars at 100 each day; the third day after `MONDAY` closes at 107, and it stays there."""

    def __init__(self) -> None:
        pass

    def get(self, path: str, params: dict | None = None, **_: object) -> object:
        if path == "/api/instruments":
            return [{"symbol": params["query"], "category": "Crypto"}]
        jump = MONDAY.date() + timedelta(days=3)
        rows = []
        for back in range(200, -30, -1):
            begins = datetime(2026, 12, 28, tzinfo=UTC) - timedelta(days=back)
            opened = 107.0 if begins.date() > jump else 100.0
            close = 107.0 if begins.date() >= jump else 100.0
            if begins <= clean.clock():
                rows.append([begins.timestamp(), opened, 107.0, 100.0, close, 1.0])
        return {"candles": rows[-params["limit"] :]}

    def close(self) -> None:
        pass


@pytest.mark.parametrize(("symbol", "times"), ONE_AND_OTHER)
def test_the_scores_of_notes_say_it_once(
    monkeypatch: pytest.MonkeyPatch, symbol: str, times: int
) -> None:
    api = Flat()
    monkeypatch.setattr(write, "TerminalApi", lambda **_options: api)
    monkeypatch.setattr(clean, "clock", lambda: MONDAY)
    my_call(f"{symbol} higher in 5 days", chance=60)
    took(symbol, "long", hold=5)
    check(notes(), 0)
    check(str(my_score()), 0)
    later = MONDAY + timedelta(days=10)
    monkeypatch.setattr(clean, "clock", lambda: later)
    assert score_notes(api, Pacer(clock=lambda: 0.0, sleep=lambda _s: None), later) == []
    assert "scored: moved +7.00%, right" in notes()
    assert "What you took made 6.80% on average (1)." in str(my_score())
    check(notes(), times)
    check(str(my_score()), times)


# --- the eye test and the trade filter -------------------------------------------------------


@pytest.mark.parametrize(("end", "times"), [(".F", 1), ("", 0)])
def test_the_eye_score_says_it_once(end: str, times: int) -> None:
    library(*(f"W{n:02}{end}" for n in range(5, 11)), count=900)
    test_id = eye_test(lambda df: df.index % 70 == 60, name="contracts", group="all", pairs=6).data[
        "id"
    ]
    with eye_module.changing(test_id) as key:
        for pair in key["pairs"]:
            pair["answer"] = "L"
    text = str(eye_score("contracts"))
    assert "Mean return after costs" in text
    check(text, times)


def filter_lab(_program: str, payload: dict, _timeout: float) -> dict:
    """Every second trade is kept."""
    kept_trades = np.full(len(payload["gained"]), np.nan)
    for _, read in payload["folds"]:
        kept_trades[read] = np.array(read) % 2
    dealt = np.tile(kept_trades, (payload["deals"], 1))
    return {"kept": kept_trades, "kept_dealt": dealt, "use": np.ones(13)}


def each_seventh(df: pd.DataFrame) -> pd.Series:
    return df.index % 7 == 0


def not_on_the_first(df: pd.DataFrame) -> pd.Series:
    """`each_seventh`, but never on the first market of the library."""
    first = market(1500, 5)["close"].iloc[0]
    return (df.index % 7 == 0) & (abs(df["close"].iloc[0] - first) > 1e-6)


@pytest.mark.parametrize(
    ("names", "group", "rule", "times"),
    [
        (("W05.F", "W06"), "all", each_seventh, 1),
        (("W05", "W06"), "all", each_seventh, 0),
        (("W05.F", "W06.F"), "futures", each_seventh, 1),
        (("W05.F", "W06"), "all", not_on_the_first, 0),
    ],
)
@pytest.mark.parametrize("many_notes", [False, True])
def test_the_trade_filter_of_a_rule_says_it_once(
    monkeypatch: pytest.MonkeyPatch,
    names: tuple[str, ...],
    group: str,
    rule: Callable,
    times: int,
    many_notes: bool,
) -> None:
    monkeypatch.setattr(filter_study, "run_lab", filter_lab)
    if many_notes:
        many = [f"Note {n} " + "x" * 200 for n in range(20)]
        monkeypatch.setattr(filter_study, "lookahead_facts", lambda _check: many)
    library(*names)
    text = str(trade_filter(rule=rule, group=group))
    assert "All read: " in text
    assert ("More notes in" in text) == many_notes
    check(text, times)
