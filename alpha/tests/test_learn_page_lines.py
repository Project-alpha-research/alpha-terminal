"""Every line of a report page that holds a figure finds a card that fits, and no other one.

The page is a real one: a backtest through our engine, written by `write_reports` and read back
through the terminal's own routes. The expected cards stand in tables here, written by hand.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import return_source
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.card import add_run, idea_card
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.learn import card_for, explain
from alpha_terminal.reports import page
from alpha_terminal.reports.labels import READING_LABELS
from alpha_terminal.reports.write import write_reports
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.backtest.contract import BacktestError

EVERY_TEN = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, 980, 10)]'
HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
NO_CARD = "No card fits these words. There is one for:"
# The card of each line of a page that holds a figure, by what the line begins with. A line under
# one of the headings of `UNDER` has the card of its heading, whatever it begins with.
STARTS = {
    "Last run: ": "record",
    "Details: ": "record",
    "Sharpe ": "sharpe",
    "Deflated Sharpe ": "deflated-sharpe",
    "Trades": "trades",
    "Look-ahead: ": "look-ahead",
    "Dates ": "earlier-recent",
    "Bars ": "bars",
    "Return a year ": "profit",
    "Worst fall ": "worst-fall",
    "Holding, ": "holding",
    "Random dates ran ": "random-dates",
    "Equity line ": "profit",
    "For pictures, ask: ": "profit",
    "Runs of this idea: ": "record",
    "Standard error of the yearly Sharpe: ": "sharpe",
    "Track record needed: ": "track-record",
    "Trade streaks: ": "trade-streaks",
    "Profit concentration: ": "profit",
    "Break-even cost: ": "costs",
    "Average trade in average losses ": "trade-worth",
    "Omega at 0 ": "omega",
    "Tail ratio ": "tail-ratio",
    "Ulcer index ": "ulcer-index",
    "Recovery factor ": "recovery-factor",
    "Up capture ": "capture",
    "Down capture ": "capture",
    "A capture of 1.00 means: ": "capture",
    "Sharpe a year (as if bars were independent) ": "corrected-sharpe",
    "Sharpe corrected ": "corrected-sharpe",
    "Best 5 days: ": "best-days",
    "Readings; no tested edge.": "bars",
}
UNDER = {
    "Every run": "record",
    "1. The market's own move": "market-move",
    "2. Calm and wild markets": "calm-wild",
    "3. When it changed": "when-changed",
    "4. Years": "years",
}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def bars_of(moves: np.ndarray) -> pd.DataFrame:
    close = 100 * np.cumprod(1 + np.r_[0.0, moves])
    ts = 1262304000 + np.arange(len(close)) * 86400
    same = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"ts": ts, **same, "volume": 1e3})


def market(mean: float = 0.001) -> pd.DataFrame:
    """1,000 days in four blocks, calm and wild in turn."""
    rng = np.random.default_rng(3)
    return bars_of(np.concatenate([rng.normal(mean, v, 250) for v in (0.005, 0.03) * 2]))


def backtest(bars: pd.DataFrame, script: str = EVERY_TEN, **options: object) -> int:
    AlphaEngine().run(script, bars, "TEST", "1d", options)
    return len(read_rows())


def terminal() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def written() -> list[tuple[str, str]]:
    """Each line of the report pages in the Notebook, with the heading above it."""
    api = terminal()
    return lines_of(api, [receipt.page_id for receipt in write_reports(api)])


def lines_of(api: TerminalApi, ids: list[str]) -> list[tuple[str, str]]:
    found, heading = [], ""
    for block in [one for page_id in ids for one in api.get(f"/api/notebooks/{page_id}")["blocks"]]:
        heading = block.get("text", "") if block.get("bold") else heading
        found += [(heading, line) for line in block.get("text", "").split("\n")]
    return found


def line_of(start: str) -> str:
    return next(line for _, line in written() if line.startswith(start))


def id_of(text: str, run: int | None = None) -> str | None:
    return explain(text, run).data.get("card")


def expected(heading: str, line: str) -> str:
    if heading in UNDER and not line.startswith("Best 5 days: "):
        return UNDER[heading]
    # The last line of the page stands in the first column again.
    if heading.startswith("All readings") and not line.startswith("Readings; no tested edge."):
        if line.startswith(tuple(READING_LABELS.values())):
            name = max((n for n in READING_LABELS.values() if line.startswith(n)), key=len)
            return card_for(name).id
        return "record"  # a further line of the notes
    return STARTS[max((start for start in STARTS if line.startswith(start)), key=len)]


def test_each_line_with_a_figure_finds_the_card_of_the_table() -> None:
    run = backtest(market())
    lines = [(head, line) for head, line in written() if re.search(r"\d", line)]
    lines = [(head, line) for head, line in lines if not line.startswith("All readings of run")]
    seen = set()
    for heading, line in lines[1:]:  # the first line is the name of the idea
        seen.add(expected(heading, line))
        assert id_of(line, run) == expected(heading, line), line
    assert {*STARTS.values(), *UNDER.values()} <= seen


def test_a_new_part_or_a_new_sentence_without_a_card_gets_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is what makes the test above fail when somebody adds one and forgets its card."""
    run = backtest(market())
    parts = return_source.page_parts(read_rows()[0])
    new = "Return in the first hour of the sharpe: 12.5% a trade."
    monkeypatch.setattr(page, "page_parts", lambda row: [*parts, ("5. Hours", [new])])
    streaks = "Fees beside random trades: 3 of 4."
    monkeypatch.setattr(page, "streaks_line", lambda found: streaks)
    for line in ("5. Hours", streaks):
        assert str(explain(line, run)).startswith(NO_CARD), line


@pytest.mark.parametrize(
    ("start", "card"),
    [
        ("Track record needed: ", "track-record"),
        ("Best 5 days: ", "best-days"),
        ("Trade streaks: ", "trade-streaks"),
        ("1. The market's own move", "market-move"),
        ("Against holding this market: slope ", "market-move"),
        ("2. Calm and wild markets", "calm-wild"),
        ("Dates ", "earlier-recent"),
        ("calm ", "calm-wild"),
        ("wild ", "calm-wild"),
        ("3. When it changed", "when-changed"),
        ("2010 ", "years"),
        ("Run  Kind ", "record"),
        ("1    Backtest ", "record"),
    ],
)
def test_the_lines_that_had_a_wrong_card(start: str, card: str) -> None:
    run = backtest(market())
    line = line_of(start)
    assert id_of(line, run) == id_of(line) == id_of(" ".join(line.split()), run) == card


def test_the_shares_of_a_run_that_lost_belong_to_calm_and_wild_markets() -> None:
    run = backtest(market(-0.002))
    line = line_of("Shares: ")
    assert line == "Shares: no share, because the total is not a gain."
    assert id_of(line, run) == card_for(line).id == "calm-wild"
    said = str(explain(line_of("Track record needed: "), run))
    assert "not defined, because the Sharpe is not above 0" in said


def test_a_piece_of_a_wrapped_sentence_finds_the_card_of_its_line() -> None:
    run = backtest(market())
    assert id_of("were fitted on the whole period, so\nthis describes the past", run) == "calm-wild"
    assert id_of("The first and the last year can  be incomplete.", run) == "years"
    assert id_of("true Sharpe is above 0, at the Sharpe measured.", run) == "track-record"
    table = "\n".join(line for head, line in written() if head == "Every run")
    assert id_of(table.removeprefix("Every run\n"), run) == "record"


def test_a_line_of_an_older_run_is_found_when_its_number_is_given() -> None:
    first = backtest(market())
    line = line_of("calm ")
    second = backtest(market(0.002), HOLD)
    assert (id_of(line, first), explain(line, first).data["run"]) == ("calm-wild", first)
    # A row of the table "Every run" is a record, whichever of the runs is asked about.
    backtest(market(), EVERY_TEN)
    row = line_of("3    Backtest ")
    assert [id_of(row, run) for run in (first, second)] == ["record", None]


def test_words_that_the_owner_types_are_still_searched() -> None:
    run = backtest(market())
    for said, card in (
        ("how did it do in bad months", "capture"),
        ("what do the random dates mean", "random-dates"),
        ("trial", "deflated-sharpe"),
        ("winning streak", "trade-streaks"),
        ("beta", "market-move"),
    ):
        assert id_of(said, run) == id_of(said) == card


def test_a_new_card_shows_the_lines_of_its_part_of_the_page() -> None:
    run = backtest(market())
    page_lines = written()
    before = ledger_path().read_bytes()
    for heading, card in list(UNDER.items())[1:]:
        said = str(explain(card, run))
        part = [line for head, line in page_lines if head == heading and line != heading]
        shown = [line for line in part if not line.startswith("Best 5 days: ")]
        assert "\n".join(shown) in said
        assert ("Best 5 days: " in said) is False
    for start, card in (
        ("Track record needed: ", "track-record"),
        ("Trade streaks: ", "trade-streaks"),
        ("Best 5 days: ", "best-days"),
    ):
        (line,) = [line for _, line in page_lines if line.startswith(start)]
        said = str(explain(card))
        assert f"\n{line}\n" in said and f"Your own numbers, run {run}: " in said
    assert ledger_path().read_bytes() == before


def test_the_best_days_by_hand() -> None:
    """95 days of 0.001 and 5 of 0.02 make 0.195; the best five make 0.1 of it."""
    logs = np.full(100, 0.001)
    logs[10:60:10] = 0.02
    run = backtest(bars_of(np.expm1(logs)), HOLD, commission_pct=0)
    # The trade is made at the first open, so the account holds the market on every day.
    assert "\nBest 5 days: 51% of the total.\n" in str(explain("best days", run))


def test_the_streaks_by_hand() -> None:
    """10 trades, win and loss in turn, make 10 runs; chance gives 1 + 2 x 5 x 5 / 10 = 6."""
    moves = np.zeros(60)
    moves[5:55:5] = [0.02, -0.01] * 5
    script = 'trades = [{"entry_i": i, "exit_i": i + 2} for i in range(5, 55, 5)]'
    run = backtest(bars_of(moves), script, commission_pct=0)
    line = line_of("Trade streaks: ")
    assert line.startswith("Trade streaks: 10 runs of wins and losses, against 6.0 expected by ")
    assert f"\n{line}\n" in str(explain("trade streaks", run))


@pytest.mark.parametrize("card", ["track-record", "trade-streaks", "years", "best-days"])
def test_a_run_without_its_stored_result_says_why_it_has_no_figures(card: str, state: Path) -> None:
    run = backtest(market())
    (state / "results" / f"{read_rows()[0]['result_sha256']}.json.gz").unlink()
    text = str(explain(card, run))
    top, _, why = text.partition("\n\n")
    assert top.startswith(f"{card_for(card).title}\nAsks: ")
    assert "stored result is missing or damaged" in why and "\n" not in why
    # Without a number an older run that has figures is shown, and here there is none.
    assert "\n\n" not in str(explain(card))


def test_the_closing_lines_of_an_idea_with_only_failed_runs_are_no_rows_of_its_table() -> None:
    """There the table "Every run" is the last part above the two lines that close a page."""
    with pytest.raises(BacktestError):
        backtest(market(), 'raise ValueError("no such column")')
    run = len(read_rows())
    lines = [line for _, line in written()]
    ask, bars = lines[-2:]
    assert ask == "Ask the assistant: explain <any line of this page>."
    assert bars.startswith("Readings; no tested edge.")
    assert id_of(bars, run) == "bars"
    assert str(explain(ask, run)).startswith(NO_CARD)
    assert id_of(line_of("1    Backtest "), run) == "record"


def test_a_sentence_that_stands_in_every_part_leaves_a_doubt_and_gets_no_card() -> None:
    run = backtest(market(), "trades = []")
    assert [line for _, line in written()].count(return_source.FLAT) == 4
    assert str(explain(return_source.FLAT, run)).startswith(NO_CARD)


def test_the_lines_of_a_walk_forward_say_that_its_settings_are_the_best_ones() -> None:
    script = EVERY_TEN.replace("+ 5", '+ int(params.get("k", 5))')
    costs = {"commission_pct": 0.1}
    AlphaEngine().walkforward(script, market(), {"k": "4,5"}, folds=2, train=0.6, options=costs)
    said = str(explain("trade streaks"))
    assert "Trade streaks: " in said
    assert "These are its best settings, chosen on the same bars." in said
    assert id_of(line_of("Out-of-sample Sharpe 0"), 1) == "unseen-part"


OWN_NAME = "Gold in calm and wild months"
OWN_LINES = (
    OWN_NAME,
    "Claim: the Sharpe of calm days beats random dates",
    "Wrong if: the worst fall is deeper than the market's own move",
    "Why: a trend after costs, and $5 a trade",
    "Sharpe above 1 in the recent years",
)


def saved_page() -> list[tuple[str, str]]:
    """The page of a saved idea with a card, whose second run has a reason."""
    api = terminal()
    claim, wrong_if = (line.partition(": ")[2] for line in OWN_LINES[1:3])
    why = "\n".join(OWN_LINES[3:]).removeprefix("Why: ")
    idea_card(OWN_NAME, claim=claim, wrong_if=wrong_if, api=api)
    add_run(OWN_NAME, 2, reason="deflated Sharpe with fewer trials", api=api)
    assert "Open Workspace" in save_idea(OWN_NAME, run=1, why=why, api=api)
    pages = [page["id"] for page in api.get("/api/notebooks") if page["name"] == OWN_NAME]
    # A page stores the dollar sign in a form of its own, and the owner types the plain one.
    return [(head, line.replace("＄", "$")) for head, line in lines_of(api, pages)]


@pytest.mark.parametrize("run", [1, 2, None])
def test_each_line_of_the_page_of_a_saved_idea_finds_its_card_or_none(run: int | None) -> None:
    backtest(market())
    backtest(market())
    page = saved_page()
    lines = [line for _, line in page]
    assert set(OWN_LINES) <= set(lines)
    for line in OWN_LINES:
        assert str(explain(line, run)).startswith(NO_CARD), line
    head, second, first = [line for head, line in page if head == "Every run"][1:]
    assert head.endswith("Reason") and second.endswith("deflated Sharpe with fewer trials")
    count = "Runs of this script on this market: 2 (0 with an error)."
    assert count in lines
    for line in (head, second, first, f"{head}\n{second}\n{first}", count):
        assert id_of(line, run) == id_of(" ".join(line.split()), run) == "record", line


def test_every_figure_of_the_page_of_a_saved_idea_has_the_card_of_the_report_page() -> None:
    backtest(market())
    backtest(market())
    known = {"Saved run: ": "record", "Runs of this script on this market: ": "record"}
    for heading, line in saved_page():
        if (
            line in OWN_LINES
            or line.startswith("All readings of run")
            or not re.search(r"\d", line)
        ):
            continue
        card = next((card for start, card in known.items() if line.startswith(start)), None)
        assert id_of(line, 1) == (card or expected(heading, line)), line


def test_a_reason_for_a_run_of_another_script_is_no_reading() -> None:
    backtest(market())
    backtest(market(), HOLD)
    page = saved_page()
    line = "Run 2: deflated Sharpe with fewer trials"
    assert ("The idea", line) in page
    assert str(explain(line, 1)).startswith(NO_CARD)
    assert str(explain(line, 2)).startswith(NO_CARD)


def test_a_damaged_file_of_saved_ideas_does_not_stop_the_explaining(state: Path) -> None:
    run = backtest(market())
    (state / "saved-ideas.json").write_text("{")
    assert id_of("how did it do in bad months", run) == "capture"


def test_a_change_after_a_short_stretch_is_explained_with_its_line() -> None:
    long = np.tile([0.003, -0.002], 150)
    hold = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
    run = backtest(bars_of(np.r_[long, np.full(20, -0.02), long]), hold, commission_pct=0)
    change = line_of("The average return changed on ")
    assert change in str(explain(change, run))


def test_the_streaks_are_explained_with_the_line_of_the_page() -> None:
    # While one trade holds the whole account, the engine books the next two with nothing.
    run = backtest(market(), EVERY_TEN.replace("+ 5", "+ 25").replace("980", "970"))
    empty = line_of("Trades: ")
    assert re.fullmatch(r"Trades: 95, \d+ of them without a gain or a loss\.", empty)
    streaks = line_of("Trade streaks: ")
    assert streaks in str(explain("trade streaks", run))
