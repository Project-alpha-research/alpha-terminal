"""The lines of the shape pages, of the story and of the pictures find a card that fits, or none.

Each page is written through the terminal's own routes and read back. The expected cards stand in a
table here, written by hand, so a new sentence with a figure and without a card is noticed.
"""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.story import idea_story
from alpha_terminal.launcher import build_app
from alpha_terminal.learn import explain
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.reports.write import write_named_page
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.shapes import find_shape, mine_shapes
from alpha_terminal.shapes.find_report import _text_lines
from alpha_terminal.shapes.mine_report import page_blocks
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

NO_CARD = "No card fits these words. There is one for:"
FINDS, AFTER = "shape-finds", "after-finds"
GROUPS, APART = "shape-groups", "groups-apart"
DAYS = pd.date_range("2021-01-01", periods=900)
FROM, TO = f"{DAYS[500]:%F}", f"{DAYS[519]:%F}"
# The card of each sentence of the two pages, by a pattern for its beginning; None is no reading.
CARDS = {
    r"The shape of M00, ": None,  # the name of the page
    r"The shape of M00 from ": FINDS,
    r"Counted: \d+ separate stretch": FINDS,
    r"That level comes from the whole library": FINDS,
    r"\d+ other markets? had this shape": FINDS,
    r"Market, days, likeness, its own move": FINDS,
    r"M\d\d 20\d\d-\d\d-\d\d to 20\d\d-\d\d-\d\d \d\.\d\d ": FINDS,
    r"\d+ older finds? (is|are) not in this list": FINDS,
    r"Returns run from the next open": AFTER,
    r"After \d+ days: \d+ finds?, mean ": AFTER,
    r"  over by 20\d\d-": AFTER,
    r"Went up after \d+ days: ": AFTER,
    r"Any stretch has lookalikes": AFTER,
    r"UTC days; stock lists hold survivors only": "bars",
    r"Recorded as run \d+": "record",
    r"The orange band is ": None,
    r"The stretch you asked for|The finds, oldest first": None,
    r"Shapes in stocks: windows of ": None,  # the name of the page
    r"Shapes that repeat in stocks: ": GROUPS,
    r"Each part: matches, difference": GROUPS,
    r"A match counts from the first day": GROUPS,
    r"Group \| training \| unseen": GROUPS,
    r"\d+ (up|down|flat)[^|]*\| ": GROUPS,
    r"\d+ groups were made": GROUPS,
    r"Unseen part from ": GROUPS,
    r"The unseen range leaves out zero|No group": GROUPS,
    r"Groups? [\d, ]+ held in training only": GROUPS,
    r"The difference changed its sign": GROUPS,
    r"(training|unseen): ": GROUPS,
    r"How clearly the groups stand apart: ": APART,
    r"\d+ markets read, ": "bars",
    r"Commission \d": "costs",
    r"Group \d+: ": None,
}


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def fill() -> None:
    """A library of 12 made-up stocks with 900 days."""
    known = {}
    for number in range(12):
        steps = np.random.default_rng([11, number]).normal(0, 0.02, len(DAYS))
        close = 100 * np.exp(np.cumsum(steps))
        opened = np.r_[100.0, close[:-1]]
        prices = {
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
        frame = pd.DataFrame(prices, index=DAYS)
        known[Market(f"M{number:02}", "stock")] = CleanBars(frame, 0, {})
    after = date.fromisoformat(f"{DAYS[-1] + pd.Timedelta(days=1):%F}")
    refresh(TerminalApi(), list(known), Pacer(), today=after, known=known)


def page_of(api: TerminalApi, name: str) -> list[str]:
    """Each text of the one page whose name begins with `name`."""
    (listed,) = [page for page in api.get("/api/notebooks") if page["name"].startswith(name)]
    blocks = api.get(f"/api/notebooks/{listed['id']}")["blocks"]
    return [block["text"] for block in blocks if block.get("text")]


def id_of(api: TerminalApi, text: str, run: int | None = None) -> str | None:
    said = explain(text, run, api=api)
    assert ("card" in said.data) != str(said).startswith(NO_CARD)
    return said.data.get("card")


def check_each(api: TerminalApi, texts: list[str], run: int) -> set[str | None]:
    """Compare each line to the table, also as one copies it without its columns.

    A line that begins like no sentence of the table belongs to the sentence above it, and only
    after a line that is as long as the page makes them.
    """
    seen: set[str | None] = set()
    for text in texts:
        held, before = None, ""
        for line in text.split("\n"):
            fits = {card for start, card in CARDS.items() if re.match(start, line)}
            assert len(fits) == 1 or (not fits and 70 < len(before) <= 90), f"no card for: {line}"
            held = fits.pop() if fits else held
            before = line
            for copied in {line, " ".join(line.split())}:
                assert id_of(api, copied, run) == held, line
            seen.add(held)
    return seen


def test_each_line_of_the_page_of_a_shape_search_finds_its_card(api: TerminalApi) -> None:
    fill()
    find_shape("M00", FROM, TO, group="stocks", horizons=(3, 10), as_page=True, api=api)
    before = ledger_path().read_bytes()
    texts = page_of(api, "The shape of M00")
    assert check_each(api, texts, 1) == {FINDS, AFTER, "bars", "record", None}
    said = str(explain("Finds of a shape", api=api))
    assert "Your own numbers, run 1: " in said
    rows = next(text for text in texts if re.match(r"M\d\d 20", text))
    assert rows in said and "\nWent up after" not in said
    assert "\nWent up after 10 days: " in str(explain("What came after the finds", 1, api=api))
    assert ledger_path().read_bytes() == before


def test_each_line_of_the_page_of_mined_shapes_finds_its_card(api: TerminalApi) -> None:
    fill()
    mine_shapes(group="stocks", window=15, horizon=5, seed=3, as_page=True, api=api)
    before = ledger_path().read_bytes()
    texts = page_of(api, "Shapes in stocks")
    assert check_each(api, texts, 1) == {GROUPS, APART, "bars", "costs", "record", None}
    # Pieces that the line break of the page makes, and a sentence copied without its breaks.
    lines = texts[1].split("\n")
    at = next(place for place, line in enumerate(lines) if line.startswith("How clearly"))
    assert id_of(api, lines[at + 1], 1) == APART
    assert id_of(api, f"{lines[at]} {lines[at + 1]}", 1) == APART
    said = str(explain("How clearly the groups stand apart", api=api))
    assert "\nHow clearly the groups stand apart: 0." in said and "training" not in said
    assert ledger_path().read_bytes() == before


def part(matches: int, difference: float, low: float, high: float, blocks: int) -> dict:
    return {"matches": matches, "difference": difference, "range": (low, high), "blocks": blocks}


def mined_page(count: int = 1, recorded: str = "Recorded as run 1, counted as 1 try.") -> list:
    """The page of `count` groups, from typed data."""
    row = {
        "shape": "down, up, up, down",
        "group": 0,
        "training": part(40, 0.01, -0.005, 0.02, 12),
        "unseen": part(20, 0.002, -0.01, 0.01, 8),
    }
    data = {
        "rows": [{**row, "number": number} for number in range(1, count + 1)],
        "centers": np.array([[1.0, -1.0, 0.0, 1.0, -1.0]]),
        "silhouette": 0.27,
        "unseen_from": "2022-09-01",
        "markets": 12,
        "left_out": {},
        "one_part": {},
        "wide": False,
        "group": "stock",
        "window": 15,
        "horizon": 5,
        "bars_from": 1609459200,
        "bars_to": 1687132800,
        "commission_pct": 0.1,
        "commission_from": "default",
        "faults": {"jump": [], "gap": []},
        "notes": [],
        "page": "",
        "recorded": recorded,
    }
    return page_blocks(data, "Shapes in stocks: windows of 15 bars")


def shape_row(kind: str) -> int:
    row = {"kind": kind, "market": "LIBRARY|1d", "costs": {"on": True, "pct": 0.1}, "labels": []}
    return append_row(row)["run_index"]


def test_a_group_by_hand(api: TerminalApi) -> None:
    shape_row("mine_shapes")
    write_named_page("mine-shapes|stock|15|5", "Shapes", mined_page(), api)
    line = "training: 40 +1.00% (-0.50% to +2.00%) 12"
    said = str(explain(line, 1, api=api))
    assert said.startswith("Groups of shapes\nAsks: ") and f"\n{line}\n" in said


def test_with_many_groups_the_text_stays_short_and_holds_the_line_asked_about(
    api: TerminalApi,
) -> None:
    shape_row("mine_shapes")
    write_named_page("mine-shapes|stock|15|5", "Shapes", mined_page(20), api)
    line = "unseen: 20 +0.20% (-1.00% to +1.00%) 8"
    said = str(explain(line, 1, api=api))
    assert len(said) < 3000 and f"\n{line}\n" in said
    assert re.search(r"\n\d+ more lines of this part stand on the page\.$", said)


def test_the_run_of_a_page_is_the_one_it_was_recorded_as(api: TerminalApi) -> None:
    """The sentence on a repeat names the earlier run too, and the page breaks its lines."""
    for _ in range(2):
        shape_row("mine_shapes")
    again = (
        "The same test was made before: run 1 on 2026-12-01, on bars to 2023-06-19. "
        "The same look as run 1, so no new try (run 2)."
    )
    write_named_page("mine-shapes|stock|15|5", "Shapes", mined_page(recorded=again), api)
    line = "training: 40 +1.00% (-0.50% to +2.00%) 12"
    assert id_of(api, line, 2) == GROUPS and id_of(api, line, 1) is None
    assert id_of(api, again, 2) == "record"
    pieces = page_of(api, "Shapes")[1].split("\n")[-2:]
    assert " ".join(pieces) == again
    assert [id_of(api, piece, 2) for piece in pieces] == ["record", "record"]


def found_page(run: int, symbol: str, mean: float) -> list[dict]:
    """The page of two finds, +3% and -1% after 5 days when `mean` is 0.01, from typed data."""
    none = {"n": 0, "difference": None, "range": None, "blocks": 0}
    whole = {"n": 2, "difference": mean, "range": None, "blocks": 2}
    row = {"n": 2, "not_over": 0, "mean": mean, "up": 1, "usual_up": 0.5, "open_then": 0}
    find = {"symbol": "ABC", "from": 1609459200, "to": 1611100800, "likeness": 0.95, "move": 0.1}
    data = {
        "symbol": symbol,
        "from": "2022-01-01",
        "to": "2022-01-20",
        "count": 20,
        "move": 0.05,
        "searched": 5000,
        "markets": 12,
        "group": "stock",
        "left_out": {},
        "said": [],
        "finds": [{**find, "after": {5: mean + 0.02}}, {**find, "after": {5: mean - 0.02}}],
        "level": 0.9,
        "same_days": 1,
        "commission_pct": 0.1,
        "commission_from": "default",
        "rows": {5: {**row, "whole": whole, "known": none, "later": none}},
        "last_day": "2023-06-19",
        "notes": ["A new sentence with 3 bars."],
        "page": "",
        "recorded": f"Recorded as run {run}, counted as 1 try.",
    }
    return layout([Line(f"The shape of {symbol}", 28, bold=True), *_text_lines(data)])[0]


def test_two_finds_by_hand(api: TerminalApi) -> None:
    run = shape_row("find_shape")
    write_named_page("find-shape|ABC|a|b|stock", "Finds", found_page(run, "ABC", 0.01), api)
    texts = "\n".join(page_of(api, "Finds"))
    lines = [line for line in texts.split("\n") if line.startswith(("After 5 days", "Went up"))]
    assert lines[0].startswith("After 5 days: 2 finds, mean +1.00%")
    assert lines[1].startswith("Went up after 5 days: 1 of 2.")
    assert [id_of(api, line, run) for line in lines] == [AFTER, AFTER]
    # It is what makes the test of the table above fail when somebody adds one.
    assert id_of(api, "A new sentence with 3 bars.", run) is None


def test_the_figures_are_those_of_the_run_that_is_asked_about(api: TerminalApi) -> None:
    for symbol, mean in (("ABC", 0.01), ("XYZ", 0.04)):
        run = shape_row("find_shape")
        blocks = found_page(run, symbol, mean)
        write_named_page(f"find-shape|{symbol}|a|b|stock", f"Finds {symbol}", blocks, api)
    line = "Went up after 5 days: 1 of 2. All dates of these markets: 50%."
    said = str(explain(line, 2, api=api))
    assert "mean +4.00%" in said and "+1.00%" not in said
    title = "What came after the finds"
    assert "mean +4.00%" in str(explain(title, api=api))
    assert "mean +1.00%" in str(explain(title, 1, api=api))


SCRIPT = (
    "# Sharpe of the fast days, 5 trades\n"
    'trades = [{"entry_i": i, "exit_i": i + 2} for i in range(20, len(df) - 10, 3)]'
)


@pytest.fixture
def backtest(api: TerminalApi, walk400: pd.DataFrame) -> None:
    AlphaEngine().run(SCRIPT, walk400, "CEDAR", "1d", {"commission_pct": 0.1})
    assert "Open Workspace" in save_idea("Cedar", run=1, why="A slow market.", api=api)
    assert "Open Workspace" in idea_story("Cedar", api=api)
    assert "Open Workspace" in str(show_result(1, api=api))


STORY = {
    "Story: Cedar": None,
    "Why it was saved: A slow market.": None,
    "The script's own words:": None,
    "# Sharpe of the fast days, 5 trades": None,
    "Days already seen": None,
    "Other explanations": None,
    "The opposite direction: not looked at.": None,
    "The script of run 1": None,
    "Reason: no reason recorded.": None,
    "CEDAR 1d: 400 bars from ": "bars",
    "Step 1: run 1, ": "record",
    "Newest finished run with figures: run 1, ": "record",
    "Run 1: commission 0.10% a side.": "costs",
    "Holding the market (run 1) made ": "holding",
    "Random dates (run 1): ": "random-dates",
    "Costs: run 1 ": "costs",
    "Split reading ": "earlier-recent",
    "Bars are UTC days; ": "bars",
    "Deflated Sharpe ": "deflated-sharpe",
}


def test_the_lines_of_a_story_find_their_card_or_none(
    api: TerminalApi, backtest: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = ledger_path().read_bytes()
    lines = [line for text in page_of(api, "Story: Cedar") for line in text.split("\n")]
    for start, card in STORY.items():
        line = next(line for line in lines if line.startswith(start))
        assert id_of(api, line, 1) == card, line

    def searched(text: str) -> None:
        raise AssertionError(f"a line of the page went to the word search: {text}")

    monkeypatch.setattr("alpha_terminal.learn.explained.card_for", searched)
    for line in filter(None, lines):
        explain(line, 1, api=api)
    assert ledger_path().read_bytes() == before


def test_the_headings_of_the_pictures_find_their_card_or_none(
    api: TerminalApi, backtest: None
) -> None:
    lines = [line for text in page_of(api, "Pictures of run 1") for line in text.split("\n")]
    for heading, card in {
        "Worst point against best point": None,
        "Every entry on the price": None,
        "Months and years": "years",
        "Account beside holding": "holding",
        "Falls from the last peak": "worst-fall",
        "Sharpe of the last 126 bars": "sharpe",
    }.items():
        assert heading in lines
        assert id_of(api, heading, 1) == card, heading


def test_the_words_of_the_owner_find_the_card_of_before(api: TerminalApi, backtest: None) -> None:
    before = ledger_path().read_bytes()
    for run in (1, None):
        assert id_of(api, "random dates", run) == "random-dates"
        assert id_of(api, "how many tries", run) == "deflated-sharpe"
        assert id_of(api, "best 5 days", run) == "best-days"
        assert id_of(api, "what came after", run) == "setup-returns"
        assert id_of(api, "unseen", run) == "unseen-part"
        assert id_of(api, "the finds came", run) == "setup-matches"
    assert ledger_path().read_bytes() == before


def test_without_the_terminal_or_the_page_the_beginning_of_the_line_decides(
    api: TerminalApi,
) -> None:
    for _ in range(2):
        shape_row("find_shape")
    write_named_page("find-shape|ABC|a|b|stock", "Finds", found_page(2, "ABC", 0.01), api)
    line = "Went up after 10 days: 15 of 30."
    said = str(explain(line, 2))  # nothing answers at the address of the tests
    assert said.startswith("What came after the finds\n")
    assert "\nThe page of run 2 cannot be read" in said
    (page,) = api.get("/api/notebooks")
    api._send("DELETE", f"/api/notebooks/{page['id']}")
    assert id_of(api, line, 2) == AFTER
    assert id_of(api, "15 of 30", 2) is None
    assert len(read_rows()) == 2
