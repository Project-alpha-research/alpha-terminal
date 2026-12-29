"""The lines of the page of a setup and of the pictures of a run find a card that fits, or none.

Each page is written through the terminal's own routes and read back. The expected cards stand in a
table here, written by hand, so a new sentence with a figure and without a card is noticed.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.learn import card_for, explain
from alpha_terminal.reports.setup_page import NO_TABLE
from alpha_terminal.setup_lab import load_bars, setup_lab, show_setup
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.providers import userdata

pytestmark = pytest.mark.usefixtures("state")

NO_CARD = "No card fits these words. There is one for:"
MATCHES, RETURNS = "setup-matches", "setup-returns"
RULE_TEXT = """def rule(df):
    # Sharpe 2 is no figure of this page
    return df.close > df.close.rolling(10).max().shift(1)"""
# The card of each line with a figure, by a pattern for its beginning; None is a line that is no
# reading: a heading or the legend of the charts, the name, and what the owner wrote.
CARDS = {
    r"Setup Lab: ": "bars",
    r"Data: My Data file ": "bars",
    r"\d+ one-day moves? ": "bars",
    r"\d+ gaps? over ": "bars",
    r"Entry: next bar's open\. Costs: ": "costs",
    r"The option commission_pct was ": "costs",
    r"Matches: \d+ bars met the rule": MATCHES,
    r"\d+ match(es are| is) too recent for ": MATCHES,
    r"After \d+ bars?: matches overlap": MATCHES,
    r"\d+  +\d+  +([+-]|none)": RETURNS,
    r"Bars held  Matches  ": RETURNS,
    r"After \d+ bars?: \d+ matches are too few for a range": RETURNS,
    r"\d+ bars?  +([+-]\d|none)\S* +\(": "earlier-recent",
    r"After \d+ bars?: cannot be told apart from random dates": "random-dates",
    r"After \d+ bars?: one match says nothing about random dates": "random-dates",
    r"Share of the days in the market: ": "random-dates",
    r"Random dates: ": "random-dates",
    r"Each horizon counted as one try \(run \d+\)\. Random dates: ": "random-dates",
    r"The same test was made before: .* Random dates: ": "random-dates",
    r"A test with the same matches and settings was made before: .* Random dates: ": "random-dates",
    r"After \d+ bars?: lost money(,| after)": "profit",
    r"Look-ahead (suspected at bar|check: )": "look-ahead",
    r"Saved run: ": "record",
    r"Each chart: 40 bars before": None,
    r"Matches drawn: ": None,
    r"The (newest|3 best|3 worst) .*newest first|The 3 (best|worst) ": None,
    r"The rule text was sent when the idea was saved": None,
    r"    (# Sharpe 2|return df\.close)": None,
    r"Why: ": None,
}


def rule(df: pd.DataFrame) -> pd.Series:
    return df.close > df.close.rolling(10).max().shift(1)


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def made_up(count: int = 1500, seed: int = 4) -> pd.DataFrame:
    close = 50 * np.cumprod(1 + np.random.default_rng(seed).normal(0, 0.01, count))
    opened = np.r_[50.0, close[:-1]]
    return pd.DataFrame(
        {
            "time": pd.date_range("2019-01-01", periods=count).strftime("%Y-%m-%d"),
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
    )


def own_file(api: TerminalApi, frame: pd.DataFrame) -> pd.DataFrame:
    userdata.import_csv("RIVER", frame.to_csv(index=False))
    return load_bars("RIVER", my_data=True, api=api, now=datetime(2026, 12, 7, 12, tzinfo=UTC))


def page_of(api: TerminalApi, name: str) -> list[str]:
    """The lines of the one page whose name begins with `name`, without the name on top of it."""
    (listed,) = [page for page in api.get("/api/notebooks") if page["name"].startswith(name)]
    blocks = api.get(f"/api/notebooks/{listed['id']}")["blocks"]
    lines = [line for block in blocks for line in block.get("text", "").split("\n")]
    return [line for line in lines if line != name]


def id_of(text: str, run: int | None = None) -> str | None:
    said = explain(text, run)
    assert ("card" in said.data) != str(said).startswith(NO_CARD)
    return said.data.get("card")


def check_each(lines: list[str], run: int) -> set[str | None]:
    """Compare each line with a figure to the table, also as one copies it without its columns."""
    seen = set()
    for line in lines:
        if not re.search(r"\d", line):
            continue
        fits = {card for start, card in CARDS.items() if re.match(start, line)}
        assert len(fits) == 1, f"the table has no single card for: {line}"
        assert {id_of(line, run), id_of(" ".join(line.split()), run)} == fits, line
        seen |= fits
    return seen


ALL = {
    "bars", "costs", MATCHES, RETURNS, "earlier-recent", "random-dates", "profit", None,
}  # fmt: skip


def test_each_line_with_a_figure_of_the_two_pages_of_a_setup_finds_its_card(api) -> None:
    show_setup(own_file(api, made_up()), rule, symbol="RIVER", name="ten", warmup=11, api=api)
    assert check_each(page_of(api, "Setup: ten on RIVER"), 1) == ALL
    said = save_idea("Highs", run=1, code=RULE_TEXT, why="Sharpe 3 in 2020", api=api)
    assert "Open Workspace" in said
    assert check_each(page_of(api, "Highs"), 1) == ALL | {"record"}
    assert id_of("Highs", 1) is None


def test_the_rarer_sentences_of_a_setup_have_their_cards_too(api) -> None:
    def reads_ahead(df: pd.DataFrame) -> pd.Series:
        return df.close.shift(-1) > df.close * 1.01

    def often(df: pd.DataFrame) -> pd.Series:
        return pd.Series(df.index % 5 == 0)

    frame = made_up(300)
    frame.loc[200:, ["open", "high", "low", "close"]] *= 3  # a jump
    bars = own_file(api, frame.drop(index=range(100, 140)))  # and a hole
    one = pd.Series(bars.index == 100)
    late = pd.Series(bars.index.isin([50, 65, 100, 258]))
    rules = {
        "ahead": reads_ahead,
        "often": often,
        "one": lambda df: one[: len(df)],
        "late": lambda df: late[: len(df)],
    }
    lines = []
    for run, (name, each) in enumerate(rules.items(), start=1):
        show_setup(bars, each, symbol="RIVER", name=name, commission_pct=-1, api=api)
        page = page_of(api, f"Setup: {name} on RIVER")
        check_each(page, run)
        lines += page
    whole = "\n".join(lines)
    for said in (
        "Look-ahead suspected at bar",
        "Share of the days in the market",
        "one match says nothing",
        "are too few for a range",
        "too recent for",
        "matches overlap",
        "one-day move",
        "gap over",
        "The option commission_pct was",
    ):
        assert said in whole, said


def test_the_same_look_again_says_so_on_its_page_and_keeps_its_card(api) -> None:
    bars = own_file(api, made_up())
    for name in ("one", "two"):
        show_setup(bars, rule, symbol="RIVER", name=name, warmup=11, api=api)
    page = page_of(api, "Setup: two on RIVER")
    check_each(page, 2)
    (line,) = [x for x in page if x.startswith("The same test was made before: run 1 on ")]
    piece = line.partition("The same look as run 1, so ")[2]
    assert piece.startswith("no new try (run 2). Random dates: ")
    assert id_of(piece, 2) == "random-dates"
    # A page that was written before the sentence named the earlier run keeps its words.
    older = "The same look was made before, so it adds no try (run 2). " + piece.partition("). ")[2]
    assert id_of(older, 2) == "random-dates"


def test_the_same_matches_on_newer_bars_say_so_and_keep_their_card(api) -> None:
    bars = own_file(api, made_up())
    for name, days in (("one", bars.iloc[:-1]), ("two", bars)):
        show_setup(days, rule, symbol="RIVER", name=name, warmup=11, api=api)
    page = page_of(api, "Setup: two on RIVER")
    check_each(page, 2)
    start = "A test with the same matches and settings was made before: run 1 on "
    (line,) = [x for x in page if x.startswith(start)]
    assert "Each horizon counted as one try (run 2). Random dates: " in line


def test_the_lines_that_had_a_wrong_card(api) -> None:
    show_setup(own_file(api, made_up()), rule, symbol="RIVER", name="ten", warmup=11, api=api)
    lines = page_of(api, "Setup: ten on RIVER")
    starts = {
        r"After \d+ bars?: cannot be told apart from random dates": "random-dates",
        r"After \d+ bars?: lost money after costs": "profit",
        r"Matches: ": MATCHES,
        r"5  +\d": RETURNS,
        r"1  +\d": RETURNS,
        r"3  +\d": RETURNS,
        r"3 bars  ": "earlier-recent",
        r"Setup Lab: ": "bars",
    }
    for start, card in starts.items():
        line = next(line for line in lines if re.match(start, line))
        assert id_of(line, 1) == card, line


def test_a_new_sentence_on_the_page_gets_no_card(api, monkeypatch: pytest.MonkeyPatch) -> None:
    """It is what makes the test of the table above fail when somebody adds one."""
    setup_lab(own_file(api, made_up()), rule, symbol="RIVER", warmup=11)
    row = read_rows()[0]
    new = "The bars of the best random dates lost 5% after costs."
    row["readings"]["notes"].append(new)
    ledger_path().unlink()
    append_row({key: value for key, value in row.items() if key != "run_index"})
    assert id_of(new, 1) is None


def flat() -> pd.DataFrame:
    """60 days at 100."""
    same = dict.fromkeys(("open", "high", "low", "close"), 100.0)
    ts = 1577836800 + np.arange(60) * 86400
    return pd.DataFrame({"ts": ts, **same, "volume": 1000.0})


def test_two_matches_by_hand() -> None:
    """In and out at 100 with 0.1% a side is -0.20%."""
    at = pd.Series(flat().index.isin([20, 40]))
    setup_lab(flat(), lambda df: at[: len(df)], symbol="SPY", commission_pct=0.1)
    before = ledger_path().read_bytes()
    said = str(explain("Matches of a setup", 1))
    assert "\nMatches: 2 bars met the rule; 2 separate matches (a bar within 10 bars" in said
    assert said.startswith("Matches of a setup\nAsks: ")
    table = str(explain(card_for(RETURNS).title, 1)).split("\n")
    head = next(place for place, line in enumerate(table) if line.startswith("Bars held  Matches"))
    assert [line.split()[0] for line in table[head + 1 : head + 6]] == ["1", "3", "5", "10", "20"]
    assert table[head + 1].split()[:4] == ["1", "2", "-0.20%", "-0.20%"]
    assert "This call needs a plain backtest." not in "\n".join(table)
    assert ledger_path().read_bytes() == before


def test_without_a_number_the_new_cards_show_the_newest_setup(walk400: pd.DataFrame) -> None:
    at = pd.Series(flat().index.isin([20, 40]))
    setup_lab(flat(), lambda df: at[: len(df)], symbol="SPY")
    AlphaEngine().run('trades = [{"entry_i": 3, "exit_i": 9}]', walk400, "TEST", "1d", {})
    for card in (MATCHES, RETURNS):
        assert "Your own numbers, run 1: Setup Lab, SPY 1d" in str(explain(card))
        assert str(explain(card, 2)).endswith("\nRun 2 has no figure for this.")


def test_a_setup_without_its_table_says_so_and_raises_nothing(state: Path) -> None:
    costs = {"on": True, "pct": 0.1}
    append_row({"kind": "setup_lab", "market": "SPY|1d", "costs": costs, "labels": []})
    for text in ("5   43   -0.58%  -0.56%", "After 5 bars: cannot be told apart"):
        assert id_of(text, 1) is None
    for card in (MATCHES, RETURNS):
        assert str(explain(card, 1)).endswith(f"\n{NO_TABLE}")
        assert "\n\n" not in str(explain(card))
    assert str(explain(NO_TABLE, 1)).startswith(NO_CARD)


def test_the_known_falls_of_the_pictures_belong_to_holding(shown_run) -> None:
    days = 1400
    close = 100 * np.cumprod(1 + np.random.default_rng(3).normal(0.0004, 0.012, days))
    ts = int(pd.Timestamp("2019-06-01").timestamp()) + np.arange(days) * 86400
    same = dict.fromkeys(("open", "high", "low", "close"), close)
    frame = pd.DataFrame({"ts": ts, **same, "volume": 1000.0})
    script = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, len(df) - 10, 7)]'
    AlphaEngine().run(script, frame, "SPY", "1d", {})
    texts = shown_run(1).texts
    (table,) = [text for text in texts if text.startswith("Known market fall")]
    lines = table.split("\n")
    assert [line.partition("  ")[0] for line in lines[1:]] == ["Early 2020", "2022 fall"]
    for line in (*lines, table):
        assert id_of(line, 1) == id_of(" ".join(line.split()), 1) == id_of(line) == "holding", line
    assert "Sharpe of the last 126 bars" in texts
    assert id_of("Sharpe of the last 126 bars", 1) == "sharpe"
    legends = [
        text
        for text in texts
        if text.startswith(("Holding buys", "Percent of the account", "Each small", "In percent"))
    ]
    assert len(legends) == 4
    for text in legends:
        assert id_of(text, 1) is None, text


def test_a_text_with_a_figure_is_never_guessed() -> None:
    assert str(explain("a line 12 that stands nowhere 3.4%")).startswith(NO_CARD)
    assert card_for("the bars that met 5 of them") is None
    assert id_of("random dates") == "random-dates"
    assert id_of("how many tries") == "deflated-sharpe"
    assert id_of("best 5 days") == "best-days"


def test_the_prompt_asks_for_the_number_of_the_run() -> None:
    (prompt,) = [tool.prompt for tool in load_tools() if tool.id == "explain"]
    assert "the number of the run that the page names: explain(text, run=N)" in prompt
