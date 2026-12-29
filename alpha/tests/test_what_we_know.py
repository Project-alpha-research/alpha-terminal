"""A new chat finds the earlier research on a market: the runs, the ideas, the notes, the next step.

Every record is made up and lies in a temporary state folder. The fresh start runs in a Python
process of its own, as a new chat does.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.engine.ledger import append_row, ledger_path
from alpha_terminal.engine.run_store import store_script
from alpha_terminal.follow.book import journal
from alpha_terminal.follow.start import unfollow
from alpha_terminal.ideas.card import add_run, idea_card
from alpha_terminal.ideas.know import market_parts_of, what_do_we_know
from alpha_terminal.ideas.know_parts import figure
from alpha_terminal.ideas.memory import note_lesson, queue
from alpha_terminal.ideas.records import notes_path
from alpha_terminal.ideas.saved import load_ideas, save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

YESTERDAY = (datetime.now(UTC) - timedelta(days=1)).date().isoformat()
STUDY = """id = "{id}"
question = "Does made-up gold rise in January?"
result = "Not in this made-up study."
dates = "2001 to 2002"
markets = "A made-up gold market"
tried = ["Three made-up exits."]
limits = ["Only a few cases."]
topics = ["{topic}"]
where = "/made/up"
"""


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def run(symbol: str = "GLD", script: str = "ab12cd34ee", sharpe: float = 0.42, **more) -> int:
    """One made-up backtest in the ledger."""
    row = {
        "source": "engine",
        "kind": "run",
        "engine_version": ENGINE_VERSION,
        "script_hash": script,
        "script_sha256": store_script("trades = []"),
        "market": f"{symbol}|1d",
        "look_key": f"{symbol}{script}{sharpe}",
        "bars_from": 1451865600,
        "bars_to": 1796774400,
        "costs": {"on": True, "pct": 0.1},
        "variants": 1,
        "variant_sharpes": [0.01],
        "readings": {"sharpeRatio": sharpe, "totalTrades": 14},
        "labels": [],
        "error": None,
    }
    return append_row({**row, **more})["run_index"]


def setup_run(bars: pd.DataFrame) -> dict:
    """One real Setup Lab run on made-up bars; the figures of its horizons."""
    done = setup_lab(bars, lambda df: df.index % 25 == 3, symbol="GLD", horizons=(1, 5, 10))
    return done.data["horizons"]


def study(state: Path, name: str = "gold-january", topic: str = "gold") -> None:
    folder = state / "shelf" / "studies"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.toml").write_text(STUDY.format(id=name, topic=topic))


def in_a_new_process(text: str) -> str:
    code = "import sys; from alpha_terminal.ideas.know import what_do_we_know as w; "
    done = subprocess.run(
        [sys.executable, "-c", code + "print(w(sys.argv[1]))", text],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_a_setup_that_is_true_often_is_told_by_its_trades() -> None:
    readings = {"horizons": {"5": {"mean": 0.01, "n": 79}}, "matches": 3}
    row = {"readings": readings | {"counted": "trades"}, "costs": {"pct": 0}}
    said = "mean +1.00% over 5 bars, 79 trades that do not overlap, not after costs"
    assert figure(row) == said
    old = figure(row | {"readings": readings})
    assert old == "mean +1.00% over 5 bars, 3 matches, not after costs"


# --- the fresh start -----------------------------------------------------------------------------


def test_a_new_chat_finds_the_gold_research(state: Path, api: TerminalApi) -> None:
    run(sharpe=0.31)
    run("SPY", script="ffff000011", sharpe=1.77)
    run(sharpe=0.35)
    run(readings={}, labels=["error"], error="the script did not finish")
    newest = run(sharpe=0.42)
    run("SPY", script="ffff000011", sharpe=1.88)
    save_idea("Turn of the month", run=newest, api=api)
    idea_card("Gold in January", claim="Gold rises in January")
    note_lesson("Costs eat the gain", runs=[newest])
    append_row({"kind": "run", "market": "GLD|1d", "engine_version": ENGINE_VERSION - 1})
    note_lesson("Fridays are quiet", runs=[7])
    queue("Gold breakouts", "set aside", "too few trades", "GLD")
    queue("Silver beside gold", "waiting for data", "needs bars before 2016", until=YESTERDAY)
    study(state)
    before = ledger_path().read_bytes()

    text = in_a_new_process("gold")

    assert text.split("\n")[0] == "Gold: GLD, XAU/USD, GOLD and every note that says gold."
    assert "Last run: run 7," in text
    assert "Turn of the month: 4 runs" in text and "1 with an error" in text
    assert "newest result run 5: Sharpe 0.42 a year, 0.10% a side" in text
    assert "bars 2016-01-04 to 2026-12-09" in text
    assert "Tries on GLD 1d: 3." in text
    assert "Does made-up gold rise in January? Result: Not in this made-up study." in text
    assert "Dates: 2001 to 2002 Limits: Only a few cases." in text
    assert "made outside this program and are not in the count of tries" in text
    assert "Costs eat the gain" in text and "State: holds as noted" in text
    assert (
        "Fridays are quiet" in text
        and f"State: old: run 7 used engine {ENGINE_VERSION - 1}" in text
    )
    assert "Gold breakouts | set aside | GLD | too few trades" in text
    assert "Silver beside gold | waiting for data" in text
    assert text.split("\n")[-1] == (
        f'Next step: "Silver beside gold" is due since {YESTERDAY} (waiting for data: needs bars '
        "before 2016)."
    )
    assert "SPY" not in text and "1.77" not in text and "1.88" not in text
    assert "run 2" not in text and "run 6" not in text
    assert len(text) < 3000
    assert ledger_path().read_bytes() == before
    assert not [word for word in FORBIDDEN_WORDS if f" {word}" in text.casefold()]


# --- from words to markets -----------------------------------------------------------------------


def test_three_names_of_one_market_give_one_answer() -> None:
    run("BTC/USD")
    run("SPY")
    first = what_do_we_know("BTC")
    assert first.startswith("Bitcoin: BTC/USD and every note that says bitcoin.\nLast run: run 1")
    assert [what_do_we_know(text) for text in ("btc/usd", "bitcoin", " Bitcoin ")] == [first] * 3


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("gld", "GLD: every run on it, and every note that says gold or GLD."),
        ("carry on with the gold research", "Gold: GLD, XAU/USD, GOLD and"),
        ("small companies", "Small companies: IWM and every note that says small companies."),
        ("s&p", "S&P: SPY and every note that says S&P."),
        ("nvda", "NVDA: every run on it, and every note that says NVDA."),
        ("what did we do on NVDA", "NVDA: every run on it"),
        ("carry on with the gld research", "GLD: every run on it"),
        ("what did we do on nvda?", "NVDA: every run on it"),
    ],
)
def test_the_first_line_states_the_reading(text: str, start: str) -> None:
    for symbol in ("GLD", "IWM", "SPY", "NVDA"):
        run(symbol)
    assert what_do_we_know(text).startswith(start)


def test_a_word_of_a_note_leads_to_its_markets() -> None:
    run("SPY")
    run("TLT")
    note_lesson("Breakouts fade after a quiet week", runs=[1])
    queue("Quiet breakouts", "watch", "why")
    text = what_do_we_know("breakouts")
    assert text.startswith('"breakouts" stands in the notes on SPY. Shown: SPY and every note')
    assert "Last run: run 1" in text and "Breakouts fade" in text and "run 2" not in text


def test_a_word_that_matches_nothing_names_the_markets_with_research() -> None:
    run("SPY")
    run("GLD")
    run("LIBRARY", kind="setup_scan")
    said = 'Nothing on record is about "platinum". Markets with research: GLD, SPY.'
    assert what_do_we_know("platinum") == said
    assert what_do_we_know("oil") == said.replace("platinum", "oil")
    run("ON")
    assert what_do_we_know("what is on platinum").startswith("Nothing on record")


def test_a_note_comes_before_a_symbol_in_small_letters() -> None:
    run("ALL")
    run("SPY")
    note_lesson("Sell all at the close", market="SPY")
    assert what_do_we_know("all").startswith("ALL: every run on it")
    assert what_do_we_know("sell all at the close").startswith('"sell all at the close" stands in')
    assert "Last run: run 2" in what_do_we_know("sell all at the close")


def test_a_test_of_many_markets_is_no_market_and_is_not_hidden() -> None:
    run("LIBRARY", kind="setup_scan")
    line = "Tests of many markets at once: 1, the newest is run 1 on "
    text = what_do_we_know()
    assert text.startswith(line) and "No research" not in text
    assert what_do_we_know("platinum").startswith(line)
    run("SPY")
    note_lesson("Quiet days are common", runs=[1])
    run("PANEL:stock", kind="panel")
    lines = what_do_we_know().split("\n")
    assert lines[1].startswith("- SPY: 1 run") and lines[2].startswith(
        "Tests of many markets at once: 2, the newest is run 3 on "
    )
    assert len(lines) == 6


def test_a_short_symbol_is_not_looked_for_in_the_notes() -> None:
    run("A")
    note_lesson("A stop is too tight", market="SPY")
    assert "stop" not in what_do_we_know("a")
    run("ALL")
    note_lesson("Sell all at the close", market="SPY")
    assert "Sell all" not in what_do_we_know("ALL")


def test_without_a_text_each_market_is_one_line(state: Path) -> None:
    run("GLD")
    run("GLD", readings={}, labels=["error"], error="x")
    run("BTC/USD")
    note_lesson("Quiet", market="SPY")
    lines = what_do_we_know().split("\n")
    day = f"{datetime.now(UTC):%Y-%m-%d}"
    assert lines == [
        "Markets with research, the newest run first:",
        f"- BTC/USD: 1 run, the newest is run 3 on {day}, tries: 1",
        f"- GLD: 2 runs (1 with an error), the newest is run 2 on {day}, tries: 1",
        "- SPY: no run, notes only",
        "Next step: none is noted.",
        "Print queue() from alpha_terminal.ideas.memory for the whole list.",
        'For one market, ask what_do_we_know("BTC/USD").',
    ]


def test_many_markets_without_a_text_stay_short_and_the_oldest_go_first(state: Path) -> None:
    symbols = [f"MARKET{number}" for number in range(45)]
    for symbol in symbols:
        run(symbol)
    hunt(*symbols)
    run("LIBRARY", kind="setup_scan")
    note_lesson("Costs eat the gain", runs=[1])
    with notes_path("lessons").open("ab") as fh:
        fh.write(b"{cut sh\n")
    text = what_do_we_know()
    assert len(text) < 3000
    shown = re.findall(r"^- (MARKET\d+): 1 run, .*tries: 301 ", text, re.MULTILINE)
    assert len(shown) >= 20
    assert shown == symbols[::-1][: len(shown)]  # the newest stay
    assert f"\n{45 - len(shown)} more markets are not shown.\n" in text
    assert "\nTests of many markets at once: " in text
    assert "1 line of the lessons cannot be read." in text
    assert text.endswith('For one market, ask what_do_we_know("MARKET44").')


def test_without_a_text_what_waits_and_the_next_step_are_named() -> None:
    queue("Turn of the month", "set aside", "too few matches")
    queue("Gold in autumn", "waiting for data", "one more season", "GLD")
    queue("Quiet Fridays", "investigate", "it held in both parts")
    lines = what_do_we_know().split("\n")
    today = f"{datetime.now(UTC):%Y-%m-%d}"
    at = lines.index("Set aside or waiting for data:")
    assert lines[at + 1 : at + 5] == [
        f"  Gold in autumn | waiting for data | GLD | one more season | {today}",
        f"  Turn of the month | set aside | too few matches | {today}",
        'Next step: Look into "Quiet Fridays": it held in both parts.',
        "Print queue() from alpha_terminal.ideas.memory for the whole list.",
    ]
    queue("Late", "revisit", "earnings are over", until=YESTERDAY)
    assert 'Next step: "Late" is due since' in what_do_we_know()


def test_an_idea_that_waits_is_named_when_no_market_has_research() -> None:
    queue("Turn of the month", "set aside", "too few matches")
    text = what_do_we_know()
    assert "\n  Turn of the month | set aside | too few matches | " in text
    assert "\nNext step: none is noted.\n" in text


def test_five_ideas_that_wait_are_shown_and_the_market_lines_give_way() -> None:
    for number in range(45):
        run(f"MARKET{number}")
    for number in range(7):
        queue(f"Idea {number}", "set aside", "a long reason " * 40)
    text = what_do_we_know()
    assert re.findall(r"^  (Idea \d) \|", text, re.MULTILINE) == [
        f"Idea {n}" for n in range(6, 1, -1)
    ]
    assert "\n2 more are not shown.\n" in text and "more markets are not shown." in text
    assert len(text) < 3000


# --- the parts -----------------------------------------------------------------------------------


def test_nothing_at_all_is_one_sentence() -> None:
    assert what_do_we_know("gold") == what_do_we_know()
    assert what_do_we_know() == "No research is on record yet. Test an idea first."


@pytest.mark.parametrize("what", ["1 study", "1 card"])
def test_a_study_or_a_card_alone_is_research(state: Path, what: str) -> None:
    if what == "1 study":
        study(state)
    else:
        idea_card("Gold in January", claim="Gold rises in January")
    held = f"No market has a run of its own yet. On record: {what}. Ask with a word from its text."
    assert what_do_we_know() == held
    assert what_do_we_know("platinum") == f'Nothing on record is about "platinum". {held}'
    assert "January" in what_do_we_know("gold")
    run("LIBRARY", kind="setup_scan")
    assert what_do_we_know().startswith("Tests of many markets at once: 1")
    assert what_do_we_know().endswith(held)


def test_setup_lab_runs_are_listed_each_by_its_number(
    api: TerminalApi, walk400: pd.DataFrame
) -> None:
    first = setup_run(walk400)
    second = setup_run(walk400.iloc[50:].reset_index(drop=True))
    save_idea("Three quiet days", run=2, code="def rule(df): ...", api=api)
    text = what_do_we_know("gld")
    assert "Setup Lab run 1: 1 run" in text
    assert "Three quiet days: 1 run" in text
    # The middle one of the horizons tested, so that no result decides which one is told.
    for number, found in ((1, first), (2, second)):
        mean = f"{found[5]['mean'] * 100:+.2f}%"
        assert f"run {number}: mean {mean} over 5 bars, " in text


def test_a_study_is_found_by_its_topic_or_its_markets(state: Path) -> None:
    run()
    study(state)
    page = state / "shelf" / "studies" / "gold-january.toml"
    whole = page.read_text()
    by_topic = whole.replace("made-up gold", "made-up metal")
    by_markets = whole.replace("gold rise", "metal rise").replace('["gold"]', '["metal"]')
    for text in (by_topic, by_markets):
        page.write_text(text)
        assert "Does made-up metal rise" in what_do_we_know("gold")


def test_a_look_is_no_idea_and_not_the_last_run() -> None:
    run()
    run(kind="look", source="look", readings={}, options={"run": 1}, variants=0)
    text = what_do_we_know("GLD")
    assert "Last run: run 1," in text and "1 run," in text


def test_the_tries_of_the_edge_hunt_stand_apart_from_your_own() -> None:
    run()
    hunt("GLD", "SPY")
    said = "301 (1 your own, the others by the edge hunt)"
    assert f"Tries on GLD 1d: {said}." in what_do_we_know("gold")
    assert "- GLD: 1 run, " in what_do_we_know() and f"tries: {said}" in what_do_we_know()


def hunt(*symbols: str) -> int:
    """One made-up edge hunt of 300 ideas on a group of markets."""
    return run(
        kind="hunt",
        source="hunt",
        market="PANEL:etf|1d",
        symbols=list(symbols),
        look_key="hunt-1",
        variants=300,
    )


def test_the_tries_on_every_market_are_shown_or_counted() -> None:
    five = ("GLD", "XAU/USD", "GOLD", "SLV", "XAG/USD")
    for symbol in five:
        run(symbol)
    text = what_do_we_know("gold and silver")
    assert all(f"Tries on {symbol} 1d: 1." in text for symbol in five)
    assert "more market" not in text
    for size in ("1h", "4h", "30m"):
        run(market=f"GLD|{size}", look_key=size)
    text = what_do_we_know("gold and silver")
    assert text.count("Tries on ") == 7
    assert "Tries on 2 more pairs of market and bar size are not shown." in text


def test_the_daily_tries_are_counted_without_a_daily_run() -> None:
    run(market="GLD|1h")
    assert "GLD 1d" not in what_do_we_know("gold")  # no try, so no line
    hunt("GLD", "SPY")
    text = what_do_we_know("gold")
    assert "Tries on GLD 1h: 1." in text
    assert "Tries on GLD 1d: 300 (0 your own, the others by the edge hunt)." in text
    assert "tries: 301 (1 your own, the others by the edge hunt)" in what_do_we_know()


@pytest.mark.parametrize("noted", [True, False])
def test_the_tries_of_a_hunt_are_shown_without_a_run_on_the_market(noted: bool) -> None:
    hunt("GLD", "NVDA")
    if noted:
        note_lesson("Costs eat the gain", market="GLD")
        assert "- GLD: no run, notes only, tries: 300 (0 your own" in what_do_we_know()
    said = "1d: 300 (0 your own, the others by the edge hunt)."
    text = what_do_we_know("gold")
    assert f"Ideas tried: none on record.\nTries on GLD {said}" in text
    assert ("Costs eat the gain" in text) is noted
    for asked in ("nvda", "carry on with the nvda research"):
        assert f"Tries on NVDA {said}" in what_do_we_know(asked)
    assert what_do_we_know("silver").startswith("Nothing on record") is noted


def test_the_long_history_is_the_same_market() -> None:
    run("SPY_LONG")
    run("SPY", sharpe=0.5)
    first = what_do_we_know("spy")
    assert "script-ab12cd34: 2 runs" in first and "Tries on SPY 1d: 2." in first
    assert what_do_we_know("SPY_LONG") == first


def test_a_note_on_the_long_history_is_a_note_on_the_market(api: TerminalApi) -> None:
    save_idea("Turn of the month", run=run("SPY_LONG"), api=api)
    note_lesson("Costs eat the gain", market="SPY_LONG")
    note_lesson("Fridays are quiet", runs=[1])
    queue("Old dips", "set aside", "too few", "SPY_LONG")
    first = what_do_we_know("spy")
    assert "Lesson 1, " in first and "Costs eat the gain" in first
    assert "Fridays are quiet" in first
    assert "- Old dips | set aside | SPY | too few" in first
    assert first.split("\n")[-1].startswith('Next step: "Turn of the month" is saved')
    assert what_do_we_know("SPY_LONG") == first

    queue("Late", "revisit", "earnings are over", "SPY_LONG", until=YESTERDAY)
    for asked in ("spy", "SPY_LONG"):
        assert next_step(asked).startswith('Next step: "Late" is due since')
    for noted in ("costs eat", "fridays", "old dips", "turn of"):
        assert what_do_we_know(noted).startswith(f'"{noted}" stands in the notes on SPY. ')
    lines = what_do_we_know().split("\n")
    assert [line[:12] for line in lines if line.startswith("- ")] == ["- SPY: 1 run"]
    assert lines[-1] == 'For one market, ask what_do_we_know("SPY").'


def test_a_run_without_costs_says_so() -> None:
    run(costs={"on": False, "pct": 0.0})
    assert "Sharpe 0.42 a year, not after costs" in what_do_we_know("GLD")


DOUBTS = {
    "lookahead-suspected": "Look-ahead suspected in this run: the figures may use future prices.",
    "fills-outside-bar": "Some fills of this run lie outside their bar: nobody could trade them.",
}


@pytest.mark.parametrize("label", DOUBTS)
def test_a_doubt_about_a_run_stands_beside_its_figure(label: str) -> None:
    run(sharpe=6.1, labels=[label])
    lines = what_do_we_know("gold").split("\n")
    figures = [line for line in lines if "Sharpe 6.10" in line]
    assert len(figures) == 2  # the last run and the idea
    assert all(line.endswith(DOUBTS[label]) for line in figures)
    parts = {part.heading: part for part in market_parts_of(["GLD"])}
    assert all(DOUBTS[label] in parts[name].items[0] for name in ("Last run", "Ideas tried"))
    run(sharpe=0.5)  # a sound newer run of the same idea
    assert not [said for said in DOUBTS.values() if said in what_do_we_know("gold")]


def test_a_doubt_about_a_run_stands_beside_the_lesson_that_rests_on_it() -> None:
    run(sharpe=6.1, labels=list(DOUBTS))
    run(sharpe=0.5)
    run(sharpe=5.2, labels=["lookahead-suspected"])
    note_lesson("Gold drifts up", runs=[1, 2, 3])
    note_lesson("Gold is quiet", runs=[2])
    future, outside = DOUBTS.values()
    lines = what_do_we_know("gold").split("\n")
    drifts = next(line for line in lines if "Gold drifts up" in line)
    assert f"Run 1 and 3: {future} Run 1: {outside} State:" in drifts
    quiet = next(line for line in lines if "Gold is quiet" in line)
    assert future not in quiet and outside not in quiet


def next_step(text: str = "GLD") -> str:
    return what_do_we_know(text).split("\n")[-1]


def test_the_next_step_is_the_first_that_exists(state: Path, api: TerminalApi) -> None:
    run()
    asked = "Next step: No next step is noted. Ask what to check next for run 1."
    assert next_step() == asked
    idea_card("Gold in January", claim="Gold rises")
    assert next_step() == 'Next step: The card "Gold in January" has no run yet. Test it.'
    save_idea("Month end", run=1, api=api)
    assert next_step().startswith('Next step: "Month end" is saved and not followed on paper.')
    queue("Quiet days", "investigate", "why only 2020", "GLD")
    assert next_step() == 'Next step: Look into "Quiet days": why only 2020.'
    queue("Late", "revisit", "earnings are over", "GLD", until=YESTERDAY)
    assert next_step().startswith('Next step: "Late" is due since')
    queue("Late", "watch", "seen")
    queue("Quiet days", "watch", "seen")
    line = {"type": "start", "follow": "f1", "idea": "saved-1", "name": "Another"}
    journal().add(lambda rows: [line])
    assert next_step().startswith('Next step: "Month end" is saved')  # another id
    held = {**line, "follow": "f2", "idea": load_ideas()[0]["id"], "name": "Month end"}
    journal().add(lambda rows: [held])
    assert "The card" in next_step()
    assert "no longer followed" in unfollow("Month end")
    assert "The card" in next_step()  # the owner ended it, so it is not offered again
    add_run("Gold in January", 1, api=api)
    assert next_step() == asked


def test_an_idea_that_cannot_be_followed_is_no_next_step(api: TerminalApi) -> None:
    run(market="GLD|1h")
    idea_card("Gold every hour", claim="Gold moves")  # its run stands with the saved idea
    save_idea("Gold every hour", run=1, api=api)
    assert "No next step" in next_step()
    for name in ("First", "Second"):
        save_idea(name, run=run(), api=api)
    assert next_step().startswith('Next step: "Second" is saved')


def test_the_parts_are_plain_data_and_hold_everything() -> None:
    for number in range(12):
        run(script=f"{number:08d}ff")
    parts = {part.heading: part for part in market_parts_of(["GLD"])}
    assert list(parts) == [
        "Last run",
        "Ideas tried",
        "Your own earlier studies",
        "Lessons",
        "Set aside or waiting for data",
        "Next step",
    ]
    assert len(parts["Ideas tried"].items) == 12
    assert parts["Lessons"].items == ()


def test_long_records_stay_short_and_say_what_is_left_out(state: Path) -> None:
    for number in range(60):
        run(script=f"{number:08d}ff")
        note_lesson(f"L{number} " + "word " * 300, runs=[number + 1])
        queue(f"Q{number} " + "name " * 40, "set aside", "why " * 200, "GLD")
        study(state, f"study-{number}")
    before = ledger_path().read_bytes()
    text = what_do_we_know("gold")
    assert len(text) < 3000
    left = {
        name: int(number)
        for number, name in re.findall(r"(\d+) (?:older|more) (\w+) are not shown", text)
    }
    assert set(left) == {"ideas", "studies", "lessons", "notes"}
    assert sum(60 - number for number in left.values()) == text.count("\n- ") >= 12
    # The newest are there, and no commission was cut away.
    assert "- script-00000059: 1 run" in text and "Lesson 60," in text and "- Q59 " in text
    assert text.count("0.42") == text.count("0.10% a side")
    assert ledger_path().read_bytes() == before


def test_the_doubts_stay_when_long_records_are_cut(state: Path) -> None:
    for number in range(60):
        run(script=f"{number:08d}ff", sharpe=6.1, labels=list(DOUBTS))
        runs = list(range(max(1, number - 5), number + 2))
        note_lesson(f"L{number} " + "word " * 300, runs=runs)
        queue(f"Q{number} " + "name " * 40, "set aside", "why " * 200, "GLD")
        study(state, f"study-{number}")
    text = what_do_we_know("gold")
    assert len(text) < 3000
    figures = [line for line in text.split("\n") if "Sharpe 6.10" in line]
    assert len(figures) >= 3  # the last run, an idea and a lesson
    assert all(said in line for line in figures for said in DOUBTS.values())


def test_a_word_noted_on_many_markets_stays_short() -> None:
    symbols = [f"MARKET{number}" for number in range(100)]
    for symbol in symbols:
        run(symbol)
        note_lesson("Breakouts fade " + "word " * 100, market=symbol)
        queue(f"{symbol} breakouts", "set aside", "why " * 100, symbol)
    hunt(*symbols)
    text = what_do_we_know("breakouts")
    assert len(text) < 3000
    assert "Tries on 94 more pairs of market and bar size are not shown." in text


# --- damage --------------------------------------------------------------------------------------


def test_damaged_files_are_named_and_hide_nothing_else(state: Path) -> None:
    run()
    note_lesson("Costs eat the gain", runs=[1])
    study(state)
    (state / "shelf" / "studies" / "bad.toml").write_text("id = ")
    with notes_path("lessons").open("ab") as fh:
        fh.write(b"{cut sh\n")
    text = what_do_we_know("gold")
    assert "Costs eat the gain" in text and "Does made-up gold rise" in text
    assert text.count("1 line of the lessons cannot be read.") == 1
    assert text.count("studies/bad.toml") == 1
    journal().path.parent.mkdir(parents=True)
    journal().path.write_text("{cut sh\n")
    assert "Line 1 of the follow journal" in what_do_we_know("gold")
    journal().path.unlink()
    (state / "saved-ideas.json").write_text("{")
    assert "The file of saved ideas" in what_do_we_know("gold")
    ledger_path().write_text("no row\n")
    text = what_do_we_know("gold")
    assert "is damaged at line 1" in text and "Costs eat the gain" in text


def test_the_panel_lists_the_call() -> None:
    assert "alpha_terminal.ideas.know:what_do_we_know" in {tool.call for tool in load_tools()}
