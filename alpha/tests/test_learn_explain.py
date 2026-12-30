"""`explain`: the right card for the owner's words, and the figures of the owner's run as the
report prints them."""

from __future__ import annotations

import re
import tomllib
from importlib.resources import files
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.checks import shown, table
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.learn import card_for, cards, explain
from alpha_terminal.reports.more_numbers import table_of
from alpha_terminal.reports.page import ASK_LINE, idea_document
from alpha_terminal.reports.words import (
    FORBIDDEN_WORDS,
    READING_LABELS,
    format_value,
    reading_rows,
)

pytestmark = pytest.mark.usefixtures("state")

CROSS = """fast = df.close.rolling(int(params.get("fast", 5))).mean()
slow = df.close.rolling(int(params.get("slow", 20))).mean()
trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""


def backtest(frame: pd.DataFrame, **options: object) -> int:
    AlphaEngine().run(CROSS, frame, "TEST", "1d", options)
    return len(read_rows())


def planted(readings: dict, **fields: object) -> int:
    row = {
        "kind": "run",
        "market": "SPY|1d",
        "costs": {"on": True, "pct": 0.1},
        "readings": readings,
        "labels": [],
        **fields,
    }
    return append_row(row)["run_index"]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.casefold()))


@pytest.mark.parametrize(
    ("said", "card"),
    [
        ("deflated sharpe", "deflated-sharpe"),
        ("deflated Sharpe", "deflated-sharpe"),
        ("DSR", "deflated-sharpe"),
        ("maxDrawdownPct", "worst-fall"),
        ("p value", "shuffled-history"),
        ("sharpe", "sharpe"),
        ("worst fall", "worst-fall"),
        ("costs", "costs"),
        ("what is a look-ahead?", "look-ahead"),
        ("what do the random dates mean", "random-dates"),
        ("Omega", "omega"),
        ("how did it do in bad months", "capture"),
        # Lines as they stand on a report page.
        ("Sharpe of holding the market: 0.61", "holding"),
        ("Engine version: 9", "record"),
        ("tradesman and commission", "costs"),  # "trades" is no word of this line
        ("Sharpe a year (as if bars were independent)  0.84  0.90  -0.20", "corrected-sharpe"),
        ("Deflated Sharpe 41%: the chance this Sharpe beats the best tries.", "deflated-sharpe"),
        ("Sharpe 0.40 a year, after costs of 0.10% a side.", "sharpe"),
        ("Return a year  -2.3%  8.3%  -4.2%", "profit"),
        ("Break-even cost: above about 0.08% a side, this run's profit would be gone", "costs"),
        ("Cannot be told apart from no edge.", "sharpe"),
        (
            "Confirmation: the forward test on new data. Ask the assistant how the ideas you "
            "follow are doing.",
            "unseen-part",
        ),
        ("Your own tests in that count, without ALPHA's own searches: 3", "deflated-sharpe"),
        ("Readings; no tested edge. UTC daily bars; last bar 2026-12-07; survivors only.", "bars"),
    ],
)
def test_the_words_find_their_card(said: str, card: str) -> None:
    assert card_for(said).id == card


def test_every_reading_finds_its_own_card_as_name_and_as_printed_line() -> None:
    for card in cards():
        assert card_for(card.id) == card_for(card.title.upper()) == card
        for name, label in zip(card.readings, card.labels(), strict=True):
            assert card_for(name) == card_for(f"{label}: 1.00") == card


def test_unknown_words_give_the_list_of_titles() -> None:
    said = str(explain("asdf"))
    assert card_for("asdf") is None
    assert all(f"- {card.title}" in said for card in cards())
    assert len(said) < 2000


def test_the_cards_of_the_extra_numbers_are_whole(walk400: pd.DataFrame) -> None:
    raw = tomllib.loads((files("alpha_terminal") / "learn" / "more_cards.toml").read_text())
    named = [name for card in raw["card"] for name in card["readings"]]
    assert len(named) == len(set(named))
    backtest(walk400)
    # Without a stop the first line has its other name.
    stopped = CROSS.replace('"exit_i": i + 1}', '"exit_i": i + 1, "stop": 1.0}')
    AlphaEngine().run(stopped, walk400, "TEST", "1d", {})
    printed = {
        name
        for row in read_rows()
        for name in table_of(row).figures["Whole run"]
        if name not in ("bars", "trades")
    }
    assert printed == set(named)
    ids = [card.id for card in cards()]
    assert len(set(ids)) == len(ids)
    worries = {check.id for check in table()}
    for card in cards():
        assert set(card.next) <= worries
        for part in (card.asks, card.read, card.fools):
            assert part.endswith((".", "?")) and len(part) <= 220, card.id
            assert not words(part) & set(FORBIDDEN_WORDS), card.id


def test_the_figures_are_those_of_the_report_page(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    page = "\n".join(b.get("text", "") for b in idea_document("Idea", read_rows()))
    squeezed = " ".join(page.split())
    head = f"Your own numbers, run {run}: Backtest, TEST 1d, made on "
    seen = 0
    for card in cards():
        said = str(explain(card.id, run))
        if "has no figure for this" in said:
            continue
        own = said.split(head)[1].split("\n\nNext:")[0].split("\n")
        assert own[0].endswith(", commission 0.10% a side.")
        for line in own[1:]:
            seen += 1
            # The notes stand on the page in lines of their own, and a reading in two columns.
            if line.startswith(("Notes: ", "Details of the run: ")) or line in page:
                continue
            assert " ".join(line.replace(": ", " ", 1).split()) in squeezed, line
    assert seen > 60


def test_a_run_of_its_number_and_the_newest_one_that_has_the_figure() -> None:
    first = planted({"sharpeRatio": 0.84, "maxDrawdownPct": 12.5})
    second = planted({"alphaRuinDrawdownPct": 50.0, "sharpeRatio": 0.7}, kind="montecarlo")
    planted({"sharpeRatio": None}, costs={}, kind="montecarlo")
    planted({"sharpeRatio": 9.0}, labels=["error"])
    planted({}, kind="setup_lab")
    newest = str(explain("sharpe"))
    assert f"run {second}: Monte Carlo, SPY 1d" in newest
    assert "Sharpe ratio, a year: 0.70" in newest
    assert "Sharpe ratio, a year: 0.84" in str(explain("sharpe", run=first))
    assert f"run {first}: " in str(explain("worst fall"))
    undefined = str(explain("sharpe", run=3))
    assert "Sharpe ratio, a year: not defined" in undefined
    assert "its commission was not recorded" in undefined and "not after costs" not in undefined
    assert "Run 4 ended with an error, so it has no figures." in str(explain("sharpe", run=4))
    assert "Run 5 has no figure for this." in str(explain("sharpe", run=5))
    assert "There is no run 12. The newest run is 5." in str(explain("sharpe", run=12))


def test_a_doubt_about_the_run_stands_above_its_figures() -> None:
    ahead = "Look-ahead suspected in this run: the figures may use future prices."
    outside = "Some fills of this run lie outside their bar: nobody could trade them."
    clean = str(explain("sharpe", planted({"sharpeRatio": 4.2})))
    assert ahead not in clean and outside not in clean
    planted({"sharpeRatio": 4.2}, labels=["lookahead-suspected", "fills-outside-bar"])
    said = str(explain("sharpe"))
    assert f"\n{ahead}\n{outside}\nSharpe ratio, a year: 4.20" in said


def test_a_run_where_an_extra_number_is_not_defined_is_passed_over(walk400) -> None:
    run = backtest(walk400)
    AlphaEngine().run("trades = []", walk400, "TEST", "1d", {})
    newest = read_rows()[-1]
    assert table_of(newest).figures["Whole run"][card_for("trade-worth").readings[1]] is None
    assert f"Your own numbers, run {run}: " in str(explain("average trade"))
    assert "not defined" in str(explain("average trade", newest["run_index"]))


def test_without_any_run_the_card_stands_alone() -> None:
    card = card_for("costs")
    assert str(explain("costs")).split("\n") == [
        card.title,
        f"Asks: {card.asks}",
        f"Read it: {card.read}",
        f"What can fool it: {card.fools}",
    ]


def test_a_run_without_costs_shows_that_they_are_off(walk400: pd.DataFrame) -> None:
    said = str(explain("costs", backtest(walk400, commission_pct=0)))
    readings = read_rows()[0]["readings"]
    assert "not after costs" in said
    assert f"Costs are on (1 yes, 0 no): {format_value('alphaCostsOn', 0)}" in said
    assert readings["alphaCostsOn"] == 0


def test_the_sentence_on_the_best_of_many_tries() -> None:
    many = {"alphaDeflatedSharpe": 0.6, "alphaTrialCount": 34, "alphaExpectedMaxSharpe": 0.0496}
    sentence = (
        "On this market 34 tries are on record. The best of 34 tries without any skill would "
        "show a Sharpe of about 0.05 a bar."
    )
    assert sentence in str(explain("dsr", planted(many)))
    for without in ({**many, "alphaTrialCount": 1}, {**many, "alphaExpectedMaxSharpe": None}):
        assert "tries are on record" not in str(explain("dsr", planted(without)))
    del many["alphaExpectedMaxSharpe"]
    assert "tries are on record" not in str(explain("dsr", planted(many)))
    assert "tries are on record" not in str(explain("sharpe", planted({"sharpeRatio": 1.0})))


def test_the_best_of_tries_that_differ_more_than_luck_is_not_called_without_skill() -> None:
    readings = {"alphaDeflatedSharpe": 0.0, "alphaTrialCount": 4, "alphaExpectedMaxSharpe": 1.712}
    end = "would show a Sharpe of about 1.7 a bar."
    wider = (
        "Your tries on this market differ more than luck alone makes them, so the deflated Sharpe "
        "is too strict here. Against the best of 4 tries that differ by luck alone, the chance is "
        "over 99%."
    )
    said = str(explain("dsr", planted({**readings, "alphaNotes": ["Another note.", wider]})))
    assert f"The best of 4 tries that differ as much as yours {end}" in said
    assert "without any skill" not in said
    said = str(explain("dsr", planted({**readings, "alphaNotes": ["Another note."]})))
    assert f"The best of 4 tries without any skill {end}" in said


def test_the_next_call_is_built_and_runs(
    walk400: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    run = backtest(walk400)
    built = shown()
    ran = set()
    for card in cards():
        said = str(explain(card.id, run)).split("\n")
        if "Next:" not in said:
            continue
        code = said[said.index("Next:") + 1]
        # Two worries may share one call; the reason is that of the card's own worry.
        reason = said[said.index("Next:") + 2]
        (check,) = (c for c in built if c.code(run) == code and reason == f"It tells {c.reason}.")
        assert check.id in card.next
        example = "The settings in this code are examples: put in your own." in said
        assert example == (check.call != f"{check.function}({{run}})")
        # A call with settings of the owner's own is an example, and the slow ones are left out.
        if code in ran or check.cost == "minutes" or check.call != f"{check.function}({{run}})":
            continue
        ran.add(code)
        exec(code, {})  # noqa: S102 - this is how `run_python` runs it
        assert capsys.readouterr().out.strip()
    assert ran


def test_a_run_of_many_settings_is_sent_to_a_plain_backtest_first() -> None:
    run = planted({"alphaProbOverfit": 0.4}, kind="walkforward")
    said = str(explain("overfit", run))
    assert "Probability that the best variant is overfitted: 40%" in said
    assert "This call needs a plain backtest." in said


def test_the_basics_are_five_short_lines() -> None:
    lines = str(explain()).split("\n")
    assert len(lines) == 5 and all(len(line) < 120 for line in lines)


def test_every_text_is_short_and_plain_and_nothing_is_recorded(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    notes = ["a long note of the run " * 20] * 3
    long = {**dict.fromkeys(READING_LABELS, 123456.789), "alphaNotes": notes, "alphaDetail": "d "}
    long |= {"alphaDetail": "detail " * 80, "alphaDataHash": "f" * 64}
    full = planted(long, labels=["lookahead-suspected", "fills-outside-bar"])
    before = ledger_path().read_bytes()
    texts = [str(explain(card.id, n)) for card in cards() for n in (run, full, None)]
    for text in [*texts, str(explain()), str(explain("asdf"))]:
        assert len(text) < 2000, text
        # "no cost" words of ours only: the notes of a run belong to its script.
        assert not words(text) & set(FORBIDDEN_WORDS), text
        assert "$" not in text
    assert ledger_path().read_bytes() == before


def test_a_damaged_ledger_leaves_the_card(state: Path) -> None:
    planted({"sharpeRatio": 1.0})
    ledger_path().write_text("no json\n")
    said = str(explain("sharpe"))
    assert said.startswith("Sharpe ratio and its range\nAsks: ")
    assert "is damaged at line 1" in said


def test_the_report_page_says_how_to_ask(walk400: pd.DataFrame) -> None:
    backtest(walk400)
    shown_lines = [b.get("text", "") for b in idea_document("Idea", read_rows())]
    assert shown_lines.count(ASK_LINE) == 1
    assert shown_lines.index(ASK_LINE) == len(shown_lines) - 2  # above the line on the bars
    assert all(card_for("  ".join(cells)) for cells in reading_rows(read_rows()[0]["readings"]))
