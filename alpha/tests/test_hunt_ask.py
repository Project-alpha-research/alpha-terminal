"""What the owner reads: three made-up markets with a known answer, and every text of the hunt."""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from alpha_terminal import hunt
from alpha_terminal.cli import main
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.hunt import makers, summary, work
from alpha_terminal.hunt.store import Store
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from hunt_world import money_leads, no_skill, put_in_place, survivors

TREND_AND_VOLUME = ("trend", "volume")
FOOT = (
    "These are today's markets only. Those that went under are missing (survivors only), so "
    "results look better than life was. "
    "These years are known to whoever wrote the rule, so only paper days are clean."
)


@pytest.fixture(scope="module")
def hunted(tmp_path_factory: pytest.TempPathFactory):
    """One whole hunt for each made-up market, done once for all tests here."""
    folders: dict[Callable, tuple[Path, object]] = {}

    def of(world: Callable, monkeypatch: pytest.MonkeyPatch, families=None):
        monkeypatch.setattr(makers, "TOSSES", 100 if world is no_skill else 4)
        if world not in folders:
            folders[world] = tmp_path_factory.mktemp("hunt") / "state", world(seed=0)
            put_in_place(monkeypatch, *folders[world])
            hunt.start("stocks", families)
            work.step()
        put_in_place(monkeypatch, *folders[world])
        return summary.ranked(Store().ideas())

    return of


def is_a_text(said: str) -> None:
    """A text to quote: short, with the two closing sentences, and without a word of a verdict."""
    assert len(said) < 3000
    assert said.removesuffix("\nThe page: ALPHA panel, Edge hunt.").endswith(FOOT)
    words = re.sub(r"[^a-z]+", " ", said.lower())
    assert not [word for word in FORBIDDEN_WORDS if f" {word} " in f" {words} "]


def test_no_number_and_no_reason_says_more_than_is_known() -> None:
    assert [summary.number(p) for p in (0.0, 0.00049, 0.0007, 0.0204, 0.3)] == [
        *("under 0.1%", "under 0.1%", "0.1%", "2.0%", "30%")
    ]
    assert summary.nobody_takes({"other_side": "none of these"}) == (
        "Why nobody takes it: no reason is known."
    )


def test_a_market_without_skill(hunted, monkeypatch: pytest.MonkeyPatch) -> None:
    ideas = hunted(no_skill, monkeypatch)
    assert len(ideas) == 144
    assert ideas["corrected"].min() > 0.10
    said = hunt.status()
    is_a_text(said)
    assert said.endswith("The page: ALPHA panel, Edge hunt.")
    better = re.search(r"Of 100 coin tosses, (\d+) looked better than 1 in 20 luck; about 5", said)
    assert better and int(better[1]) <= 12
    assert re.search(r"Of 100 hunts of this size, about \d+ would name an edge of Sharpe 1.2", said)
    assert "144 ideas made, 144 searched" in said
    looks = int(ideas["look_p"].notna().sum())
    assert f"All {looks} second looks, the smallest corrected number first:" in said


def test_the_planted_edge_stands_first(hunted, monkeypatch: pytest.MonkeyPatch) -> None:
    ideas = hunted(money_leads, monkeypatch, TREND_AND_VOLUME)
    first = ideas.iloc[0]
    assert "money traded" in first["name"]
    assert first["corrected"] < 0.05
    said = hunt.idea(int(first["number"]))
    is_a_text(said)
    assert "Place 1 of 60. Second look: +" in said
    assert f"Corrected number, on what is left: {summary.number(first['corrected'])}." in said
    # Its look-alikes stand behind it and say so.
    twin = ideas[(ideas["twin"] == first["number"]) & ideas["look_p"].isna()].iloc[0]
    assert twin["place"] == 2
    assert f"idea {first['number']}, had the second look" in hunt.idea(int(twin["number"]))


def test_a_list_of_survivors_flatters_little_money_and_the_number_says_it(
    hunted, monkeypatch: pytest.MonkeyPatch
) -> None:
    ideas = hunted(survivors, monkeypatch, TREND_AND_VOLUME).set_index("name")
    number = int(ideas.loc["money traded, lowest third, 20 days", "number"])
    said = hunt.look(number)
    is_a_text(said)
    found = summary.ranked(Store().ideas()).set_index("number").loc[number]
    assert found["look_low_cost"] > 0
    assert found["corrected"] > 0.10
    assert "Beside known effects: known effects explain 100% of its moves" in said


def test_one_look_for_ever(hunted, monkeypatch: pytest.MonkeyPatch) -> None:
    ideas = hunted(money_leads, monkeypatch, TREND_AND_VOLUME)
    row = ideas[ideas["look_p"].isna()].iloc[-1]
    number, tried = int(row["number"]), earlier_looks(read_rows(), "PANEL:stock|1d", "x")
    stored = Store().ideas().set_index("number")
    first = hunt.look(number)
    rows = len(read_rows())
    second = hunt.look(number)
    assert second.startswith("This idea had its second look already; the first number stays.")
    assert second.split("\n", 1)[1] == first
    assert len(read_rows()) == rows
    # A look is another reading of an idea that is counted already, and it moves no other `p`.
    assert earlier_looks(read_rows(), "PANEL:stock|1d", "x") == tried
    after = Store().ideas().set_index("number")
    assert after.drop(index=number)["look_p"].equals(stored.drop(index=number)["look_p"])
    assert (stored.loc[number, "look_asked"], after.loc[number, "look_asked"]) != (1, 0)


def test_a_second_start_makes_no_idea_twice(hunted, monkeypatch: pytest.MonkeyPatch) -> None:
    ideas = hunted(money_leads, monkeypatch, TREND_AND_VOLUME)
    said = hunt.start("stocks", TREND_AND_VOLUME)
    assert said.startswith("All ideas I can make for stocks are searched. More would come from:")
    is_a_text(said)
    assert len(summary.ranked(Store().ideas())) == len(ideas)
    # Other families are new ideas: a hunt of their own, with the coin tosses of the first.
    assert "I have 36 ideas for stocks, and 0 coin tosses" in hunt.start("stocks", ["calm"])
    assert [row["hunt"] for row in Store().hunts()] == [1, 2]
    assert "Hunt 2 on stocks: 0 of 36 ideas searched" in hunt.status()
    assert "It is not searched yet." in hunt.idea(int(Store().ideas(2)["number"].iloc[0]))
    assert "There is no search number yet" in hunt.look(int(Store().ideas(2)["number"].iloc[0]))


def test_the_start_says_both_parts_the_costs_and_the_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(markets=60))
    begun = []
    monkeypatch.setattr("alpha_terminal.hunt.ask._start_program", lambda: begun.append(1))
    assert hunt.status() == 'No edge hunt was started yet. Say: "Hunt for edges in stocks."'
    said = hunt.start("Stocks")
    is_a_text(said)
    assert said.endswith("The page: ALPHA panel, Edge hunt.")
    assert "I have 144 ideas for stocks, and 100 coin tosses" in said
    assert re.search(r"Search: the days up to 2022-12-31 on \d+ stocks\.", said)
    assert "split by years and by halves of the markets" in said
    assert "Costs: 0.10% a side." in said
    assert "no reserved period" in said
    assert "starts now" in said
    assert begun == [1]
    monkeypatch.setattr("alpha_terminal.hunt.ask._SECONDS_TO_BEGIN", 29 * 60)
    assert "takes about 29 minutes and starts now" in hunt.start("stocks")
    monkeypatch.setattr("alpha_terminal.hunt.ask._SECONDS_TO_BEGIN", 31 * 60)
    assert "takes about 31 minutes and may start from 22:00" in hunt.start("stocks")
    assert begun == [1, 1]
    assert "starts now" in hunt.start("stocks", now=True)
    assert begun == [1, 1, 1]
    assert "goes on where it was: 244 of them are left" in hunt.start("stocks")


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        (("moon",), "There is no ground named moon. The hunt knows: stocks, funds, coins, small."),
        (("stocks", ["luck"]), "There is no kind of idea named luck. The hunt knows: trend, "),
        (("stocks", None, "tomorrow"), 'Give the last day as "YYYY-MM-DD".'),
        (("stocks",), "The bars library holds 10 stocks, too few to rank them: each part needs"),
    ],
)
def test_a_wrong_word_is_one_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, asked: tuple, said: str
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=10))
    assert hunt.start(*asked).startswith(said)
    assert Store().hunts() == []


def test_a_wrong_number_is_one_sentence(hunted, monkeypatch: pytest.MonkeyPatch) -> None:
    hunted(no_skill, monkeypatch)
    ideas = Store().ideas()
    toss = int(ideas.loc[ideas["maker"] == makers.TOSS, "number"].iloc[0])
    for call in (hunt.idea, hunt.look):
        assert call(9999) == "The edge hunt has no idea 9999."
        assert call("the best") == "Give the number of an idea, for example 12."
        assert call(toss) == f"Number {toss} is a coin toss, made to check the machine."


def test_home_shows_the_rows_and_the_command_works(
    hunted, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hunted(no_skill, monkeypatch)
    assert len(runs_frame(read_rows())) >= 1
    assert main(["hunt-step"]) == 0
    assert capsys.readouterr().out.strip() == work.NOTHING


def test_the_hunt_loads_no_heavy_package_before_it_works() -> None:
    code = "import sys, alpha_terminal.hunt; print('statsmodels' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
