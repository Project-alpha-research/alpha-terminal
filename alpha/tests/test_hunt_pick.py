"""`hunt.pick`: the shelf page, the account check, and held ideas as columns of a later look."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.follow import followed, unfollow
from alpha_terminal.follow.book import journal
from alpha_terminal.hunt import account, makers, work
from alpha_terminal.hunt.page import page_html
from alpha_terminal.hunt.picked import write_record
from alpha_terminal.hunt.reading import CUT
from alpha_terminal.hunt.store import Idea, Store, hunt_folder
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.shelf import load_shelf
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research import panel_test as panel_module
from alpha_terminal.research.crypto_wide import wide_panel
from hunt_coins import many_coins, store_coins
from hunt_world import Library, no_skill, panel_of, put_in_place


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(makers, "TOSSES", 0)
    return tmp_path / "state"


def row_of(name: str) -> dict:
    return Store().ideas().set_index("name").loc[name].to_dict()


def number_of(name: str) -> int:
    return int(row_of(name)["number"])


def add(name: str, code: str, hold: int = 5, why: str = "Because.") -> int:
    hunt.add(name, code, "funds", hold, why, "none of these")
    hunt.start("funds", families=["your own"])
    work.step()
    return number_of(f"{name}, {hold} days")


def test_the_page_on_the_shelf_reads_back_and_runs(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    panel = no_skill(seed=1, days=1100, markets=30)
    put_in_place(monkeypatch, folder, panel)
    why = 'They "panic"\nand sell\tat C:\\once; 5% \u201cof them\u201d.'
    code = 'def factor(p):\n    """A "quoted" text."""\n    return -p.close / p.close.shift(5)\n'
    number = add("falls come back", code, why=why)
    said = hunt.pick(number)
    (page,) = load_shelf().ideas
    assert load_shelf().problems == []
    assert page.id in said and page.id.startswith(f"hunt-{number}-")
    assert page.mechanism_claimed == " ".join(why.split())
    assert (page.tier, page.run.run_with, page.run.horizon) == ("private", "panel_test", 5)
    assert page.run.code == code
    assert "for funds call panel_test" in page.run.data_note
    monkeypatch.setattr(panel_module.bars_store, "load_panel", lambda asset_class: panel)
    ran = run_idea(page.id)
    assert "falls come back, 5 days" in ran and "Rule: " in ran
    # A page is written as it is given, also with the signs that a file of this kind has to escape.
    odd = page.model_copy(update={"mechanism_claimed": why + "\x7f\x01 '''"})
    write_record(odd)
    assert load_shelf().ideas == [odd]


def test_a_signal_and_a_moment_get_code_that_their_tool_takes(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=2, days=1100, markets=40))
    hunt.start("stocks", families=["calm"])
    work.step()
    name = "daily range enters its own top tenth of a year, 20 days"
    said = hunt.pick(number_of(name), name="Wild days")
    (page,) = load_shelf().ideas
    assert (page.name, page.run.run_with, page.market) == ("Wild days", "setup_lab", "us-equities")
    assert "def rule(df)" in page.run.code and len(page.run.markets) == 1
    assert "It had no second look" in said or pd.notna(row_of(name)["look_p"])
    assert "This account saw all years, so it is no second look." in said
    assert len(said) < 3000 and not any(word in said.lower() for word in FORBIDDEN_WORDS)


def test_what_cannot_be_picked_says_why(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=3, days=1100, markets=12))
    assert "The edge hunt has no idea 5" in hunt.pick(5)
    hunt.add("last week", "def factor(p):\n    return p.close", "funds", 5, "Because.", "none")
    assert "The hunt has not read it yet" in hunt.pick(1)
    assert journal().read()[0] == []


def test_the_account_books_ten_seats_worked_out_by_hand(folder: Path) -> None:
    """12 names that never move, one match on the third day: one seat of ten is bought and sold."""
    close = np.full((40, 12), 10.0)
    panel = panel_of(close, np.full((40, 12), 2e5))
    code = "def rule(df):\n    return np.arange(len(df)) == 2\n"
    idea = Idea("m", "when", f"written|0\n{code}", "funds", "x", 5, "day", 0.10, "", "", "written")
    found = account.account(idea, panel)
    # All 12 match on the same day and ten get a seat. Costs: 0.10% to buy and 0.10% to sell.
    years = (panel.close.index[-1] - panel.close.index[2]).days / 365.25
    assert found["bought"] * years == pytest.approx(10)
    assert found["paid"] * years == pytest.approx(0.002, rel=0.01)
    assert found["cash"] == pytest.approx(1 - 5 / 38, abs=0.002)  # 5 of the 38 days in the market
    assert found["middle"] == pytest.approx(2e6)
    text = " ".join(account.account_lines(idea, panel))
    assert "$2.0 million a day, so an order up to $20,000" in text


def test_a_pick_moves_no_stored_number_and_a_copy_is_explained_by_it(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=4, markets=30))
    code = "def factor(p):\n    return p.close / p.close.shift(7)\n"
    first = add("seven days", code)
    hunt.look(first)
    before = Store().idea(first)
    assert "followed on paper after" in hunt.pick(first, name="Seven days up")
    after = Store().idea(first)
    assert after | {"state": before["state"]} == before and after["state"] == "followed"
    assert Store().search_view()["state"].eq("searched").all()
    # The range beside the paper days comes from the second look alone, not from the search.
    kept = load_result(journal().read()[0][0]["result_sha256"])
    days = pd.to_datetime(kept["ts"], unit="s")
    assert len(days) == after["look_days"] and days[0] > CUT

    copy = add("the same in other words", f"{code}# the same\n")
    hunt.look(copy)
    found = Store().idea(copy)
    assert found["look_p"] == 1.0 and found["look_explained"] == pytest.approx(1.0)
    assert "fully explained by Seven days up" in hunt.idea(copy)
    held = [name for name in json.loads(found["look_known"]) if "followed" in name]
    assert held == [f"Seven days up (idea {first}, followed)"]


def test_an_idea_picked_first_and_looked_at_later_is_no_column_of_itself(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=5, markets=30))
    # Twenty ideas of one group: only one of them gets its look from the hunt.
    code = "def factor(p):\n    return p.volume.rolling({days}).mean()\n"
    for days in (20, 21):
        hunt.add(f"volume {days}", code.format(days=days), "funds", 5, "Because.", "none")
    hunt.start("funds", families=["your own"])
    work.step()
    ideas = Store().ideas()
    number = int(ideas.loc[ideas["look_p"].isna(), "number"].iloc[0])
    said = hunt.pick(number, name="Volume")
    assert "It had no second look" in said
    hunt.look(number)
    found = Store().idea(number)
    assert found["state"] == "followed"
    assert not any("followed" in name for name in json.loads(found["look_known"]))
    assert "1 followed" in hunt.status()


def test_the_daily_update_writes_no_try(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    library = Library(monkeypatch, folder, no_skill(seed=6, days=1100, markets=20), hidden=2)
    hunt.pick(add("a week", "def factor(p):\n    return p.close / p.close.shift(5)"))
    rows = len(read_rows())
    assert "1 new day written" in " ".join(library.add_days())
    assert len(read_rows()) == rows


def test_a_pick_on_coins_speaks_of_coins(
    monkeypatch: pytest.MonkeyPatch, folder: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    store_coins(tmp_path / "data", many_coins(seed=1))
    put_in_place(monkeypatch, folder, wide_panel())
    hunt.start("coins", families=["coin trades"])
    work.step()
    about = makers.GROUNDS["coins"].about()
    ranking, moment = (
        f"impatient buying, 5 days{how}, 20 days"
        for how in (", highest third", " enters its own top tenth of a year")
    )
    for name in (ranking, moment):
        said = hunt.pick(number_of(name), name=name)
        assert "The scan adds no days to the files of the coins" in said
        assert about in said and "survivors only" not in said and len(said) < 3000
        account = hunt.idea(number_of(name))
        assert "As one small account" in account and about in account and len(account) < 3000
    assert load_shelf().problems == []
    pages = {page.name: page for page in load_shelf().ideas}
    assert 'asset_class="crypto-wide"' in pages[ranking].run.data_note
    assert "Today's markets only" not in pages[ranking].run.data_note
    assert (pages[moment].run.data_held, pages[moment].can_test_today[:3]) == ("no", "no:")
    assert pages[moment].run.markets[0].endswith("/USD")
    assert "120 coins" in followed()


def test_an_idea_on_small_stocks_says_what_flatters_it(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=9, days=1100, markets=40))
    first = makers.GROUNDS["small"].first
    code = "def factor(p):\n    return p.close / p.close.shift(5)\n"
    added = hunt.add("a week", code, "small", 5, "Because.", "none")
    assert added.startswith(first) and "a week, 5 days, small stocks." in added
    hunt.start("small", families=["your own"])
    work.step()
    said = hunt.pick(1)
    assert said.startswith(first) and "can be a week old" in said and "after 0.50% a side" in said
    (page,) = load_shelf().ideas
    assert 'for small stocks call panel_test with this code and asset_class="small"' in (
        page.run.data_note
    )
    assert "40 small stocks" in followed()


def test_a_new_store_takes_no_idea_for_the_followed_one_with_its_number(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """A store that starts empty counts from 1 again, and the journal keeps its old follow."""
    put_in_place(monkeypatch, folder, no_skill(seed=7, markets=30))
    codes = [f"def factor(p):\n    return p.close / p.close.shift({days})\n" for days in (7, 40)]
    hunt.pick(add("old", codes[0]), name="A")
    shutil.rmtree(hunt_folder())
    monkeypatch.setattr(work, "choose", lambda *args: (1, []))
    other = add("other", codes[1])
    assert other == 1
    assert "0 followed" in hunt.status() and "my followed ideas" not in hunt.idea(other)
    assert f'"B" (idea {other}) is followed on paper after' in hunt.pick(other, name="B")
    assert len(load_shelf().ideas) == 2
    hunt.look(other)
    known = json.loads(Store().idea(other)["look_known"])
    assert [name for name in known if "followed" in name] == ["A (idea 1, followed)"]

    # The old idea has a new number now, and it is still the one that is followed.
    again = add("old", codes[0])
    assert again == 2
    assert f"Idea {again} is followed on paper since" in hunt.pick(again)
    assert "2 followed" in hunt.status()
    # Two held ideas with one number are two columns, each with its own days.
    third = add("third", f"{codes[0]}# the same\n")
    hunt.look(third)
    assert "fully explained by A (idea 1, followed)" in hunt.idea(third)
    known = json.loads(Store().idea(third)["look_known"])
    assert len([name for name in known if "followed" in name]) == 2


def test_an_ended_follow_is_no_longer_counted(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=8, days=1100, markets=20))
    number = add("a week", "def factor(p):\n    return p.close / p.close.shift(5)")
    hunt.pick(number, name="A")
    page, asks = hunt_folder() / "page.html", "What do my followed ideas do?"
    assert "1 followed" in hunt.status() and asks in hunt.idea(number)
    assert "<b>1</b>followed" in page.read_text()
    assert "no longer followed" in unfollow("A")
    assert "0 followed" in hunt.status() and asks not in hunt.idea(number)
    assert "<b>0</b>followed" in page.read_text()


def test_a_journal_that_cannot_be_read_leaves_the_texts_readable(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    put_in_place(monkeypatch, folder, no_skill(seed=8, days=1100, markets=20))
    number = add("a week", "def factor(p):\n    return p.close / p.close.shift(5)")
    hunt.pick(number)
    journal().path.unlink()
    journal().path.mkdir()
    for said in (hunt.status(), hunt.idea(number), page_html(Store())):
        assert "a week" in said and "The follow journal" in said and "cannot be used" in said
    assert " followed." not in hunt.status()
