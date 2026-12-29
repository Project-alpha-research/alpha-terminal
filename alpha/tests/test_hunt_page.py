"""The page of the hunt, its address, and the one line a hunt has on Home."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from html import unescape
from pathlib import Path

import filelock
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.runs_table import MAX_RUNS, runs_frame
from alpha_terminal.hunt import page, summary, work
from alpha_terminal.hunt.store import Idea, Store, hunt_folder
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.ideas import group_ideas
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from fastapi.testclient import TestClient
from hunt_world import money_leads, no_skill, put_in_place

ADDRESS = "/api/alpha/hunt"
FACTS = '{"search_years": 6.0, "look_years": 3.5}'


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


def text_of(html: str) -> str:
    body = re.sub(r"<(style|script)>.*?</\1>", " ", html, flags=re.DOTALL)
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", body)).split())


def table_data(html: str) -> list[list]:
    """The rows as the page hands them to DataTables; a hidden cell is its text and its number."""
    return json.loads(json.loads(re.search(r'"data_json": (".*")', html)[1]))


def rows_of(html: str) -> list[list[str]]:
    """The rows without the hidden columns."""
    shown = [row[: len(page.COLUMNS)] for row in table_data(html)]
    return [[unescape(str(cell)) for cell in row] for row in shown]


def an_idea(name: str, family: str, ground: str = "stocks", **more: object) -> Idea:
    facts = {
        "kind": "rank",
        "body": name,
        "hold": 20,
        "against": "day",
        "cost": 0.1,
        "why": "Because.",
        "other_side": "none of these",
        "maker": "signals",
    }
    return Idea(name=name, family=family, ground=ground, **facts | more)


@pytest.fixture
def six(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Store:
    """Six ideas in three cells of the map, with numbers written by hand, and one coin toss."""
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=30))
    store = Store()
    number = store.new_hunt(
        ground="stocks", state="done", cut="2022-12-31", night=0, split_markets=1, facts=FACTS
    )
    store.put(
        [
            an_idea("A", "trend"),
            an_idea("B", "trend"),
            an_idea("C", "calm"),
            an_idea("D", "calm"),
            an_idea("<script>alert(1)</script>", "trend", "funds"),
            an_idea("F", "trend", "funds"),
            an_idea("toss", "coin toss", maker="coin tosses"),
        ],
        number,
    )

    def searched(idea: int, t: float, money: float, last: str) -> dict:
        costs = {"before": 0.01, "low_cost": 0.0, "high_cost": -0.04}
        sums = {f"search_{name}": money + more for name, more in costs.items()}
        more = {"search_trips": 5.0, "search_days": 900, "search_last": last, "search_p": 0.5}
        return {"number": idea, "search_t": t, "search_sharpe": t / 30, **sums, **more}

    store.write_search(
        [
            searched(1, 1.0, 0.02, "2022-12-28"),
            searched(2, 3.0, 0.08, "2022-12-28"),
            searched(3, -1.0, -0.03, "2022-12-28"),
            searched(4, 2.0, 0.05, "2022-12-27"),
            searched(5, 0.5, 0.01, "2022-12-26"),
            {"number": 6, "error": "KeyError: 'fear'"},
            searched(7, 0.0, 0.0, "2022-12-28"),
        ]
    )
    # 1 is a look-alike of 2.
    store.write_groups({1: 1, 2: 1, 3: 2, 4: 3, 5: 4})

    def looked(idea: int, p: float, money: float) -> None:
        names = ("before", "low_cost", "high_cost", "from", "to")
        sums = dict(
            zip(names, (money + 0.01, money, money - 0.04, money - 0.1, money + 0.1), strict=True)
        )
        more = {"left": money, "t": 1.0, "p": p, "explained": 0.2, "by": "calm", "known": "[]"}
        facts = {"trips": 5.0, "days": 800, "last": "2026-01-02", "asked": 0}
        store.write_look(idea, {f"look_{k}": v for k, v in (sums | more | facts).items()})

    looked(2, 0.30, 0.04)
    looked(4, 0.01, 0.06)
    looked(7, 0.03, 0.0)
    store.set_hunt(number, alike=4, chosen="[2, 4]")
    return store


def test_the_page_of_six_ideas_by_hand(six: Store) -> None:
    assert page.write_page(six) == ""
    html = (hunt_folder() / "page.html").read_text()
    text = text_of(html)
    for words in (
        "6 ideas made",
        "6 searched",
        "4 groups of look-alikes",
        "2 second looks",
        "0 followed",
        "Of 1 coin tosses, 1 looked better than 1 in 20 luck",
        "Corrected number 8% means: of ideas with this number or a lower one, about 8 in 100",
        "In our trials it was nearer 13, and up to 26 when good ideas are rare.",
        "the part of the second look that four known effects do not explain",
    ):
        assert words in text
    rows = rows_of(html)
    assert {len(row) for row in rows} == {8}
    # The second looks by their number; 1 stands with its look-alike 2; the error comes last.
    assert [row[0] for row in rows] == ["4", "2", "1", "5", "3", "6"]
    # Two looks: 0.01 is the smaller of two, so 0.01 * 2 / 1; then 0.30 * 2 / 2.
    assert [row[5] for row in rows] == ["2.0%", "30%", "", "", "", ""]
    assert rows[0][3:5] == ["+5.0%", "+6.0% (-4.0% to +16.0%)"]
    assert rows[5][3] == "Its code raised an error: KeyError: 'fear'"
    assert rows[4][3:5] == ["-3.0%", "none yet"]
    assert rows[2][6] == "Give idea 1 of the edge hunt a second look."


def test_an_idea_written_after_second_looks_moves_no_other_number(six: Store) -> None:
    before = summary.ranked(six.ideas()).set_index("name")["corrected"]
    six.put([an_idea("late", "calm", clean=False)], 1)
    six.write_search([{"number": 8, "search_t": 9.0, "search_sharpe": 0.3}])
    six.write_look(8, {"look_p": 0.02, "look_t": 2.0})
    after = summary.ranked(six.ideas()).set_index("name")["corrected"]
    assert after["late"] == pytest.approx(0.02)  # a list of its own, with one idea in it
    pd.testing.assert_series_equal(after.drop("late")[before.index], before)


def test_the_map_by_hand(six: Store) -> None:
    found = page.the_map(six.ideas())
    assert list(found.columns) == ["stocks", "funds", "coins", "small"]
    assert found.loc["trend"].tolist() == [
        "2 tries, last day 2026-01-02",
        "1 try, last day 2022-12-26",
        "nobody has looked",
        "nobody has looked",
    ]
    assert found.loc["calm"].tolist() == [
        "2 tries, last day 2026-01-02",
        "nobody has looked",
        "nobody has looked",
        "nobody has looked",
    ]
    assert set(found.loc["falls"]) == {"nobody has looked"}
    assert set(found.loc["shapes"]) == {"nobody has looked"}


def test_a_ground_without_bars_says_what_is_missing(
    six: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("alpha_terminal.hunt.makers.Ground.symbols", lambda ground: ["SPY"])
    found = page.the_map(six.ideas())
    assert found.loc["volume", "funds"] == (
        "no data yet: the bars library holds 1 funds, and 9 are needed"
    )


def test_a_name_with_code_in_it_is_shown_as_text(six: Store) -> None:
    html = page.page_html(six)
    assert "<script>alert(1)" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_the_page_loads_nothing_from_outside(six: Store) -> None:
    html = page.page_html(six)
    assert not re.search(
        r"<(script|img|iframe|link)[^>]*\b(src|href)=|@import|from ['\"]http", html
    )
    # What is left are the names of the SVG format and the help links of itables, for a browser
    # without JavaScript.
    found = set(re.findall(r"https?://([^/\"> ]+)", html))
    assert found <= {"itables.org", "www.w3.org"}


def test_a_click_on_a_column_sorts_by_its_number(six: Store) -> None:
    html = page.page_html(six)
    rules = json.loads(re.search(r'"columnDefs": (\[.*\]),?\n', html)[1])
    # The columns of the search, the second look and the corrected number, by hidden numbers.
    assert {r["targets"]: r["orderData"] for r in rules if "orderData" in r} == {3: 8, 4: 9, 5: 10}
    assert {"targets": [8, 9, 10], "visible": False, "searchable": False} in rules
    numbers = {row[0]: [cell[1] for cell in row[8:]] for row in table_data(html)}
    assert numbers[4] == pytest.approx([0.05, 0.06, 0.02])
    assert numbers[2] == pytest.approx([0.08, 0.04, 0.30])
    assert numbers[3] == [-0.03, -99, 99]  # no second look: below each gain, above each number
    assert numbers[6] == [-99, -99, 99]  # an error
    # The words of a column head sort it, and not only the small arrows; the first order is ours.
    assert '"text_in_header_can_be_selected": true' not in html
    assert '"order": []' in html


def test_the_terminal_starts_without_the_table_package() -> None:
    code = "import sys, alpha_terminal.launcher, alpha_terminal.hunt.page; "
    code += "sys.exit('itables' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0


def test_every_idea_says_how_it_did(six: Store) -> None:
    six.put([an_idea("G", "calm")], 1)
    sums = {"search_before": 0.013, "search_low_cost": -0.02, "search_high_cost": -0.05}
    days = {"search_t": -2.0, "search_days": 900, "search_trips": 12.0}
    six.write_search([{"number": 8, **sums, **days}])
    six.put([an_idea("H", "calm")], 1)
    said = {int(row[0]): row[7] for row in rows_of(page.page_html(six))}
    assert page.COLUMNS[7] == "How it did"
    assert said[4] == (
        "Place 1 of 8. Second look: +6.0% a year, range -4.0% to +16.0%. "
        "This cannot be told apart from nothing. "
        "Known effects explain 20% of its moves, most of it calm. "
        "What they leave earned +1512.0% a year; the corrected number reads only this."
    )
    assert "Its look-alike, idea 2, had the second look." in said[1]
    assert "Good before costs (+1.3% a year), below zero after 0.10% a side." in said[8]
    assert "Its code raised an error, so there is no number: KeyError: 'fear'" in said[6]
    assert "It is not searched yet." in said[9]
    assert set(said) == {1, 2, 3, 4, 5, 6, 8, 9}
    # The answer to a question about one idea holds the same sentence.
    for row in summary.ranked(six.ideas()).to_dict("records"):
        sentence = summary.standing(row, 8)
        assert said[row["number"]].startswith(sentence)
        assert sentence in hunt.idea(row["number"]), row["number"]


def test_the_links_at_the_top_go_to_the_checks_and_the_map(six: Store) -> None:
    html = page.page_html(six)
    titles = {}
    for target in re.findall(r'<a href="#([^"]+)"', html[: html.index("<section")]):
        titles[target] = re.search(rf'<section id="{target}"><h2>(.*?)</h2>', html)[1]
    assert sorted(titles.values()) == ["The machine checks itself", "The map of what was searched"]


def test_one_error_marks_no_other_idea(six: Store) -> None:
    said = hunt.status()
    assert said.count("an error in its code") == 1
    assert "2. B (stocks): search +8.0% a year, second look +4.0%" in said


def test_5000_ideas_are_under_5_mb(six: Store) -> None:
    long = (
        "A reason of the usual length, which says who has to buy or sell and why he does so. " * 2
    )
    six.put([an_idea(f"idea {n} with a long name", "calm", why=long) for n in range(5000)], 1)
    html = page.page_html(six)
    assert len(rows_of(html)) == 5006
    assert len(html.encode()) < 5_000_000


def test_a_page_that_cannot_be_written_is_a_sentence(
    six: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(path, payload):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(page, "write_whole", full)
    assert page.write_page(six).startswith("The page of the hunt could not be written:")


# --- whole hunts -----------------------------------------------------------------------------


def no_verdict(text: str) -> None:
    words = f" {re.sub(r'[^a-z]+', ' ', text.lower())} "
    assert not [word for word in FORBIDDEN_WORDS if f" {word} " in words]


def test_the_page_of_a_market_without_skill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client: TestClient
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill())
    hunt.start("stocks", ["calm", "trend"])
    work.step()
    html = client.get(ADDRESS).text
    text = text_of(html)
    assert len(rows_of(html)) == 72
    numbers = [row[5] for row in rows_of(html) if row[5]]
    assert numbers
    assert all(float(number.rstrip("%")) > 10 for number in numbers)
    assert re.search(r"Of 100 hunts of this size, about \d+ would name an edge of Sharpe 1.2", text)
    assert "would also name something that is only luck" in text
    for name in ("12-month momentum", "calm markets", "little money traded"):
        assert re.search(rf"{name} [+-]\d+\.\d%", text), name
    assert "so a high number shows how much today's list flatters" in text
    no_verdict(text)


def test_the_page_of_a_planted_edge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    put_in_place(monkeypatch, tmp_path / "state", money_leads())
    monkeypatch.setattr("alpha_terminal.hunt.makers.TOSSES", 4)
    hunt.start("stocks", ["trend", "volume"])
    work.step()
    first = rows_of((hunt_folder() / "page.html").read_text())[0]
    assert "money traded" in first[1]
    assert float(first[5].removeprefix("under ").rstrip("%")) < 5


# --- its address and Home --------------------------------------------------------------------


def test_before_the_first_hunt_the_address_says_how_to_start(client: TestClient) -> None:
    res = client.get(ADDRESS)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "Hunt for edges in stocks." in res.text
    assert not hunt_folder().exists()


def test_while_the_first_hunt_works_the_address_says_how_far_it_is(client: TestClient) -> None:
    store = Store()
    assert "Hunt for edges in stocks." in client.get(ADDRESS).text  # a store without a hunt
    number = store.new_hunt(ground="stocks", state="searching", night=0)
    store.put([an_idea(name, "calm") for name in "ABCDE"], number)
    store.write_search([{"number": 1, "search_t": 1.0}, {"number": 2, "error": "KeyError: 'x'"}])
    at_work = (
        "The first hunt is at work: 2 of 5 ideas. This page comes at the end of its first step."
    )
    with filelock.FileLock(str(hunt_folder() / "step.lock")):
        assert at_work in text_of(client.get(ADDRESS).text)
    # One that does not work now says why, and not that it is at work.
    store.set_hunt(number, note="The edge hunt waits: <20% of the memory is free.")
    waits = text_of(client.get(ADDRESS).text)
    assert "The edge hunt waits: <20% of the memory is free." in waits
    assert "at work" not in waits
    store.set_hunt(number, state="stopped", note=None)
    stopped = text_of(client.get(ADDRESS).text)
    assert "2 of 5 ideas searched" in stopped
    assert "It was stopped; start it again and it goes on." in stopped


def a_run(number: int, **more: object) -> dict:
    row = {"run_index": number, "kind": "run", "market": "SPY|1d", "source": "engine"}
    return {**row, "script_hash": "ab" * 32, "readings": {}, "costs": {}, **more}


def test_a_hunt_is_one_line_on_home_and_pushes_no_run_off() -> None:
    def hunt_row(number: int, of: int, tries: int) -> dict:
        kind = "hunt" if tries else "hunt_look"
        more = {"kind": kind, "variants": tries, "options": {"hunt": of}, "source": "hunt"}
        return a_run(number, market="PANEL:stock|1d", **more)

    rows = [a_run(n) for n in range(1, 251)]
    rows += [hunt_row(250 + n, 1, 20) for n in range(1, 13)]
    rows += [a_run(262 + n) for n in range(1, 246)]
    rows += [hunt_row(507 + n, 2, 0 if n == 12 else 30) for n in range(1, 13)]
    assert len(rows) > MAX_RUNS
    frame = runs_frame(rows)
    hunts = frame[frame["k_hunt"] == 1]
    assert (len(frame), len(hunts)) == (497, 2)
    assert hunts["run"].tolist() == [262, 519]  # the newest number of each
    assert hunts["trials"].tolist() == [240, 330]
    assert (frame["kind"] == 1).sum() == 495
    assert frame["run"].is_monotonic_increasing
    # The rows it was given are as they were, and a hunt has no Notebook page.
    assert rows[250]["readings"] == {}
    assert sum(len(kept) for kept in group_ideas(rows).values()) == 495


def test_a_hunt_row_without_its_number_stays_a_row_of_its_own() -> None:
    frame = runs_frame([a_run(1, kind="hunt", variants=4), a_run(2)])
    assert frame["run"].tolist() == [1, 2]


def test_a_table_without_a_hunt_is_as_before() -> None:
    frame = runs_frame([a_run(1), a_run(2)])
    assert isinstance(frame, pd.DataFrame)
    assert frame["run"].tolist() == [1, 2]
