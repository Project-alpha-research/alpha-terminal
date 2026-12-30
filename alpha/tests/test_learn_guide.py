"""The guide names only what exists, and its pages and those of the lessons stay the owner's."""

from __future__ import annotations

import json
import re
from pathlib import Path

import lse_terminal
import pytest
from alpha_terminal import __file__ as package
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.daily_scan import _write_learn
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.home.brief import BRIEF_FOLDER
from alpha_terminal.launcher import build_app
from alpha_terminal.learn import guide, guides, lesson, lessons, pages, write_cards, write_pages
from alpha_terminal.notebook import REPORT_FOLDER
from alpha_terminal.reports.market_pages import RESEARCH_FOLDER
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

TEXT = guides.FILE.read_text(encoding="utf-8").strip()
HOME = Path(package).parents[2] / "widgets" / "home.json"
APP = Path(lse_terminal.__file__).parent / "ui" / "static" / "app.js"
IDS = [one.id for one in lessons.LESSONS]
HUNT_CHECK = Path(package).parents[2] / "docs" / "hunt-check.md"
# The way of an idea, by the ids of the tools: the guide holds the prompt of each.
WAY = (
    *("what-we-know", "trend", "setup-lab", "backtest", "explain"),
    *("find-ideas", "setup-scan", "panel-test"),
    *("setup-confirm", "sweep", "benchmarks", "walk-forward", "real-costs"),
    *("save-idea", "idea-story", "follow-idea", "followed-ideas"),
    *("hunt-start", "hunt-status", "hunt-idea"),
    *("next-check", "why-losing", "scan", "check-answer"),
)


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The ids of the lessons that were run."""
    found: list[str] = []
    real = lessons.lesson_text

    def counted(one: lessons.Lesson) -> str:
        found.append(one.id)
        return real(one)

    monkeypatch.setattr(lessons, "lesson_text", counted)
    return found


def stored(api: TerminalApi) -> dict[str, dict]:
    return {
        page["name"]: api.get(f"/api/notebooks/{page['id']}")
        for page in api.get("/api/notebooks")
        if page["folder"] == pages.FOLDER
    }


def test_every_prompt_of_the_guide_stands_in_the_tools() -> None:
    prompts = re.findall(r"^> (.+)$", TEXT, re.MULTILINE)
    assert set(prompts) <= {tool.prompt for tool in load_tools()}
    first = guides.parts(TEXT)[guides.FIRST_PROMPTS].split("\n")
    assert len(first) == 5 and all(line.startswith("> ") for line in first)


def test_the_guide_holds_a_prompt_for_each_step_of_the_way() -> None:
    prompts = re.findall(r"^> (.+)$", TEXT, re.MULTILINE)
    by_id = {tool.id: tool.prompt for tool in load_tools()}
    assert [step for step in WAY if by_id.get(step) not in prompts] == []


def test_the_guide_says_what_a_hunt_finds_and_misses_as_it_was_measured() -> None:
    page, said = HUNT_CHECK.read_text(encoding="utf-8"), guides.parts(TEXT)["Hunt for edges"]
    named, of = re.search(r"without any skill, (\d+) of (\d+) hunts", page).groups()
    assert f"{named} of {of} hunts named an idea" in said
    named, of = re.search(r"survivors without skill, (\d+) of (\d+) did", page).groups()
    assert f"{named} of {of} hunts named one that was not there" in said
    sizes = re.findall(
        r"^\| (\d\.\d+%) a day \| (\d+) \|(?:[^|]+\|){2} (\d+) \|", page, re.MULTILINE
    )
    assert len(sizes) == 3
    for size, hunts, found in sizes:
        assert re.search(rf"{re.escape(size)}(?: a day was named)? in {found} of {hunts}\b", said)


def test_the_guide_gives_the_two_blind_tests_with_their_poor_numbers() -> None:
    said = guides.parts(TEXT)["How well it finds edges"]
    rows = [[cell.strip() for cell in line.split("|")[1:-1]] for line in said.splitlines()]
    assert [row for row in rows if row][2:] == [
        ["Large edges found", "3 of 7", "5 of 7"],
        ["Middle edges found", "1 of 7", "3 of 7"],
        ["Small edges found", "0 of 6", "0 of 6"],
        ["Markets without an edge that were taken for one", "0 of 20", "1 of 20"],
        ["Rankings of shares: hidden ones found", "1 of 3", "2 of 3"],
        ["Rankings of shares: named where nothing is hidden", "0", "2"],
    ]
    table = [b for b in pages.guide_blocks() if b["text"].startswith("|")]
    assert [b.get("mono") for b in table] == [True]  # the page keeps its columns
    assert table[0]["w"] == 720


def test_the_guide_names_no_folder_of_the_notebook() -> None:
    # Their list shows no folders, so a page is known by its name.
    assert not [name for name in (REPORT_FOLDER, BRIEF_FOLDER, RESEARCH_FOLDER) if name in TEXT]
    assert not re.search(r"(?:\bin|folder) \**Learn\b", TEXT)


def test_every_page_and_board_of_the_guide_exists() -> None:
    board = json.loads(HOME.read_text(encoding="utf-8"))
    # Their page draws the second row of tabs from this list.
    tabs = set(re.findall(r'\{ id: "sub-ws-[\w-]+", label: "([^"]+)"', APP.read_text("utf-8")))
    exist = {
        "ALPHA",  # the button of the panel
        board["name"],
        *(widget["title"] for widget in board["widgets"]),
        *tabs,
        *(tool.group for tool in load_tools()),
        *(tool.name for tool in load_tools() if tool.call.startswith("page:")),
        pages.CARDS_PAGE,
    }
    named = set(re.findall(r"\*\*(.+?)\*\*", TEXT))
    assert {"Home", "NOTEBOOK", "Research runs"} <= named
    assert named <= exist


def test_the_guide_is_short_and_each_part_can_be_asked_for() -> None:
    assert len(TEXT.split("\n")) <= 130
    assert str(guide()) == guides.shown(TEXT) and len(str(guide())) < 3000
    found = guides.parts(TEXT)
    for heading, body in found.items():
        assert len(str(guide(heading))) < 3000
        assert str(guide(heading)) == str(guide(heading.upper())) == f"{heading}\n\n{body}"
    assert guide("reports").data["part"] == "How to read a report in five steps"
    assert guide("which books").data["part"] == "Books"
    assert all(f"- {heading}" in str(guide("asdf")) for heading in found)
    words = set(re.findall(r"[a-z]+", f"{TEXT} {guide('asdf')}".casefold()))
    assert not words & set(FORBIDDEN_WORDS)
    assert not ledger_path().exists()


def test_a_guide_that_is_too_long_shows_its_headings_and_the_first_prompts() -> None:
    said = guides.shown(TEXT + "\n" + "more words " * 200)
    assert len(said) < 3000
    assert all(f'print(guide("{heading}"))' in said for heading in guides.parts(TEXT))
    assert guides.parts(TEXT)[guides.FIRST_PROMPTS] in said


def test_each_lesson_has_its_own_entry_in_the_panel() -> None:
    entries = {tool.id: tool for tool in load_tools()}
    for name in IDS:
        assert f'lesson("{name}")' in entries[f"lesson-{name}"].prompt


def test_the_books_are_named_with_author_and_year() -> None:
    assert guides.parts(TEXT)["Books"].split("\n") == [
        "- Evidence-Based Technical Analysis (Aronson, 2006)",
        "- Systematic Trading (Carver, 2015)",
        "- Advances in Financial Machine Learning (López de Prado, 2018)",
        "- A Random Walk Down Wall Street (Malkiel, 1973)",
    ]


def test_two_writings_make_seven_pages_and_run_the_lessons_once(
    api: TerminalApi, ran: list[str]
) -> None:
    assert write_pages(api) == write_pages(api) == []
    assert ran == IDS
    found = stored(api)
    assert len(found) == 7
    assert "Guide to ALPHA" in found and "Lesson 4: Luck" in found
    # The page holds the text as it was printed, but for the last line: it says what to ask.
    blocks = found["Lesson 4: Luck"]["blocks"]
    taught, _, last = str(lesson("luck")).rpartition("\n")
    assert last.startswith("To go on: from alpha_terminal.learn import")
    assert "\n\n".join(block["text"] for block in blocks[:-1]) == taught
    assert blocks[-1]["text"].startswith("To go on, ask: ")
    assert [block["text"][:11] for block in blocks if block.get("mono")] == ["Rules tried"]
    said = " ".join(b["text"].replace("\n", " ") for b in found["Guide to ALPHA"]["blocks"])
    assert "**" not in said and "> " not in said
    for prompt in re.findall(r"^> (.+)$", TEXT, re.MULTILINE):
        assert prompt in said
    assert not ledger_path().exists()


def test_another_engine_or_another_file_runs_the_lessons_again(
    api: TerminalApi, ran: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_pages(api)
    monkeypatch.setattr(pages, "ENGINE_VERSION", pages.ENGINE_VERSION + 1)
    write_pages(api)
    write_pages(api)
    assert ran == IDS * 2
    changed = tmp_path / "guide.md"
    changed.write_text(TEXT.replace("## Books", "## Four books"), encoding="utf-8")
    monkeypatch.setattr(guides, "FILE", changed)
    write_pages(api)
    assert ran == IDS * 3
    found = stored(api)
    assert len(found) == 7
    assert "Four books" in [b["text"] for b in found["Guide to ALPHA"]["blocks"]]


def test_a_page_the_owner_changed_or_deleted_is_left_alone(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pages(api)
    found = stored(api)
    mine, gone = found["Lesson 3: Costs"], found["Lesson 4: Luck"]
    mine["blocks"][0]["text"] = "My own words"
    api.put(f"/api/notebooks/{mine['id']}", mine)
    api._send("DELETE", f"/api/notebooks/{gone['id']}")
    monkeypatch.setattr(pages, "ENGINE_VERSION", pages.ENGINE_VERSION + 1)
    monkeypatch.setattr(lessons, "lesson_text", lambda one: f"{one.title}\n\nAnother text")
    assert write_pages(api) == []
    found = stored(api)
    assert len(found) == 6 and "Lesson 4: Luck" not in found
    assert found["Lesson 3: Costs"]["blocks"][0]["text"] == "My own words"
    assert found["Lesson 5: Leaks"]["blocks"][1]["text"] == "Another text"


def test_a_lesson_that_raises_is_one_note_and_is_tried_again(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = lessons.lesson_text

    def broken(one: lessons.Lesson) -> str:
        if one.id == "costs":
            raise ValueError("no such column")
        return real(one)

    with monkeypatch.context() as patch:
        patch.setattr(lessons, "lesson_text", broken)
        notes = _write_learn(api)
    assert notes == [
        "Learn pages: The lesson costs did not finish (no such column); its page stays."
    ]
    assert len(stored(api)) == 1 + 6  # the cards, the guide and five lessons
    assert _write_learn(api) == []
    assert len(stored(api)) == 1 + 7


def test_a_terminal_that_is_gone_is_one_note(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*_: object) -> None:
        raise TerminalApiError("ALPHA Terminal does not answer.")

    monkeypatch.setattr(TerminalApi, "post", gone)
    assert _write_learn(api) == ["Learn pages: not written. ALPHA Terminal does not answer."]


def test_one_lesson_as_a_page(api: TerminalApi) -> None:
    where = "Open Workspace, Notebook, Lesson 4: Luck."
    said = str(lesson("luck", as_page=True, api=api))
    assert said == f"{lesson('luck')}\n{where}"
    assert list(stored(api)) == ["Lesson 4: Luck"]
    # The scan finds that page and writes no second one.
    write_pages(api)
    write_cards(api)
    assert len(stored(api)) == 8
    page = stored(api)["Lesson 4: Luck"]
    api._send("DELETE", f"/api/notebooks/{page['id']}")
    assert "Lesson 4: Luck" not in stored(api)


def test_a_page_that_cannot_be_written_says_so_below_the_lesson(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*_: object) -> None:
        raise TerminalApiError("ALPHA Terminal does not answer.")

    monkeypatch.setattr(TerminalApi, "post", gone)
    said = str(lesson("luck", as_page=True, api=api))
    assert said.startswith("Luck\n")
    assert said.endswith("The page was not written. ALPHA Terminal does not answer.")
