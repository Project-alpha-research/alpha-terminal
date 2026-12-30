"""The owner's private shelf: reading it, finding and running from it, adding to it, and the check
that nothing of it is in the public folder.

Every page here is made up. A real page of the owner never comes into this repository.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import alpha_terminal.setup_lab.load as load_module
import httpx
import numpy as np
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas import shelf_add
from alpha_terminal.ideas.find import find_ideas, run_idea
from alpha_terminal.ideas.library import PUBLISHED_DIR, find_record, load_records
from alpha_terminal.ideas.shelf import load_shelf, shelf
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

ROOT = Path(__file__).resolve().parents[2]
EMPTY = "The shelf is empty. Run alpha-terminal add-shelf <folder>."
CLEAN = "0 sentences of the shelf are in the public folder."
ENDING = (
    "The pages are in your workspace. LSE's own assistant runs on LSE's servers; "
    "if you choose it, it can read them there."
)
PLANT = "Made-up purple bars always turn around on the third Tuesday"
FLAG_LINE = (
    "You studied this before: Do made-up flags work? Not in this made-up test. (2001 to 2002)"
)

CREATOR = """id = "{id}"
name = "{name}"
teaches = ["{teaches}", "Second made-up lesson."]
how_sure = "Read twice."
corrected = [{{ claim = "Gaps always fill.", correct = "Some gaps stay open." }}]
gaps = ["No exit is stated."]
sources = ["A made-up book"]
"""
STUDY = """id = "{id}"
question = "{question}"
result = "{result}"
dates = "2001 to 2002"
markets = "Two made-up markets"
tried = ["Three made-up exits."]
limits = ["Only a few cases."]
topics = ["{topic}"]
where = "/made/up"
"""
IDEA = """id = "{id}"
name = "{name}"
market = "us-equities"
idea = "Made-up idea."
mechanism_claimed = "None."
data_needed = ["daily prices"]
direction = "long"
holding_clock = "days"
decay_evidence = "none"
can_test_today = "yes - daily bars."
tier = "private"
{more}
[source]
authors = "Teacher"
title = "T"
venue = "V"
url = "https://example.org"
"""
RUN = """
[run]
rule = "{rule}"
differs = "our version"
run_with = "setup_lab"
data_held = "yes"
data_note = "n"
markets = ["SPY"]
horizon = 5
code = '''
def rule(df):
    return df.close > df.close.shift(1)
'''
"""


def pages() -> dict[str, str]:
    return {
        "creators/teacher-a": CREATOR.format(id="teacher-a", name="Teacher A", teaches=PLANT + "."),
        "creators/teacher-b": CREATOR.format(id="teacher-b", name="Teacher B", teaches="Wait."),
        "studies/flags": STUDY.format(
            id="flags",
            question="Do made-up flags work?",
            result="Not in this made-up test.",
            topic="flag",
        ),
        "studies/gaps": STUDY.format(
            id="gaps", question="Do gaps close?", result="Half of them.", topic="opening gap"
        ),
        "ideas/up-day": IDEA.format(
            id="up-day", name="Up day", more='creator = "teacher-a"\nstudy = "gaps"'
        )
        + RUN.format(rule="Buy after a higher close."),
        "ideas/pole": IDEA.format(id="pole", name="Pole", more='creator = "teacher-a"')
        + RUN.format(rule="Buy the first Flag after a pole."),
        "ideas/quiet": IDEA.format(id="quiet", name="Quiet", more='creator = "teacher-b"'),
    }


def put(folder: Path, made: dict[str, str]) -> Path:
    for name, text in made.items():
        path = folder / f"{name}.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder


def ids(text: str) -> list[str]:
    return re.findall(r"^([a-z0-9-]+) \| ", text, flags=re.MULTILINE)


@pytest.fixture
def full(state: Path) -> Path:
    return put(state / "shelf", pages())


@pytest.fixture
def one_market(monkeypatch: pytest.MonkeyPatch) -> None:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, 600)))
    candles = [
        [1577836800 + i * 86400, c, c * 1.002, c * 0.998, c, 1000.0] for i, c in enumerate(close)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"candles": candles})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    monkeypatch.setattr(load_module, "TerminalApi", fake)


# --- shelf -----------------------------------------------------------------------------------


def test_without_a_folder_every_call_answers_as_before() -> None:
    assert shelf() == shelf("teacher a") == EMPTY
    assert "studied" not in find_ideas("flag")
    assert set(ids(find_ideas(limit=50))) <= {r.id for r in load_records()}
    assert run_idea("up-day") == ("No library record named up-day. Use find_ideas to search.")
    assert find_ideas(creator="teacher a") == EMPTY


def test_a_private_id_comes_before_the_name_of_a_library_record(state: Path, one_market) -> None:
    assert find_record("customermomentum").id == "osap-customermomentum"
    page = IDEA.format(id="customermomentum", name="My own", more="")
    put(state / "shelf", {"ideas/customermomentum": page + RUN.format(rule="My own rule.")})
    assert "My own rule." in run_idea("customermomentum", symbol="SPY")


@pytest.mark.parametrize("name", ["teacher a", "teacher-a", "CHER A", " Teacher  A "])
def test_a_creator_page_by_any_part_of_its_name(full: Path, name: str) -> None:
    text = shelf(name)
    for part in (
        "Teacher A",
        PLANT,
        "Second made-up lesson.",
        "Read twice.",
        "Gaps always fill.",
        "Some gaps stay open.",
        "No exit is stated.",
        "up-day (not tested)",
        "pole (not tested)",
    ):
        assert part in text
    assert "quiet" not in text


def test_a_study_page(full: Path) -> None:
    text = shelf("made-up flags")
    for part in (
        "Do made-up flags work?",
        "Not in this made-up test.",
        "Three made-up exits.",
        "Only a few cases.",
    ):
        assert part in text


def test_more_than_one_match_and_no_text_give_a_list(full: Path) -> None:
    several = shelf("teacher")
    assert "teacher-a" in several
    assert "teacher-b" in several
    assert "Read twice." not in several
    everything = shelf()
    assert len(everything.splitlines()) == 7
    assert all(name.split("/")[1] in everything for name in pages())
    assert "No page of the shelf" in shelf("nobody")
    assert read_rows() == []


def test_a_long_page_loses_whole_sentences_of_its_longest_list(full: Path) -> None:
    lessons = [f"Made-up lesson number {n} ends here." for n in range(200)]
    text = pages()["creators/teacher-a"].replace(
        f'"{PLANT}."', ", ".join(f'"{x}"' for x in lessons)
    )
    put(full, {"creators/teacher-a": text})
    page = shelf("teacher a")
    assert len(page) < 3000
    shown = re.findall(r"^- (Made-up lesson number \d+ ends here\.)$", page, flags=re.MULTILINE)
    assert shown == lessons[: len(shown)]
    assert 20 < len(shown) < 200
    assert f"{201 - len(shown)} more" in page  # with the page's second lesson
    assert "No exit is stated." in page


def test_a_damaged_file_hides_no_other_page(full: Path) -> None:
    (full / "creators" / "broken.toml").write_text("id = ", encoding="utf-8")
    (full / "studies" / "latin.toml").write_bytes(b'id = "\xe9"')
    found = load_shelf()
    assert (len(found.creators), len(found.studies), len(found.ideas)) == (2, 2, 3)
    assert ["creators/broken.toml" in x for x in found.problems] == [True, False]
    for text in (shelf(), shelf("teacher a"), find_ideas("teacher a")):
        assert "creators/broken.toml" in text
        assert "Teacher A" in text or "pole" in text


# --- the record ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [('tier = "private"', 'tier = "checked"\nyear_published = 2001'), ('tier = "private"\n', "")],
)
def test_only_a_private_record_stands_on_the_shelf(full: Path, old: str, new: str) -> None:
    put(full, {"ideas/quiet": pages()["ideas/quiet"].replace(old, new)})
    assert "ideas/quiet.toml" in load_shelf().problems[0]


def test_an_idea_with_the_id_of_a_library_record_is_a_problem(full: Path) -> None:
    put(full, {"ideas/accruals": IDEA.format(id="accruals", name="X", more="")})
    found = load_shelf()
    assert "accruals" not in {r.id for r in found.ideas}
    assert "ideas/accruals.toml" in found.problems[0]


def test_the_library_never_reads_the_shelf(full: Path) -> None:
    files = len(list(PUBLISHED_DIR.glob("*.toml")))
    counts = [len(load_records(t)) for t in ("checked", "imported", "all")]
    assert counts == [files, 212, files + 212]


# --- find_ideas and run_idea -----------------------------------------------------------------


def test_the_ideas_of_one_teacher(full: Path, one_market) -> None:
    assert ids(find_ideas(creator="teacher a")) == ["pole", "up-day"]
    assert ids(find_ideas("teacher a")) == ["pole", "up-day"]
    assert ids(find_ideas("Teacher A, higher close")) == ["up-day"]
    assert ids(find_ideas(creator="TEACHER-B")) == ["quiet"]
    assert "No teacher" in find_ideas(creator="nobody")
    assert read_rows() == []
    run_idea("up-day")
    assert ids(find_ideas(creator="teacher a", tested=False)) == ["pole"]
    assert "up-day (tested: run 1 on " in shelf("teacher a")


def test_a_topic_in_the_text_puts_the_study_first(full: Path) -> None:
    assert find_ideas("a FLAG in crypto").splitlines()[0] == FLAG_LINE
    assert "You studied" in find_ideas("Opening  gap")
    assert "You studied" not in find_ideas("flagged")
    assert "You studied" not in find_ideas("opening of a gap")
    assert "You studied" not in find_ideas("momentum")


def test_a_topic_in_the_rule_of_a_listed_idea_puts_the_study_first(full: Path) -> None:
    text = find_ideas(creator="teacher a")
    assert text.splitlines()[0] == FLAG_LINE
    assert text.count("You studied") == 1
    assert "You studied" not in find_ideas(creator="teacher a", limit=0)


def test_at_most_three_studies_then_a_count(full: Path) -> None:
    made = {
        f"studies/s{n}": STUDY.format(
            id=f"s{n}", question=f"Q{n}?", result="Long. " * 400, topic="flag"
        )
        for n in range(4)
    }
    put(full, made)
    lines = find_ideas("flag").splitlines()
    assert [x.startswith("You studied this before: ") for x in lines[:4]] == [True] * 3 + [False]
    assert lines[3].startswith("2 more")
    assert len(find_ideas("flag")) < 3000


def test_a_private_idea_runs_under_the_line_of_its_study(full: Path, one_market) -> None:
    text = run_idea("up-day")
    assert text.startswith("You studied this before: Do gaps close? Half of them. (2001 to 2002)\n")
    assert text.index("You studied") < text.index("Rule: Buy after") < text.index("Setup Lab: SPY")
    assert len(text) < 3000
    assert len(read_rows()) == 1
    assert "You studied" not in run_idea("pole")
    assert run_idea("quiet").startswith("This idea has no code yet.")


def test_a_private_idea_runs_with_the_old_and_the_new_place_of_the_calendar(
    state: Path, one_market
) -> None:
    """No change of ours can rewrite a page of the owner's shelf."""
    page = IDEA.format(id="my-first-day", name="My first day", more="")
    page += RUN.format(rule="Buy for a Monday.")
    said = {}
    for folder in ("research", "markets"):
        code = page.replace(
            "def rule(df):\n    return df.close > df.close.shift(1)",
            f"from alpha_terminal.{folder}.us_calendar import next_session\n\n"
            "def rule(df):\n    return next_session(df).day_of_week == 0",
        )
        assert folder in code
        put(state / "shelf", {"ideas/my-first-day": code})
        said[folder] = run_idea("my-first-day").splitlines()
    assert any("Setup Lab: SPY" in line for line in said["research"])
    # Only the last line, on the tries, differs: the second run is the same look as the first.
    assert said["research"][:-1] == said["markets"][:-1]
    assert "The same look as run 1, so no new try (run 2)." in said["markets"][-1]


# --- add-shelf -------------------------------------------------------------------------------


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> TerminalApi:
    real = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: real)
    monkeypatch.setattr(real, "close", lambda: None)
    return real


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small git folder that stands for the program's own."""
    folder = tmp_path / "program"
    folder.mkdir()
    (folder / "notes.md").write_text("Nothing of the shelf.\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    subprocess.run(["git", "add", "."], cwd=folder, check=True)
    monkeypatch.setattr(shelf_add, "CHECKOUT", folder)
    return folder


def test_add_shelf_copies_the_pages_and_keeps_what_exists(
    api: TerminalApi, checkout: Path, tmp_path: Path, state: Path, capsys
) -> None:
    source = put(tmp_path / "mine", pages())
    assert main(["add-shelf", str(source)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "7 written, 0 updated, 0 kept" in out[0]
    assert out[-2:] == [CLEAN, ENDING]
    for name, text in pages().items():
        assert (state / "shelf" / f"{name}.toml").read_text(encoding="utf-8") == text
    listed = {f["path"] for f in api.get("/api/ws-files")["files"]}
    assert {f"alpha-shelf/{name}.md" for name in pages()} <= listed

    def read(name: str) -> str:
        return api.get("/api/ws-files/read", {"path": f"alpha-shelf/{name}.md"})["content"]

    creator = read("creators/teacher-a")
    assert creator.startswith("# Teacher A\n")
    assert PLANT in creator
    assert "A made-up book" in creator
    idea = read("ideas/up-day")
    assert "hand-checked" not in idea
    assert "teacher-a" in idea

    api.post("/api/ws-files/write", {"path": "alpha-shelf/studies/gaps.md", "content": "mine"})
    assert main(["add-shelf", str(source)]) == 0
    assert "0 written, 0 updated, 7 kept, 1 of them changed by you" in capsys.readouterr().out
    assert read("studies/gaps") == "mine"
    assert main(["add-shelf", str(source), "--refresh"]) == 0
    assert "7 written, 0 updated, 0 kept" in capsys.readouterr().out
    assert "Do gaps close?" in read("studies/gaps")

    api.post("/api/ws-files/write", {"path": "alpha-shelf/ideas/pole.md", "content": "mine"})
    newer = {n: pages()[n].replace("Made-up idea.", "Newer idea.") for n in pages()}
    assert main(["add-shelf", str(put(source, newer))]) == 0
    assert "0 written, 2 updated, 5 kept, 1 of them" in capsys.readouterr().out
    assert "Newer idea." in read("ideas/up-day")
    assert read("ideas/pole") == "mine"


@pytest.mark.parametrize(
    ("name", "text", "said"),
    [
        ("studies/gaps", pages()["studies/gaps"] + "typo = 1\n", "typo"),
        ("ideas/accruals", IDEA.format(id="accruals", name="X", more=""), "library"),
        ("ideas/quiet", IDEA.format(id="quiet", name="X", more='creator = "gone"'), "gone"),
        ("ideas/quiet", IDEA.format(id="quiet", name="X", more='study = "gone"'), "gone"),
    ],
)
def test_one_wrong_file_and_nothing_is_added(
    api: TerminalApi, checkout: Path, tmp_path: Path, state: Path, capsys, name, text, said
) -> None:
    source = put(tmp_path / "mine", {**pages(), name: text})
    assert main(["add-shelf", str(source)]) == 1
    err = capsys.readouterr().err
    assert f"{name}.toml" in err
    assert said in err
    assert not (state / "shelf").exists()
    assert not [f for f in api.get("/api/ws-files")["files"] if "alpha-shelf" in f["path"]]


def test_an_idea_may_name_a_page_that_is_on_the_shelf_already(
    api: TerminalApi, checkout: Path, tmp_path: Path, full: Path
) -> None:
    more = IDEA.format(id="later", name="Later", more='creator = "teacher-a"')
    assert main(["add-shelf", str(put(tmp_path / "mine", {"ideas/later": more}))]) == 0
    assert "later" in ids(find_ideas(creator="teacher a"))


def test_the_public_folder_is_not_accepted(
    api: TerminalApi, checkout: Path, tmp_path: Path, state: Path, monkeypatch, capsys
) -> None:
    said = "Keep these pages outside the program's folder: it is public.\n"
    assert main(["add-shelf", str(put(checkout / "mine", pages()))]) == 1
    assert capsys.readouterr().err == said
    assert not (state / "shelf").exists()
    # The shelf itself would be public too when the state folder is in the checkout.
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(checkout / "state"))
    assert main(["add-shelf", str(put(tmp_path / "mine", pages()))]) == 1
    assert capsys.readouterr().err == said


def test_a_folder_without_pages_and_a_silent_terminal_add_nothing(
    checkout: Path, tmp_path: Path, state: Path, capsys
) -> None:
    assert main(["add-shelf", str(tmp_path / "gone")]) == 1
    assert "gone" in capsys.readouterr().err
    source = put(tmp_path / "mine", pages())
    assert main(["add-shelf", str(source), "--url", "http://127.0.0.1:9"]) == 1
    assert "does not answer" in capsys.readouterr().err
    assert not (state / "shelf").exists()


# --- the privacy check -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"Before. {PLANT}. After.",
        f"Before. {PLANT.upper().replace(' ', '   ')}. After.",
        "x = 1\n# " + PLANT.replace(" turn ", " turn\n# ") + "\n",
    ],
    ids=["as it is", "spaces and capitals", "over two comment lines"],
)
def test_a_planted_sentence_is_found_and_not_repeated(
    full: Path, checkout: Path, capsys, text: str
) -> None:
    assert main(["check-shelf"]) == 0
    assert capsys.readouterr().out == CLEAN + "\n"
    (checkout / "notes.md").write_text(text, encoding="utf-8")
    assert main(["check-shelf"]) == 1
    out = capsys.readouterr().out
    assert "notes.md" in out
    assert "teacher-a" in out
    assert "purple" not in out.lower()


def test_sources_code_and_short_sentences_are_not_looked_for(
    full: Path, checkout: Path, capsys
) -> None:
    code = "return df.close > df.close.shift(1) and df.close > 0"
    text = pages()
    text["creators/teacher-a"] = text["creators/teacher-a"].replace(
        "A made-up book", "A made-up book with a title of more than forty letters"
    )
    text["ideas/up-day"] = text["ideas/up-day"].replace("return df.close > df.close.shift(1)", code)
    put(full, text)
    (checkout / "notes.md").write_text(
        f"{code}\nA made-up book with a title of more than forty letters\nRead twice.\n",
        encoding="utf-8",
    )
    assert main(["check-shelf"]) == 0
    assert capsys.readouterr().out == CLEAN + "\n"


def test_what_could_not_be_checked_is_said(
    full: Path, checkout: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    (full / "creators" / "broken.toml").write_text("id = ", encoding="utf-8")
    assert main(["check-shelf"]) == 1
    assert "creators/broken.toml" in capsys.readouterr().out
    monkeypatch.setattr(shelf_add, "CHECKOUT", tmp_path)
    main(["check-shelf"])
    out = capsys.readouterr().out
    assert "Not checked: this is not a git folder." in out
    assert CLEAN not in out


def test_this_repository_holds_no_private_page() -> None:
    private = re.compile(r"""^\s*tier\s*=\s*["']private["']""", re.MULTILINE)
    skipped = {".git", ".venv", "node_modules", "worktrees", "__pycache__"}
    for folder, inner, files in os.walk(ROOT):
        inner[:] = [name for name in inner if name not in skipped]
        here = Path(folder)
        if here.name == "shelf":
            assert not list(here.rglob("*.toml")), here
        if not here.is_relative_to(ROOT / "alpha") or here.is_relative_to(ROOT / "alpha/tests"):
            continue
        for name in files:
            text = (here / name).read_text(encoding="utf-8", errors="ignore")
            assert not private.search(text), here / name
