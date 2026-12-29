"""Our Notebook pages can be found and read: no folder names, 720 wide, and no Python.

Their list of pages draws no folder, and beside the open assistant about 720 of a page can be seen.
The pages are written and read back through the terminal's own notebook routes.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import __file__ as package
from alpha_terminal import other_sessions
from alpha_terminal.home.brief import BRIEF_FOLDER
from alpha_terminal.launcher import build_app
from alpha_terminal.learn import card_for, lesson, pages
from alpha_terminal.learn.lessons import LESSONS, find
from alpha_terminal.notebook import REPORT_FOLDER
from alpha_terminal.reports.market_pages import RESEARCH_FOLDER
from alpha_terminal.setup_lab import confirm_setup, show_setup
from alpha_terminal.setup_lab.page_lines import setup_tables
from alpha_terminal.setup_lab.report import percent
from alpha_terminal.shapes import find_report, mine_report
from alpha_terminal.shapes.find_shape import take_stretch
from alpha_terminal.shapes.groups import Groups
from alpha_terminal.shapes.mined import Mined
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

ROOT = Path(package).parent
FOLDERS = {"ALPHA reports", "ALPHA briefs", "ALPHA research", "ALPHA guide", "Learn"}
# "Learn" is also a group of the panel, and "ALPHA research rules" is the heading in USER.md.
NAMED = re.compile(
    r"ALPHA (?:reports|briefs|guide)|ALPHA research(?! rules)|[Ff]older \W*Learn|Notebook\W+Learn"
)
START = 1577836800  # 2020-01-01
DAY = 86400


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def only_page(api: TerminalApi) -> dict:
    (listed,) = api.get("/api/notebooks")
    return api.get(f"/api/notebooks/{listed['id']}")


def texts(page: dict) -> list[dict]:
    return [block for block in page["blocks"] if block["type"] == "text"]


def fits(blocks: list[dict]) -> None:
    """Each text can be seen whole beside the assistant."""
    assert {block["w"] for block in blocks} == {720}
    typed = [line for block in blocks if block.get("mono") for line in block["text"].split("\n")]
    assert max(map(len, typed), default=0) <= 83


def market(count: int = 700) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.01, count)))
    opened = np.r_[close[:1], close[:-1]]
    high, low = np.maximum(opened, close) * 1.001, np.minimum(opened, close) * 0.999
    ts = START + DAY * np.arange(count)
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    return pd.DataFrame({"ts": ts, **prices})


# --- the names of the folders --------------------------------------------------------------------


def _said(path: Path) -> list[str]:
    """The texts of a module without its docstrings; a folder put into a text by its name counts."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skipped = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    stored = {
        id(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value in FOLDERS
    }
    found = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skipped | stored
    ]
    names = [
        node.value.id
        for node in ast.walk(tree)
        if isinstance(node, ast.FormattedValue)
        and isinstance(node.value, ast.Name)
        and node.value.id.endswith("FOLDER")
    ]
    if names:
        held = vars(importlib.import_module(".".join(path.relative_to(ROOT.parent).parts)[:-3]))
        found += [str(held.get(name, "")) for name in names if held.get(name) in FOLDERS]
    return found


def test_no_text_for_the_owner_names_a_folder_of_the_notebook() -> None:
    kept = {REPORT_FOLDER, BRIEF_FOLDER, RESEARCH_FOLDER, other_sessions.FOLDER, pages.FOLDER}
    assert kept == FOLDERS
    files = [path for kind in ("py", "md", "toml") for path in ROOT.rglob(f"*.{kind}")]
    assert len(files) > 400
    wrong = []
    for path in files:
        said = _said(path) if path.suffix == ".py" else [path.read_text(encoding="utf-8")]
        wrong += [(path.name, text[:80]) for text in said if NAMED.search(text)]
    assert wrong == []


def test_the_guide_says_how_to_know_a_page() -> None:
    text = (ROOT / "learn" / "guide.md").read_text(encoding="utf-8")
    for name in ('"Home brief"', '"Lesson 1" to "Lesson 6"', '"Reading a result"', "its market"):
        assert name in text


# --- a page fits beside the assistant ------------------------------------------------------------


def test_the_page_on_other_sessions_fits_and_its_command_is_whole(api: TerminalApi) -> None:
    said = other_sessions.page(as_page=True, api=api)
    assert said.endswith("Open Workspace, Notebook, Use ALPHA from another Claude session.")
    page = only_page(api)
    assert page["folder"] == "ALPHA guide"
    blocks = texts(page)
    fits(blocks)
    typed = [line for b in blocks if b.get("mono") for line in b["text"].split("\n")]
    command = "claude mcp add --transport http --scope user alpha http://127.0.0.1:7787/mcp"
    assert command in [line.strip() for line in typed]
    paste = "from alpha_terminal.other_sessions import rules; print(rules())"
    assert any(paste in line for line in typed)
    # Prose is wrapped by their page, so a sentence holds none of our line breaks.
    prose = [block["text"] for block in blocks if not block.get("mono")]
    assert any("with the same tools as the assistant in its panel." in text for text in prose)
    # The question is one line, and the import stands under it.
    at = prose.index("- What happened in SPY after three down days in a row?")
    under = blocks[blocks.index(next(b for b in blocks if b["text"] == prose[at])) + 1]
    assert under["mono"] is True
    assert under["text"] == "from alpha_terminal.setup_lab import setup_lab"
    assert "- What happened in SPY after three down days in a row? from alpha_terminal" in said


def find_data(count: int) -> dict:
    part = {"n": count, "difference": 0.01, "range": (-0.01, 0.03), "blocks": 12}
    row = {"n": count, "not_over": 0, "mean": 0.02, "up": 9, "usual_up": 0.5, "open_then": 0}
    finds = [
        {
            "symbol": "LONGNAME/USD",
            "start": 10 * n,
            "end": 10 * n + 23,
            "from": START + 10 * n * DAY,
            "to": START + (10 * n + 23) * DAY,
            "likeness": 0.95,
            "move": -0.123,
            "after": dict.fromkeys((5, 10, 20, 60), -0.101),
        }
        for n in range(count)
    ]
    return {
        "symbol": "RIVER",
        "from": "2021-01-01",
        "to": "2021-01-24",
        "group": "all",
        "count": 24,
        "move": 0.05,
        "searched": 5000,
        "markets": 12,
        "left_out": {},
        "said": [],
        "finds": finds,
        "level": 0.93,
        "same_days": 0,
        "rows": {h: {**row, "whole": part, "known": part, "later": part} for h in (5, 10, 20, 60)},
        "commission_pct": 0.1,
        "commission_from": "default",
        "last_day": "2026-12-28",
        "notes": [],
        "recorded": "Recorded as run 1, counted as 4 tries.",
        "page": "",
    }


@pytest.mark.parametrize(
    ("count", "older"),
    [(30, "18 older finds are not in this list."), (13, "1 older find is not in this list.")],
)
def test_the_page_of_a_shape_search_fits_and_holds_no_python(
    api: TerminalApi, count: int, older: str
) -> None:
    data, bars = find_data(count), market()
    stretch = take_stretch(bars, "RIVER", "2021-01-01", "2021-01-24")
    where = find_report.write_page(api, data, stretch, lambda _symbol: bars)
    page = only_page(api)
    assert where == f"Open Workspace, Notebook, {page['name']}."
    assert page["folder"] == "ALPHA reports"
    fits(texts(page))
    said = "\n".join(block["text"] for block in texts(page))
    assert older in said and ".data" not in said
    listed = [b["text"] for b in texts(page) if b.get("mono")]
    assert len(listed) == 1 and listed[0].count("LONGNAME/USD") == 12
    assert "Recorded as run 1, counted as 4 tries." in said
    assert "in .data['finds']" in find_report.render(data)


def test_the_page_that_asks_what_was_meant_fits(api: TerminalApi) -> None:
    rules = {
        "a close far below the last close of the day before": lambda d: d.close < d.close.shift(1),
        "a busy day": lambda d: d.volume > 1,
    }
    said = confirm_setup(rules, market(), symbol="SPY", name="Down", warmup=1, api=api)
    assert "Open Workspace, Notebook, Is this what you meant? Down on SPY." in said
    page = only_page(api)
    assert page["folder"] == "ALPHA reports"
    fits(texts(page))


@pytest.mark.parametrize("group", ["all", "crypto-wide"])
def test_the_page_of_mined_shapes_lists_every_group_and_holds_no_python(group: str) -> None:
    part = {"matches": 12345, "difference": -0.1234, "range": (-0.1567, 0.1234), "blocks": 1234}
    rows = [{"group": g, "training": part, "unseen": part} for g in range(40)]
    centers = np.tile([1.0, -1.0, 1.0, -1.0, 1.0], (40, 1))
    mined = Mined(Groups(centers, 0.21), START, rows, 324, {}, 500_000)
    wide = group == "crypto-wide"
    facts = {"group": group, "window": 24, "horizon": 10, "commission_pct": 0.1, "wide": wide}
    jump = {"symbol": "RIVER/USD", "size": 2.0, "day": "2021-03-04", "open_on": ""}
    facts |= {"faults": {"jump": [jump], "gap": []}}
    facts |= {"commission_from": "default", "bars_from": START, "bars_to": START + DAY}
    data = mine_report.answer_data(mined, {**facts, "notes": [], "recorded": "", "page": ""})
    printed = " ".join(mine_report.render(data).split())
    assert "all are in .data" in printed
    assert ("The markets are named in .data." in printed) == wide
    blocks = mine_report.page_blocks(data, "Shapes")
    said = "\n".join(block.get("text", "") for block in blocks)
    assert ".data" not in said
    assert "40 groups were made and all are shown." in " ".join(said.split())
    assert "RIVER/USD (+200% on 2021-03-04)" in " ".join(said.split())
    assert len(re.findall(r"^\d+ up, |^\d+ down, ", said, re.MULTILINE)) == 40


# --- the lessons, a drawn setup and two small figures --------------------------------------------


@pytest.mark.parametrize("one", LESSONS, ids=lambda one: one.id)
def test_a_lesson_page_ends_with_what_to_say(api: TerminalApi, one) -> None:
    printed = str(lesson(one.id, as_page=True, api=api))
    assert printed.split("\n")[-2].startswith("To go on: from alpha_terminal.learn import")
    blocks = texts(only_page(api))
    said = "\n".join(block["text"] for block in blocks)
    assert "import" not in said and "print(" not in said
    last = re.fullmatch(
        r'To go on, ask: "Explain (the .+) on my last run\." or "Give me the lesson on (.+)\."',
        blocks[-1]["text"].split("\n")[-1],
    )
    # What the owner is told to say finds the card and the lesson.
    assert card_for(last[1]).id == one.card
    assert find(last[2]) == LESSONS[(LESSONS.index(one) + 1) % len(LESSONS)]


def test_the_words_at_the_end_of_the_lesson_on_luck(api: TerminalApi) -> None:
    lesson("luck", as_page=True, api=api)
    assert texts(only_page(api))[-1]["text"] == (
        'To go on, ask: "Explain the deflated Sharpe on my last run." '
        'or "Give me the lesson on leaks."'
    )


def test_the_last_lesson_names_the_first(api: TerminalApi) -> None:
    lesson("trends", as_page=True, api=api)
    assert '"Give me the lesson on missing data."' in texts(only_page(api))[-1]["text"]


def test_the_page_of_a_drawn_setup_begins_with_its_name(api: TerminalApi) -> None:
    ids = []
    for _ in range(2):
        said = show_setup(
            market(),
            lambda df: (df.close.diff() < 0).rolling(3).sum() == 3,
            symbol="SPY",
            name="Three down days",
            api=api,
        )
        assert "Open Workspace, Notebook, Setup: Three down days on SPY.\n" in said
        page = only_page(api)
        ids.append(page["id"])
    first = page["blocks"][0]
    assert (first["text"], first["size"], first["bold"]) == (
        "Setup: Three down days on SPY",
        28,
        True,
    )
    assert ids[0] == ids[1]


def test_a_small_loss_is_no_minus_zero() -> None:
    assert percent(-0.00003) == "+0.00%"
    assert percent(-0.0001) == "-0.01%"


def test_one_bar_is_one_bar() -> None:
    part = {"mean": 0.01, "n": 2}
    row = {"n": 4, "mean": 0.01, "median": 0.01, "random_mean": 0.0, "diff": 0.01, "range": None}
    row |= {"share_gain": 0.5, "earlier": part, "recent": part}
    split = setup_tables({"1": row, "3": row})[-1].text.split("\n")
    assert split[1].startswith("1 bar ") and split[2].startswith("3 bars ")
