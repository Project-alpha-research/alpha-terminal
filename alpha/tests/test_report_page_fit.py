"""The report page can be read whole: nothing is cut off, nothing overlaps, and it is short.

Their page hides what does not fit in a block, and its wheel zooms, so a long page cannot be read.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.learn import card_for
from alpha_terminal.reports.labels import READING_LABELS
from alpha_terminal.reports.page import ASK_LINE, idea_document

MANY = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, 390, 7)]'
NOTES = [
    "Some figures are not defined (too few bars); they are shown as 0.",
    "Side datasets were not cut for the look-ahead check.",
    "The Sharpe range is not computed: fewer than three returns, or returns that do not vary. "
    "It is shown as not defined.",
    "The commission was raised to $5.",
    "Only 12 periods: its numbers say little.",
]


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def row(walk400: pd.DataFrame) -> dict:
    """A recorded run that has every reading we name, and five notes joined as the engine does."""
    AlphaEngine().run(MANY, walk400, "TEST", "1d", {})
    (made,) = read_rows()
    readings = {**dict.fromkeys(READING_LABELS, 7.25), **made["readings"]}
    return {**made, "readings": {**readings, "alphaZed": "new", "alphaNotes": "; ".join(NOTES)}}


@pytest.fixture
def blocks(row: dict) -> list[dict]:
    return idea_document("Idea", [row])


def starting(blocks: list[dict], text: str) -> dict:
    return next(b for b in blocks if b.get("text", "").startswith(text))


def under(blocks: list[dict], heading: str) -> dict:
    return blocks[blocks.index(starting(blocks, heading)) + 1]


def test_the_page_is_short_and_no_block_is_on_another(blocks: list[dict]) -> None:
    assert len(blocks) <= 45
    assert len({b["id"] for b in blocks}) == len(blocks)
    assert max(b["y"] + b["h"] for b in blocks) < 2600
    for i, a in enumerate(blocks):
        for b in blocks[i + 1 :]:
            apart = a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"]
            assert apart or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"]


def test_every_text_fits_in_its_block(blocks: list[dict]) -> None:
    for block in (b for b in blocks if b["type"] == "text"):
        typed = block["text"].split("\n")
        if block.get("mono"):
            assert max(map(len, typed)) * 0.61 * block["size"] <= block["w"]
            assert len(typed) * block["size"] * 1.5 <= block["h"]
        else:
            chars = int(block["w"] / (0.55 * block["size"]))
            lines = sum(len(textwrap.wrap(line, chars)) or 1 for line in typed)
            assert lines * block["size"] * 1.45 <= block["h"], block["text"]


def test_the_deep_view_and_the_readings_stand_beside_the_first_column(blocks: list[dict]) -> None:
    lefts = sorted({b["x"] for b in blocks})
    assert len(lefts) == 3
    columns = [[b for b in blocks if b["x"] == left] for left in lefts]
    for column, after in zip(columns, lefts[1:], strict=False):
        assert after == max(b["x"] + b["w"] for b in column) + 60
    first, second, third = [[b.get("text", "") for b in column] for column in columns]
    assert first[0] == "Idea"
    assert first[-2] == ASK_LINE
    assert first[-1].startswith("Readings; no tested edge.")
    assert second[0] == "Deep view"
    parts = ("Every run", "Checks", "More numbers", "Where the return comes from")
    assert [text for text in second if text in parts] == list(parts)
    assert third[0] == "All readings of run 1"
    assert len(third) == 3  # the heading, one table, the notes
    assert under(blocks, "Every run")["w"] > 720


def test_each_reading_and_each_note_is_on_the_page(row: dict, blocks: list[dict]) -> None:
    table = under(blocks, "All readings of run 1")
    assert table["mono"] is True
    lines = table["text"].split("\n")
    names = [label for key, label in READING_LABELS.items() if key != "alphaNotes"]
    width = max(map(len, names)) + 2
    shown = {line[:width].rstrip(): line[width:] for line in lines}
    assert sorted(shown) == sorted([*names, "alphaZed"])
    assert len(lines) == len(shown)
    assert shown["Number of trades"] == str(row["readings"]["totalTrades"])
    assert shown["Sharpe ratio, a year"] == f"{row['readings']['sharpeRatio']:.2f}"
    assert shown["Details of the run"] == row["readings"]["alphaDetail"]
    assert shown["alphaZed"] == "new"
    # The owner may paste any line of the page into `explain`.
    for line, name in zip(lines, names, strict=False):
        assert card_for(line) == card_for(f"{name}: 1"), name
    said = starting(blocks, "Notes: ")["text"].replace("＄", "$")
    assert said.removeprefix("Notes: ").split("\n") == NOTES
