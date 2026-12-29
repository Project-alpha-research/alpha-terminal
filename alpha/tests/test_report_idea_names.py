"""The page of an idea of the library has the name of the idea, also when its script has no comment.

The ledger, the file of tried ideas and the record are made up. The pages are written and read back
through the terminal's own notebook routes.
"""

from __future__ import annotations

import json
from pathlib import Path

import alpha_terminal.ideas.library as library
import pytest
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.run_store import store_script
from alpha_terminal.ideas.know import what_do_we_know
from alpha_terminal.ideas.library import find_record, load_records
from alpha_terminal.launcher import build_app
from alpha_terminal.reports import ideas
from alpha_terminal.reports.ideas import page_name, tried_names
from alpha_terminal.reports.market_pages import write_market_pages
from alpha_terminal.reports.write import write_reports
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

HASH = "96bbe9e700112233"
IDEA = "script-96bbe9e7"
PLAIN = "trades = []"
DAY = "2026-12-09"
RECORD = """id = "{id}"
name = "{name}"
year_published = 2001
market = "us-equities"
idea = "i"
mechanism_claimed = "m"
data_needed = ["daily prices"]
direction = "long"
holding_clock = "weeks"
decay_evidence = "none"
can_test_today = "yes - daily bars."

[source]
authors = "A"
year = 2001
title = "T"
venue = "V"
url = "https://example.org"

[run]
rule = "r"
differs = "d"
run_with = "sweep"
data_held = "yes"
data_note = "n"
code = "trades = []"
"""


@pytest.fixture(autouse=True)
def records(tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "published"
    folder.mkdir()
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)
    monkeypatch.setattr(library, "IMPORTED_DIR", tmp_path / "none")
    add(folder, "three-calm-days", "Three calm days")
    add(folder, "a-later-idea", "A later idea")
    state.mkdir()
    return folder


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def add(folder: Path, record_id: str, name: str) -> None:
    text = RECORD.format(id=record_id, name=name)
    (folder / f"{record_id}.toml").write_text(text, encoding="utf-8")


def note(state: Path, **runs: list[int]) -> None:
    """The file of tried ideas; `three_calm_days=[7]` notes run 7 under "three-calm-days"."""
    held = {
        name.replace("_", "-"): [{"run": run, "day": DAY} for run in numbers]
        for name, numbers in runs.items()
    }
    (state / "idea-runs.json").write_text(json.dumps(held), encoding="utf-8")


def row(run: int = 7, script: str = PLAIN) -> dict:
    return {
        "source": "engine",
        "kind": "run",
        "run_index": run,
        "script_hash": HASH,
        "script_sha256": store_script(script),
        "market": "RIVER|1d",
        "timeframe": "1d",
        "recorded_at": f"{DAY}T10:00:00+00:00",
        "readings": {"sharpeRatio": 0.4},
        "costs": {"on": True, "pct": 0.1},
        "labels": [],
    }


def named(*rows: dict, copy: int = 1) -> str:
    return page_name(IDEA, rows or (row(),), copy, tried_names())


def test_a_script_without_a_comment_has_the_name_of_its_idea(state: Path) -> None:
    note(state, three_calm_days=[7])
    assert named() == "RIVER 1d: Three calm days (2026-12-09)"
    assert named(copy=2) == "RIVER 1d: Three calm days (2026-12-09, page 2)"


def test_the_first_comment_of_the_script_comes_first(state: Path) -> None:
    note(state, three_calm_days=[7])
    said = named(row(script=f"# Calm before a rise\n{PLAIN}"))
    assert said == "RIVER 1d: Calm before a rise (2026-12-09)"


def test_a_run_in_no_list_keeps_the_number_of_its_script(state: Path) -> None:
    assert named() == "RIVER 1d: script 96bbe9e7 (2026-12-09)"  # there is no file yet
    note(state, three_calm_days=[8])
    assert named() == "RIVER 1d: script 96bbe9e7 (2026-12-09)"


@pytest.mark.parametrize("text", ["not JSON", "[]", '{"a": 7, "b": [7, {"run": []}]}'])
def test_a_damaged_file_gives_todays_name_and_the_page_is_written(
    state: Path, api: TerminalApi, text: str
) -> None:
    append_row(row(run=1))
    (state / "idea-runs.json").write_text(text, encoding="utf-8")
    assert named() == "RIVER 1d: script 96bbe9e7 (2026-12-09)"
    (receipt,) = write_reports(api)
    assert receipt.action == "written"
    assert receipt.name.startswith("RIVER 1d: script 96bbe9e7 (")


def test_a_record_that_is_gone_gives_its_id(state: Path) -> None:
    note(state, gone_idea=[7])
    assert named() == "RIVER 1d: gone idea (2026-12-09)"


def test_a_library_that_cannot_be_read_gives_the_id_too(state: Path, records: Path) -> None:
    (records / "broken.toml").write_text("no toml", encoding="utf-8")
    note(state, three_calm_days=[7])
    assert named() == "RIVER 1d: three calm days (2026-12-09)"


def test_an_idea_of_the_shelf_has_its_name_too(state: Path) -> None:
    text = RECORD.format(id="my-idea", name="My own idea").replace(
        "year_published = 2001", 'tier = "private"'
    )
    (state / "shelf" / "ideas").mkdir(parents=True)
    (state / "shelf" / "ideas" / "my-idea.toml").write_text(text, encoding="utf-8")
    note(state, my_idea=[7])
    assert named() == "RIVER 1d: My own idea (2026-12-09)"


def test_the_idea_of_the_lowest_run_gives_the_name(state: Path) -> None:
    note(state, a_later_idea=[9], three_calm_days=[7])
    for rows in ((row(7), row(9)), (row(9), row(7))):
        assert named(*rows) == "RIVER 1d: Three calm days (2026-12-09)"


def test_a_long_name_is_cut_at_forty_letters(state: Path, records: Path) -> None:
    add(records, "three-calm-days", "Calm " * 11 + "days!")
    assert len(find_record("three-calm-days").name) == 60
    note(state, three_calm_days=[7])
    name = named().removesuffix(" (2026-12-09)")
    assert name.startswith("RIVER 1d: Calm Calm") and name.endswith("...")
    assert len(name) == 40


def only_page(api: TerminalApi) -> dict:
    (listed,) = api.get("/api/notebooks")
    return api.get(f"/api/notebooks/{listed['id']}")


def test_our_page_gets_the_new_name_and_keeps_its_id(state: Path, api: TerminalApi) -> None:
    append_row(row(run=1))
    write_reports(api)
    old = only_page(api)
    assert old["name"].startswith("RIVER 1d: script 96bbe9e7 (")
    note(state, three_calm_days=[1])
    before = [(one["script_hash"], one["script_sha256"]) for one in read_rows()]
    code = find_record("three-calm-days").run.code
    write_reports(api)
    new = only_page(api)
    assert new["id"] == old["id"] and new["blocks"] == old["blocks"]
    assert new["name"] == old["name"].replace("script 96bbe9e7", "Three calm days")
    # The script itself stays, so its earlier tests are still tests of the same idea.
    assert [(one["script_hash"], one["script_sha256"]) for one in read_rows()] == before
    assert find_record("three-calm-days").run.code == code


def test_a_page_the_owner_changed_keeps_its_old_name(state: Path, api: TerminalApi) -> None:
    append_row(row(run=1))
    write_reports(api)
    page = only_page(api)
    page["blocks"][0]["text"] = "My own words"
    api.put(f"/api/notebooks/{page['id']}", page)
    note(state, three_calm_days=[1])
    write_reports(api)
    kept = api.get(f"/api/notebooks/{page['id']}")
    assert (kept["name"], kept["blocks"][0]["text"]) == (page["name"], "My own words")


def test_the_file_and_the_records_are_read_once_for_all_pages(
    state: Path, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number in range(1, 5):
        append_row({**row(run=number), "script_hash": f"{number:08d}00112233"})
    note(state, three_calm_days=[1, 2, 3, 4])
    read = []
    monkeypatch.setattr(ideas, "load_records", lambda tier: read.append(tier) or load_records(tier))
    names = [receipt.name for receipt in write_reports(api)]
    assert len(names) == 4 and all("Three calm days" in name for name in names)
    assert read == ["all"]


def test_the_page_of_the_market_says_the_same_name(state: Path, api: TerminalApi) -> None:
    append_row(row(run=1))
    append_row({**row(run=2), "script_hash": "00000002aa", "market": "RIVER|1d"})
    append_row({**row(run=3), "script_hash": "00000003aa", "market": "RIVER|1d"})
    note(state, three_calm_days=[1, 2])
    write_market_pages(api)
    said = " ".join(" ".join(b.get("text", "") for b in only_page(api)["blocks"]).split())
    # Two scripts of one name are two ideas, so each has its number too.
    assert "Three calm days (script-96bbe9e7): 1 run," in said
    assert "Three calm days (script-00000002): 1 run," in said
    assert "script-00000003: 1 run," in said
    assert "Three calm days (script-96bbe9e7): 1 run," in " ".join(what_do_we_know("RIVER").split())
