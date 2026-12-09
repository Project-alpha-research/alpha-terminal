"""The seed library of published ideas: its records, its pages and the `seed-library` command.

Expected values are literals taken from the carried records, never recomputed by the code under
test. The command cases run over HTTP against the real terminal in process.
"""

from __future__ import annotations

from pathlib import Path

import alpha_terminal.ideas.library as library
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.ideas.library import (
    LIBRARY_DIR,
    LibraryError,
    find_record,
    library_page,
    load_records,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

GOOD = """id = "my-idea"
name = "My idea"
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
"""


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue-connect"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch) -> TerminalApi:
    real = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: real)
    monkeypatch.setattr(real, "close", lambda: None)
    return real


def test_1_the_library_holds_28_checked_and_212_imported_records() -> None:
    checked, imported, both = load_records("checked"), load_records("imported"), load_records("all")
    assert (len(checked), len(imported), len(both)) == (28, 212, 240)
    for records in (checked, imported, both):
        ids = [r.id for r in records]
        assert ids == sorted(ids)
    assert {r.tier for r in checked} == {"checked"}
    assert all(r.imported is None for r in checked)
    assert {r.tier for r in imported} == {"imported"}
    assert all(r.imported is not None for r in imported)


def test_2_every_file_is_named_after_its_record() -> None:
    files = list(LIBRARY_DIR.rglob("*.toml"))
    assert len(files) == 240
    ids = {r.id for r in load_records("all")}
    assert {p.stem for p in files} == ids


def test_3_a_record_is_found_by_its_id() -> None:
    record = find_record("moving-average-trend")
    assert record.name == "Moving-average trend rules"
    assert record.holding_clock == "weeks to months"


def test_4_a_checked_page_holds_its_fields_and_the_lse_line() -> None:
    page = library_page(find_record("moving-average-trend"))
    assert page.splitlines()[0] == "# Moving-average trend rules"
    for text in (
        "Holding",
        "weeks to months",
        "Tier: hand-checked.",
        "Brock, Lakonishok and LeBaron (1992),",
        "With LSE data: about 10 years of bars, today's names only (survivors only)",
        "## Start a test from it",
        "# run: SYMBOL 1d",
        "starting map, not evidence",
    ):
        assert text in page
    assert "CC BY 4.0" not in page


def test_5_an_imported_page_carries_its_attribution() -> None:
    page = library_page(find_record("osap-accruals"))
    for text in (
        "Tier: imported, not hand-checked.",
        "ALPHA's note on data (old pipeline, before LSE):",
        "CC BY 4.0",
        "Chen and Zimmermann",
        "release 2026.10",
    ):
        assert text in page


def test_6_no_page_holds_old_product_words() -> None:
    for record in load_records("all"):
        page = library_page(record)
        assert "# idea:" not in page
        assert "disproved by" not in page


@pytest.fixture()
def own_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    published = tmp_path / "lib" / "published"
    published.mkdir(parents=True)
    monkeypatch.setattr(library, "PUBLISHED_DIR", published)
    monkeypatch.setattr(library, "IMPORTED_DIR", tmp_path / "lib" / "imported")
    return published


def test_7_a_good_record_loads(own_library: Path) -> None:
    (own_library / "my-idea.toml").write_text(GOOD, encoding="utf-8")
    assert [r.id for r in load_records("checked")] == ["my-idea"]


@pytest.mark.parametrize(
    "text",
    [
        GOOD.replace('id = "my-idea"', 'id = "other-idea"'),
        GOOD.replace('direction = "long"', 'direction = "long"\nx = 1'),
        GOOD.replace("yes - daily bars.", "maybe"),
        GOOD.replace('id = "my-idea"', 'id = "My_Idea"'),
        GOOD.replace("year_published = 2001\n", ""),
        GOOD + '\n[imported]\nproject = "p"\n',
        GOOD.replace('name = "My idea"', "name = "),
    ],
    ids=["id-differs", "unknown-key", "maybe", "bad-id", "no-year", "imported-table", "bad-toml"],
)
def test_7_a_bad_record_raises_a_plain_error(own_library: Path, text: str) -> None:
    (own_library / "my-idea.toml").write_text(text, encoding="utf-8")
    with pytest.raises(LibraryError, match="^The library record"):
        load_records("checked")


def test_8_an_unknown_id_points_to_the_command() -> None:
    with pytest.raises(LibraryError, match="seed-library"):
        find_record("nope")


def test_9_the_command_writes_28_then_212_more(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library"]) == 0
    assert capsys.readouterr().out.startswith("Library pages: 28 written, 0 kept.")
    assert main(["seed-library", "--tier", "all"]) == 0
    out = capsys.readouterr().out
    assert out == (
        "Library pages: 212 written, 28 kept. "
        "They are in the strategy workspace, folder alpha-library.\n"
    )
    paths = {f["path"] for f in api.get("/api/ws-files")["files"]}
    assert "alpha-library/osap/osap-accruals.md" in paths
    assert len([p for p in paths if p.startswith("alpha-library/")]) == 240


def test_10_a_page_is_read_back_as_written(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library"]) == 0
    assert capsys.readouterr().out.startswith("Library pages: 28 written, 0 kept.")
    path = "alpha-library/moving-average-trend.md"
    assert path in {f["path"] for f in api.get("/api/ws-files")["files"]}
    got = api.get("/api/ws-files/read", {"path": path})["content"]
    assert got == library_page(find_record("moving-average-trend"))


def test_11_a_page_that_exists_is_kept_unless_refreshed(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library"]) == 0
    assert main(["seed-library"]) == 0
    assert "Library pages: 0 written, 28 kept." in capsys.readouterr().out.splitlines()[-1]
    api.post(
        "/api/ws-files/write", {"path": "alpha-library/moving-average-trend.md", "content": "mine"}
    )
    assert main(["seed-library", "--refresh"]) == 0
    assert capsys.readouterr().out.startswith("Library pages: 28 written, 0 kept.")
    path = "alpha-library/moving-average-trend.md"
    assert api.get("/api/ws-files/read", {"path": path})["content"] != "mine"


def test_the_command_says_when_the_terminal_does_not_answer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["seed-library", "--url", "http://127.0.0.1:9"]) == 1
    assert "does not answer" in capsys.readouterr().err
