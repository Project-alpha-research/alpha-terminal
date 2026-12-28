"""The seed library of published ideas: its records, its pages and the `seed-library` command.

Expected values are literals taken from the carried records, never recomputed by the code under
test. The command cases run over HTTP against the real terminal in process.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import alpha_terminal.ideas.library as library
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.ideas.library import (
    LIBRARY_DIR,
    PUBLISHED_DIR,
    LibraryError,
    find_record,
    library_page,
    load_records,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

CHECKED = len(list(PUBLISHED_DIR.glob("*.toml")))
IMPORTED = 212
ALL_NEW = f"Library pages: {CHECKED} written, 0 updated, 0 kept, 0 of them changed by you."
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


@pytest.mark.parametrize("added", [False, True])
def test_1_the_library_holds_the_first_ideas_and_a_record_for_each_file(
    first_ideas: frozenset[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, added: bool
) -> None:
    published = PUBLISHED_DIR
    if added:
        published = Path(shutil.copytree(PUBLISHED_DIR, tmp_path / "published"))
        (published / "my-idea.toml").write_text(GOOD, encoding="utf-8")
        monkeypatch.setattr(library, "PUBLISHED_DIR", published)
    checked, imported, both = load_records("checked"), load_records("imported"), load_records("all")
    files = len(list(published.glob("*.toml")))
    assert files == CHECKED + added
    assert (len(checked), len(imported), len(both)) == (files, IMPORTED, files + IMPORTED)
    assert len(first_ideas) == 28
    assert first_ideas <= {r.id for r in checked}
    for records in (checked, imported, both):
        ids = [r.id for r in records]
        assert ids == sorted(ids)
    assert {r.tier for r in checked} == {"checked"}
    assert all(r.imported is None for r in checked)
    assert {r.tier for r in imported} == {"imported"}
    assert all(r.imported is not None for r in imported)


def test_2_every_file_is_named_after_its_record() -> None:
    files = list(LIBRARY_DIR.rglob("*.toml"))
    assert len(files) == CHECKED + IMPORTED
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
        "For 29 US names `import_long` has longer files, with splits and dividends.",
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
        "ALPHA's note on data:",
        "CC BY 4.0",
        "Chen and Zimmermann",
        "release 2026.10",
    ):
        assert text in page


def test_only_a_note_that_names_an_old_store_speaks_of_the_old_pipeline() -> None:
    old = "In the old pipeline, before LSE:"
    stores = ("Yahoo and Alpaca snapshots", "Binance", "Bybit", "the stored panel")
    for record in load_records("all"):
        assert "(old pipeline, before LSE)" not in library_page(record)
        note = record.can_test_today
        assert (old in note) == any(store in note for store in stores), record.id
    assert find_record("short-term-reversal").can_test_today == (
        "yes - In the old pipeline, before LSE: daily bars for US stocks are held "
        "(Yahoo and Alpaca snapshots)."
    )
    assert old not in library_page(find_record("f-score"))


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


def test_8_an_unknown_id_points_to_the_search_or_to_near_names() -> None:
    with pytest.raises(LibraryError) as caught:
        find_record("nope")
    assert str(caught.value) == "No library record named nope. Use find_ideas to search."
    with pytest.raises(LibraryError) as caught:
        find_record("time series momentun")
    assert str(caught.value) == (
        "No library record named time series momentun. "
        "Near names: Time-series momentum, CustomerMomentum."
    )


def test_8_a_record_is_found_by_its_name_and_a_shared_name_lists_the_ids() -> None:
    for name in ("time-series momentum", "Time-series momentum", "TIME_SERIES_MOMENTUM"):
        assert find_record(name).id == "time-series-momentum"
    assert find_record("accruals").id == "accruals"  # an exact id wins over a shared name
    with pytest.raises(LibraryError) as caught:
        find_record("Accruals")
    assert str(caught.value) == (
        "Several library records are named Accruals. Use an id: accruals, osap-accruals."
    )


def test_9_the_command_writes_the_checked_then_212_more(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library"]) == 0
    assert capsys.readouterr().out.startswith(ALL_NEW)
    assert main(["seed-library", "--tier", "all"]) == 0
    out = capsys.readouterr().out
    assert out == (
        f"Library pages: 212 written, 0 updated, {CHECKED} kept, 0 of them changed by you. "
        "They are in the strategy workspace, folder alpha-library.\n"
    )
    paths = {f["path"] for f in api.get("/api/ws-files")["files"]}
    assert "alpha-library/osap/osap-accruals.md" in paths
    assert len([p for p in paths if p.startswith("alpha-library/")]) == CHECKED + IMPORTED


def test_10_a_page_is_read_back_as_written(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library"]) == 0
    assert capsys.readouterr().out.startswith(ALL_NEW)
    path = "alpha-library/moving-average-trend.md"
    assert path in {f["path"] for f in api.get("/api/ws-files")["files"]}
    got = api.get("/api/ws-files/read", {"path": path})["content"]
    assert got == library_page(find_record("moving-average-trend"))


def test_11_a_page_that_exists_is_kept_unless_refreshed(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library"]) == 0
    assert main(["seed-library"]) == 0
    assert (
        f"Library pages: 0 written, 0 updated, {CHECKED} kept, 0 of them changed by you."
        in capsys.readouterr().out.splitlines()[-1]
    )
    api.post(
        "/api/ws-files/write", {"path": "alpha-library/moving-average-trend.md", "content": "mine"}
    )
    assert main(["seed-library", "--refresh"]) == 0
    assert capsys.readouterr().out.startswith(ALL_NEW)
    path = "alpha-library/moving-average-trend.md"
    assert api.get("/api/ws-files/read", {"path": path})["content"] != "mine"


RUN = """
[run]
rule = "Buy a higher close."
differs = "our version"
run_with = "sweep"
data_held = "yes"
data_note = "n"
code = "trades = []"
"""
MINE = "alpha-library/my-idea.md"


def read(api: TerminalApi, path: str = MINE) -> str:
    return api.get("/api/ws-files/read", {"path": path})["content"]


def write(api: TerminalApi, text: str, path: str = MINE) -> None:
    api.post("/api/ws-files/write", {"path": path, "content": text})


def test_a_record_that_gains_code_updates_its_page(
    api: TerminalApi, own_library: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = own_library / "my-idea.toml"
    record.write_text(GOOD, encoding="utf-8")
    assert main(["seed-library"]) == 0
    assert "run_idea" not in read(api)
    record.write_text(GOOD + RUN, encoding="utf-8")
    capsys.readouterr()
    assert main(["seed-library"]) == 0
    assert 'run_idea("my-idea")' in read(api)
    assert capsys.readouterr().out.startswith(
        "Library pages: 0 written, 1 updated, 0 kept, 0 of them changed by you."
    )


def counts(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    """Runs the command and gives its counts, for example "0 written, 1 updated, ..."."""
    capsys.readouterr()
    assert main(["seed-library", *args]) == 0
    return capsys.readouterr().out.removeprefix("Library pages: ").split(" of them")[0]


def test_a_page_the_owner_changed_stays_until_refreshed(
    api: TerminalApi, own_library: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = own_library / "my-idea.toml"
    record.write_text(GOOD, encoding="utf-8")
    assert counts(capsys) == "1 written, 0 updated, 0 kept, 0"
    write(api, read(api) + "My own line.\n")
    record.write_text(GOOD + RUN, encoding="utf-8")
    assert counts(capsys) == "0 written, 0 updated, 1 kept, 1"
    assert read(api).endswith("My own line.\n")
    assert counts(capsys, "--refresh") == "1 written, 0 updated, 0 kept, 0"
    assert "My own line." not in read(api)
    record.write_text(GOOD, encoding="utf-8")
    assert counts(capsys) == "0 written, 1 updated, 0 kept, 0"


# The page of GOOD as the command wrote it before it kept hashes, word for word.
OLD_PAGE = """# My idea

Idea: i

Why it is said to work: m

Data needed: daily prices

Direction: long

Holding: weeks

What later work found: none

ALPHA's note on data (old pipeline, before LSE): yes - daily bars.

Source: A (2001), T, V, https://example.org

Tier: hand-checked.

With LSE data: about 10 years of bars, today's names only (survivors only), \
split-adjusted; no split or dividend tables.

## Start a test from it

Write a script whose first line is `# run: SYMBOL 1d` and test the idea above. \
This page is a starting map, not evidence.
"""
OLD_RUN = """## Run it

Rule: Buy a higher close.

What differs from the source: our version

Data held: yes. n

In run_python: `from alpha_terminal.ideas.find import run_idea`, then `print(run_idea("my-idea"))`

## Start"""


@pytest.mark.parametrize("family", ["", 'family = "trend"\n'])
@pytest.mark.parametrize("old", [OLD_PAGE, OLD_PAGE.replace("## Start", OLD_RUN)])
def test_a_page_without_a_hash_is_ours_only_word_for_word(
    api: TerminalApi, own_library: Path, capsys: pytest.CaptureFixture[str], old: str, family: str
) -> None:
    # A family that came after the page was written does not make the page the owner's.
    (own_library / "my-idea.toml").write_text(GOOD + RUN + family, encoding="utf-8")
    changed = old.replace("Direction: long", "Direction: short")
    write(api, changed)
    assert counts(capsys) == "0 written, 0 updated, 1 kept, 1"
    assert read(api) == changed
    write(api, old)
    assert counts(capsys) == "0 written, 1 updated, 0 kept, 0"
    assert "run_idea" in read(api)
    assert "import_long" in read(api)
    assert counts(capsys) == "0 written, 0 updated, 1 kept, 0"


def test_an_old_page_of_a_note_on_the_old_pipeline_is_still_ours(
    api: TerminalApi, own_library: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    new = "yes - In the old pipeline, before LSE: daily bars."
    text = GOOD.replace("yes - daily bars.", new)
    (own_library / "my-idea.toml").write_text(text, encoding="utf-8")
    write(api, OLD_PAGE)
    assert counts(capsys) == "0 written, 1 updated, 0 kept, 0"
    assert f"ALPHA's note on data: {new}" in read(api)


@pytest.mark.parametrize("damage", ["{", "[]", '{"alpha-library/my-idea.md": 1}'])
def test_a_damaged_hash_file_takes_only_todays_pages_as_ours(
    api: TerminalApi, own_library: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    record, other = own_library / "my-idea.toml", own_library / "other.toml"
    record.write_text(GOOD, encoding="utf-8")
    other.write_text(GOOD.replace("my-idea", "other"), encoding="utf-8")
    assert main(["seed-library"]) == 0
    hashes = state_dir() / "workspace-pages.json"
    assert set(json.loads(hashes.read_text())) == {MINE, "alpha-library/other.md"}
    hashes.write_text(damage, encoding="utf-8")
    write(api, OLD_PAGE)
    capsys.readouterr()
    assert main(["seed-library"]) == 0
    out = capsys.readouterr().out
    assert "0 written, 0 updated, 2 kept, 1 of them changed by you." in out
    assert out.count("was damaged") == 1
    assert read(api) == OLD_PAGE
    # The page that equalled today's text has its hash again, so it follows its record.
    other.write_text(GOOD.replace("my-idea", "other") + RUN, encoding="utf-8")
    assert main(["seed-library"]) == 0
    assert "damaged" not in capsys.readouterr().out
    assert "run_idea" in read(api, "alpha-library/other.md")


def test_the_pages_stay_written_when_their_hashes_cannot_be_saved(
    api: TerminalApi, own_library: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (own_library / "my-idea.toml").write_text(GOOD, encoding="utf-8")
    state_dir().parent.mkdir(parents=True, exist_ok=True)
    state_dir().write_text("a file where the folder should be", encoding="utf-8")
    assert main(["seed-library"]) == 0
    assert "could not be saved" in capsys.readouterr().out
    assert read(api).startswith("# My idea")


def test_pages_written_before_the_terminal_stopped_are_still_ours(
    api: TerminalApi,
    own_library: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("my-idea", "other"):
        text = GOOD.replace("my-idea", name)
        (own_library / f"{name}.toml").write_text(text, encoding="utf-8")
    post = api.post

    def stops(path: str, body: dict) -> object:
        if "other" in body["path"]:
            raise TerminalApiError("The terminal does not answer.")
        return post(path, body)

    monkeypatch.setattr(api, "post", stops)
    assert main(["seed-library"]) == 1
    monkeypatch.setattr(api, "post", post)
    newer = GOOD.replace('idea = "i"', 'idea = "newer"')
    (own_library / "my-idea.toml").write_text(newer, encoding="utf-8")
    assert counts(capsys) == "1 written, 1 updated, 0 kept, 0"


def test_the_command_says_when_the_terminal_does_not_answer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["seed-library", "--url", "http://127.0.0.1:9"]) == 1
    assert "does not answer" in capsys.readouterr().err
