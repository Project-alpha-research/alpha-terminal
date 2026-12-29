"""The library's pages in the workspace: short lines and plain words, and the owner's page stays.

Their editor does not wrap a line, so what we write there is broken between words. The pages are
written by the commands over HTTP and read back as the editor reads them.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import alpha_terminal.ideas.library as library
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.ideas.library import (
    PUBLISHED_DIR,
    earlier_pages,
    find_record,
    library_page,
    load_records,
)
from alpha_terminal.ideas.workspace_pages import workspace_text
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

HIGH = "alpha-library/52-week-high.md"
CALL = 'from alpha_terminal.ideas.find import run_idea; print(run_idea("52-week-high"))'


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> TerminalApi:
    real = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: real)
    monkeypatch.setattr(real, "close", lambda: None)
    return real


@pytest.fixture
def one_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A library of one record, a copy of 52-week-high."""
    folder = tmp_path / "published"
    folder.mkdir()
    path = folder / "52-week-high.toml"
    path.write_bytes((PUBLISHED_DIR / path.name).read_bytes())
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)
    return path


def read(api: TerminalApi, path: str = HIGH) -> str:
    return api.get("/api/ws-files/read", {"path": path})["content"]


def write(api: TerminalApi, text: str, path: str = HIGH) -> None:
    api.post("/api/ws-files/write", {"path": path, "content": text})


def counts(capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    assert main(["seed-library"]) == 0
    return capsys.readouterr().out.removeprefix("Library pages: ").split(" of them")[0]


def test_every_page_has_short_lines_and_plain_words(
    api: TerminalApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-library", "--tier", "all"]) == 0
    records = load_records("all")
    assert len(records) > 280
    for record in records:
        folder = "alpha-library/osap" if record.tier == "imported" else "alpha-library"
        page = read(api, f"{folder}/{record.id}.md")
        for line in page.split("\n"):
            alone = re.fullmatch(r"https?://\S+|from alpha_terminal\S* import .*\)", line)
            assert len(line) <= 76 or alone, (record.id, line)
        assert page.split() == library_page(record).split()
        for old in ("old pipeline", "Tier:", "In run_python", "import_long", "Family:"):
            assert old not in page, (record.id, old)
        checked = "Checked by hand against its source." in page
        assert checked == (record.tier == "checked")
        assert ("Taken from a list, not checked by hand." in page) != checked
        assert page.count("Can it be tested here: ") == 1


def test_an_address_is_never_broken() -> None:
    address = "https://example.org/" + "a" * 70
    assert len(address) == 90
    text = f"Source: Somebody (2001), A title, A venue, {address}\n"
    assert workspace_text(text) == (f"Source: Somebody (2001), A title, A venue,\n{address}\n")


def test_a_part_of_a_list_goes_on_under_its_text() -> None:
    lines = workspace_text("# T\n\n- " + "word " * 30 + "\n- b\n").split("\n")
    assert lines[2].startswith("- word") and lines[3].startswith("  word") and lines[-2] == "- b"
    assert max(map(len, lines)) <= 76


def test_the_page_says_how_to_ask_and_holds_the_call_on_one_line(
    api: TerminalApi, one_record: Path
) -> None:
    assert main(["seed-library"]) == 0
    page = read(api)
    assert 'To test it, say: "Test the library idea 52-week high."\n' in page
    assert CALL in page.split("\n")
    words = " ".join(page.split())
    assert (
        "For 29 US stocks and funds longer files are on this computer, with splits and dividends."
    ) in words
    assert (
        "Can it be tested here: partly. Daily bars are held for today's names only; delisted "
        "stocks are absent."
    ) in words


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        ("yes - daily bars are held.", "yes. Daily bars are held."),
        ("yes", "yes."),
        ("no: nothing is held.", "no. Nothing is held."),
        ("unknown - it was not looked up.", "not known. It was not looked up."),
        ("not yet", "not yet"),
    ],
)
def test_the_first_word_of_the_note_is_the_answer(said: str, shown: str) -> None:
    record = find_record("52-week-high").model_copy(update={"can_test_today": said})
    assert f"\n\nCan it be tested here: {shown}\n\n" in library_page(record)


# What stood in these records before, as the pages from before the hashes hold it.
STOCKS = "yes - daily bars for US stocks are held (Yahoo and Alpaca snapshots)."
OLD_NOTES = {
    "52-week-high": STOCKS,
    "betting-against-beta": f"{STOCKS} Beta is computed from daily bars.",
    "cross-sectional-momentum": f"{STOCKS} The universe size and delisted names matter.",
    "crypto-momentum": "yes - crypto daily bars are held for the coins in the stored panel.",
    "crypto-size": "partly - Bybit and Binance bars are held for a subset of coins; market values "
    "may need to be added.",
    "high-volume-premium": STOCKS,
    "idiosyncratic-volatility": STOCKS,
    "low-volatility": STOCKS,
    "max-daily-return": STOCKS,
    "perpetual-funding-carry": "yes - Binance and Bybit funding rates and Bybit open interest are "
    "held; costs and margin are not modelled.",
    "short-term-reversal": STOCKS,
}


@pytest.mark.parametrize("name", OLD_NOTES)
def test_a_record_of_an_old_store_says_what_is_held_today(name: str) -> None:
    record = find_record(name)
    old = f"\n\nALPHA's note on data (old pipeline, before LSE): {OLD_NOTES[name]}\n\n"
    assert all(old in page for page in earlier_pages(record))
    for store in ("Yahoo", "Alpaca", "Bybit and Binance", "stored panel", "pipeline"):
        assert store not in record.can_test_today
    if record.run is not None:
        assert record.can_test_today.startswith(f"{record.run.data_held} - ")


def test_short_term_reversal_agrees_with_what_is_held() -> None:
    record = find_record("short-term-reversal")
    assert record.run.data_held == "partly"
    assert "\n\nCan it be tested here: partly. " in library_page(record)


# A part of the page as the version before this one wrote it.
BEFORE = (
    "# 52-week high\n\nALPHA's note on data: yes - In the old pipeline\n\nTier: hand-checked.\n"
)


def test_a_page_of_the_version_before_is_written_again_once(
    api: TerminalApi, one_record: Path, state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(api, BEFORE)
    state.mkdir()
    kept = {HIGH: hashlib.sha256(BEFORE.encode()).hexdigest()}
    (state / "workspace-pages.json").write_text(json.dumps(kept), encoding="utf-8")
    assert counts(capsys) == "0 written, 1 updated, 0 kept, 0"
    assert CALL in read(api)
    assert counts(capsys) == "0 written, 0 updated, 1 kept, 0"
    mine = read(api) + "My own line.\n"
    write(api, mine)
    assert counts(capsys) == "0 written, 0 updated, 1 kept, 1"
    assert read(api) == mine


@pytest.mark.parametrize("which", range(4))
def test_a_page_from_before_the_hashes_is_still_ours(
    api: TerminalApi, one_record: Path, capsys: pytest.CaptureFixture[str], which: int
) -> None:
    old = earlier_pages(find_record("52-week-high"))[which]
    assert "Tier: hand-checked." in old and max(map(len, old.split("\n"))) > 76
    write(api, old)
    assert counts(capsys) == "0 written, 1 updated, 0 kept, 0"
    assert "Tier:" not in read(api)
