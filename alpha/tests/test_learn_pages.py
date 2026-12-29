"""The Notebook page "Reading a result": every card, written once, and the owner's once changed."""

from __future__ import annotations

from pathlib import Path

import filelock
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal import own_pages
from alpha_terminal.home import universe as universe_module
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.launcher import build_app
from alpha_terminal.learn import cards, write_cards
from alpha_terminal.learn.pages import CARDS_PAGE, FOLDER
from alpha_terminal.reports.write import ReportError
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def learn_pages(api: TerminalApi) -> list[dict]:
    found = [p for p in api.get("/api/notebooks") if p["folder"] == FOLDER]
    return [api.get(f"/api/notebooks/{p['id']}") for p in found]


def test_two_writings_make_one_page_with_every_card(api: TerminalApi) -> None:
    said = "It stands in your Notebook, in the folder Learn, as Reading a result."
    assert write_cards(api) == write_cards(api) == said
    (page,) = learn_pages(api)
    assert page["name"] == CARDS_PAGE
    said = " ".join(block["text"].replace("\n", " ") for block in page["blocks"])
    for card in cards():
        assert all(part in said for part in (card.title, card.asks, card.read, card.fools))


def test_a_new_text_replaces_our_page_and_never_the_owners(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alpha_terminal.learn import pages

    write_cards(api)
    (page,) = learn_pages(api)
    first = pages.card_blocks()
    monkeypatch.setattr(pages, "card_blocks", lambda: first[:3])
    write_cards(api)
    (page,) = learn_pages(api)
    assert len(page["blocks"]) == 3
    page["blocks"][0]["text"] = "My own page"
    api.put(f"/api/notebooks/{page['id']}", page)
    said = "You changed or deleted the page Reading a result, so it stays as you left it."
    assert write_cards(api) == said  # our text is the old one, and the answer is still true
    monkeypatch.setattr(pages, "card_blocks", lambda: first[:4])
    assert write_cards(api) == write_cards(api) == said
    (page,) = learn_pages(api)
    assert page["blocks"][0]["text"] == "My own page"


def test_a_deleted_page_is_not_said_to_stand_there(api: TerminalApi) -> None:
    write_cards(api)
    (page,) = learn_pages(api)
    api._send("DELETE", f"/api/notebooks/{page['id']}")
    assert write_cards(api).startswith("You changed or deleted the page")
    assert learn_pages(api) == []


def scan_once(api: TerminalApi, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """One scan of a market whose bars are made up; the answer is what it could not write."""
    days = pd.bdate_range(end="2026-12-07", periods=320)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 320)))
    prices = {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close}
    raw = pd.DataFrame({**prices, "volume": 1.0}, index=days)
    monkeypatch.setattr(universe_module, "default_markets", lambda: [Market("AAA", "stock")])
    monkeypatch.setattr(scan_module, "fetch_daily_bars", lambda api, symbol, pacer: raw)
    now = pd.Timestamp("2026-12-08 00:30", tz="UTC").to_pydatetime()
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
    return scan_module.scan(api, now=now, pacer=pacer).unwritten


@pytest.mark.parametrize("problem", [ReportError, httpx.ReadError])
def test_two_scans_write_one_page_and_a_failure_is_one_note(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch, problem: type[Exception]
) -> None:
    scan_once(api, monkeypatch)
    scan_once(api, monkeypatch)
    assert [page["name"] for page in learn_pages(api)].count(CARDS_PAGE) == 1

    def refuse(api: TerminalApi) -> None:
        raise problem("The list of pages is broken.")

    monkeypatch.setattr(scan_module, "write_cards", refuse)
    notes = [note for note in scan_once(api, monkeypatch) if note.startswith("Learn pages")]
    assert notes == ["Learn pages: not written. The list of pages is broken."]


def test_a_broken_or_held_list_of_pages_is_one_sentence(
    api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state.mkdir()
    index = state / "learn-pages.json"
    index.write_text("no json")
    with pytest.raises(ReportError, match="cannot be used"):
        write_cards(api)
    index.unlink()
    monkeypatch.setattr(own_pages, "LOCK_TIMEOUT", 0.05)
    with (
        filelock.FileLock(f"{index}.lock"),
        pytest.raises(ReportError, match="held by another program"),
    ):
        write_cards(api)
    assert learn_pages(api) == []
