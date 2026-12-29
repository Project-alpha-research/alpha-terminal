"""The daily brief as one file for a phone: the page, the folder it lives in, and the call."""

from __future__ import annotations

import re
import subprocess
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.home import brief_page as module
from alpha_terminal.home.brief import (
    ABOUT,
    MARKETS,
    THINGS,
    TOMORROW,
    brief_lines,
    brief_pairs,
)
from alpha_terminal.home.brief_page import NONE_YET, brief_page, page_html, write_page

DAY = pd.Timestamp("2026-12-07")


def one_row(**values: float) -> pd.DataFrame:
    return pd.DataFrame([values], index=pd.DatetimeIndex([DAY]))


def tables() -> dict[str, pd.DataFrame]:
    return {
        "alpha_things": one_row(aapl=19.0, msft=4.0),
        "alpha_trend_breadth": one_row(all=62.5),
        "alpha_trend": one_row(aapl=12.5, msft=-3.0),
        "alpha_vol_state": one_row(aapl=4.0, msft=2.0),
        "alpha_crash": one_row(aapl=1.0, msft=0.0),
    }


def pairs() -> list[tuple[str, str]]:
    return brief_pairs(tables(), {"NVDA": 32}, DAY)


class Page(HTMLParser):
    """The elements of a page in order: (tag, attributes, text)."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.found: list[list] = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.found.append([tag, dict(attrs), ""])

    def handle_data(self, data: str) -> None:
        if self.found:
            self.found[-1][2] += data

    def texts(self, *tags: str) -> list[str]:
        return [text.strip() for tag, _, text in self.found if tag in tags]


@pytest.fixture()
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state" / "briefs"


# --- the page -----------------------------------------------------------------------------------


def test_the_groups_say_where_a_line_was_made_and_the_lines_are_those_of_the_notebook() -> None:
    made = pairs()
    assert [line for _, line in made] == brief_lines(tables(), {"NVDA": 32}, DAY)
    groups = [group for group, _ in made]
    assert groups == [ABOUT] * 2 + [THINGS] * 4 + [MARKETS] * 5 + [ABOUT]


def test_every_line_stands_once_under_its_heading_in_its_order() -> None:
    ahead = [
        "Next trading day (Tuesday 2026-12-08, UTC).",
        "2026-12-08 13:30 UTC, CPI: expected 3.1%.",
    ]
    made = brief_pairs(tables(), {"NVDA": 32}, DAY, ahead)
    assert [line for of, line in made if of == TOMORROW] == ahead
    page = Page(page_html(made, DAY))
    assert page.texts("h1") == [made[0][1]]
    assert page.texts("title") == ["ALPHA brief 2026-12-07"]
    assert page.texts("h2") == ["Things to know", "Markets", "Next trading day", "About"]
    order = (THINGS, MARKETS, TOMORROW, ABOUT)
    wanted = [line for group in order for of, line in made[1:] if of == group]
    assert page.texts("p") == wanted
    # A finished research job is a thing to know, though the Notebook shows it after that part.
    told = "Research agent: 2 factors on 'calm stocks'."
    made = brief_pairs(tables(), {"NVDA": 32}, DAY, ahead, [told])
    assert [line for _, line in made][-3:-1] == [ahead[-1], told]
    after = Page(page_html(made, DAY)).texts("p")
    things = sum(of == THINGS for of, _ in made)
    assert after == [*wanted[: things - 1], told, *wanted[things - 1 :]]
    # A group without a line has no heading.
    assert Page(page_html(made[:2], DAY)).texts("h2") == ["About"]


def test_the_page_is_one_closed_file() -> None:
    text = page_html(pairs(), DAY)
    assert text.startswith("<!doctype html>\n")
    page = Page(text)
    assert page.found[0][:2] == ["html", {"lang": "en"}]
    metas = [attrs for tag, attrs, _ in page.found if tag == "meta"]
    assert {"name": "viewport", "content": "width=device-width, initial-scale=1"} in metas
    policy = "default-src 'none'; style-src 'unsafe-inline'"
    assert {"http-equiv": "Content-Security-Policy", "content": policy} in metas
    for banned in ("<script", "http:", "https:", "src=", "href=", "url(", "<table"):
        assert banned not in text.lower()


def test_it_fits_a_phone_of_380_pixels() -> None:
    (style,) = Page(page_html(pairs(), DAY)).texts("style")
    fixed = re.findall(r"(?<!max-)(?<!device-)width:\s*(\d+)px", style)
    assert all(int(number) <= 340 for number in fixed)
    assert "overflow-wrap: anywhere" in style
    assert "nowrap" not in style
    assert "max-width: 640px" in style
    assert "font: 17px/1.5" in style


def luminance(colour: str) -> float:
    parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_the_text_can_be_read_in_light_and_in_dark() -> None:
    (style,) = Page(page_html(pairs(), DAY)).texts("style")
    light, dark = style.split("@media (prefers-color-scheme: dark)")
    colours = []
    for part in (light, dark):
        found = re.findall(r"(?:color|background): (#[0-9a-f]{6})", part)
        assert len(found) == 2
        high, low = sorted((luminance(c) for c in found), reverse=True)
        assert (high + 0.05) / (low + 0.05) >= 4.5
        colours.append(found)
    assert colours[0] != colours[1]


def test_a_name_with_marks_of_a_page_is_only_text() -> None:
    line = '<img src=x>: opened "up" & away'
    text = page_html([(ABOUT, "First."), (THINGS, line)], DAY)
    assert "<img" not in text
    assert Page(text).texts("p") == [line]


# --- the folder ---------------------------------------------------------------------------------


def test_the_same_day_twice_is_one_file_with_the_newer_lines(folder: Path) -> None:
    write_page(pairs(), DAY)
    path = write_page([(ABOUT, "Second scan.")], DAY)
    assert path == folder / "brief-2026-12-07.html"
    assert [p.name for p in folder.iterdir()] == [path.name]
    assert Page(path.read_text(encoding="utf-8")).texts("h1") == ["Second scan."]


def test_only_our_old_files_are_removed(folder: Path) -> None:
    folder.mkdir(parents=True)
    # 60 days before stays, 61 goes; a name that is no day and a folder stay too.
    names = ["brief-2026-10-08.html", "brief-2026-10-07.html", "brief-2020-01-01.html"]
    stay = ["brief-notes.html", "brief-2020-99-99.html", "xbrief-2020-01-01.html"]
    for name in [*names, *stay]:
        (folder / name).write_text("old")
    outside = folder.parent / "brief-2020-01-01.html"
    outside.write_text("mine")
    (folder / "brief-2020-01-02.html").mkdir()
    write_page(pairs(), DAY)
    left = {path.name for path in folder.iterdir()}
    assert left == {"brief-2026-12-07.html", names[0], *stay, "brief-2020-01-02.html"}
    assert outside.read_text() == "mine"


# --- the call -----------------------------------------------------------------------------------


@pytest.fixture()
def on_the_day_after(monkeypatch: pytest.MonkeyPatch) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 8, 1, tzinfo=UTC)

    monkeypatch.setattr(module, "datetime", Clock)


@pytest.fixture()
def opened(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(command: list[str], **_options: object) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(module.subprocess, "run", run)
    return calls


def test_without_a_file_it_says_so(folder: Path) -> None:
    assert brief_page() == NONE_YET == "No brief yet. It is written by the daily scan."
    folder.mkdir(parents=True)
    (folder / "brief-notes.html").write_text("mine")
    assert brief_page("2026-12-07") == NONE_YET


def test_it_gives_the_path_how_to_send_it_and_the_text(
    folder: Path, on_the_day_after: None, opened: list
) -> None:
    path = write_page(pairs(), DAY)
    text = brief_page()
    assert text.splitlines()[:2] == [
        str(path),
        "Send it to your phone with AirDrop: in Finder, right-click the file and choose Share.",
    ]
    for line in brief_lines(tables(), {"NVDA": 32}, DAY):
        assert text.count(line) == 1
    assert "not there yet" not in text
    assert opened == []
    assert not ledger_path().exists()


def test_a_long_brief_is_left_in_the_file(folder: Path, on_the_day_after: None) -> None:
    write_page([(ABOUT, "Title."), *[(THINGS, f"{i:03} {'x' * 90}") for i in range(30)]], DAY)
    text = brief_page()
    assert "xxx" not in text
    assert "The text is longer than 2,500 characters; it is in the file." in text


def test_when_todays_file_is_missing_the_newest_one_comes_with_its_day(
    folder: Path, on_the_day_after: None
) -> None:
    write_page(pairs(), DAY - pd.Timedelta(days=3))
    write_page(pairs(), DAY - pd.Timedelta(days=2))
    text = brief_page()
    first = "The brief of 2026-12-07 is not there yet. The newest one is of 2026-12-05."
    assert text.splitlines()[0] == first
    assert str(folder / "brief-2026-12-05.html") in text


def test_a_day_gives_its_file_and_an_unknown_day_the_nearest_one(folder: Path) -> None:
    for day in ("2026-12-01", "2026-12-05"):
        write_page(pairs(), pd.Timestamp(day))
    assert str(folder / "brief-2026-12-01.html") in brief_page("2026-12-01")
    assert brief_page("2026-12-02") == "No brief of 2026-12-02. The nearest one is of 2026-12-01."
    assert brief_page("2027-01-01") == "No brief of 2027-01-01. The nearest one is of 2026-12-05."


@pytest.mark.parametrize("day", ["../x", "", "2026-13-01", "20261207", "2026-12-07/../../x"])
def test_a_day_that_is_no_day_is_one_sentence(folder: Path, opened: list, day: str) -> None:
    write_page(pairs(), DAY)
    text = brief_page(day, show=True)
    assert text == "Give the day as YYYY-MM-DD, for example 2026-12-07."
    assert opened == []


def test_finder_opens_only_when_asked(folder: Path, opened: list) -> None:
    path = write_page(pairs(), DAY)
    brief_page("2026-12-07")
    assert opened == []
    brief_page("2026-12-07", show=True)
    assert opened == [["/usr/bin/open", "-R", str(path)]]


def test_a_finder_that_does_not_open_is_a_sentence(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_page(pairs(), DAY)

    def missing(*_a: object, **_k: object) -> None:
        raise FileNotFoundError("no such program")

    monkeypatch.setattr(module.subprocess, "run", missing)
    text = brief_page("2026-12-07", show=True)
    assert str(path) in text
    assert "Finder could not be opened here." in text


def test_a_folder_that_cannot_be_written_raises_for_the_scan_to_note(folder: Path) -> None:
    folder.parent.mkdir(parents=True)
    folder.write_text("a file where the folder should be")
    with pytest.raises(OSError):
        write_page(pairs(), DAY)
