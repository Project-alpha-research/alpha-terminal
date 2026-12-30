"""The daily brief as one HTML file that opens on any phone.

Why it is built this way: the Notebook page of the brief can only be read inside the terminal, and
the terminal answers this Mac alone. So the scan also writes the same lines as a file, and the owner
sends that file himself. The file is closed: its style is inside, it has no script and no address,
and its policy lets a browser load nothing, so opening it tells nobody anything. It holds the lines
of the brief and nothing else, and it sends nothing.

A day is looked up among the files that are there. No path is ever made from what a caller asks.
"""

from __future__ import annotations

import html
import re
import subprocess
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.home.brief import GROUPS
from alpha_terminal.markets.bars import last_completed_day
from alpha_terminal.paths import state_dir

FOLDER = "briefs"
KEEP_DAYS = 60
MOST_TEXT = 2500
NONE_YET = "No brief yet. It is written by the daily scan."
HOW_TO_SEND = (
    "Send it to your phone with AirDrop: in Finder, right-click the file and choose Share."
)
_NAME = re.compile(r"brief-(\d{4}-\d{2}-\d{2})\.html")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_STYLE = """
:root { color-scheme: light dark; }
body { font: 17px/1.5 -apple-system, system-ui, sans-serif; max-width: 640px; margin: 0 auto;
  padding: 16px; overflow-wrap: anywhere; color: #1c1c1e; background: #ffffff; }
h1 { font-size: 22px; line-height: 1.3; margin: 8px 0 16px; }
h2 { font-size: 17px; margin: 24px 0 8px; }
p { margin: 0 0 10px; }
@media (prefers-color-scheme: dark) { body { color: #ececee; background: #161618; } }
"""


def page_html(pairs: Sequence[tuple[str, str]], day: pd.Timestamp) -> str:
    """The page: the first line as its heading, the others under the heading of their group."""
    title, rest = pairs[0][1], pairs[1:]
    body = [f"<h1>{html.escape(title)}</h1>"]
    for group in GROUPS:
        lines = [f"<p>{html.escape(line)}</p>" for of, line in rest if of == group]
        if lines:
            body += [f"<h2>{html.escape(group)}</h2>", *lines]
    head = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        f"<title>ALPHA brief {day:%Y-%m-%d}</title>",
        f"<style>{_STYLE}</style>",
        "</head>",
        "<body>",
    ]
    return "\n".join([*head, *body, "</body>", "</html>", ""])


def write_page(pairs: Sequence[tuple[str, str]], day: pd.Timestamp) -> Path:
    """Write the page of `day`, over an earlier one of that day, and drop the pages of long ago."""
    target = state_dir() / FOLDER / f"brief-{day:%Y-%m-%d}.html"
    write_whole(target, page_html(pairs, day).encode("utf-8"))
    oldest = day.date() - timedelta(days=KEEP_DAYS)
    for written, path in _pages().items():
        if written < oldest:
            path.unlink(missing_ok=True)
    return target


def _pages() -> dict[date, Path]:
    """The pages that are there, by day; a file with another name is not ours and not listed."""
    found: dict[date, Path] = {}
    folder = state_dir() / FOLDER
    for path in folder.iterdir() if folder.is_dir() else ():
        name = _NAME.fullmatch(path.name)
        day = _as_day(name[1]) if name else None
        if day is not None and path.is_file():
            found[day] = path
    return found


def _as_day(text: object) -> date | None:
    # The pattern first: `fromisoformat` also reads other shapes, such as a week number.
    if not _DAY.fullmatch(str(text)):
        return None
    try:
        return date.fromisoformat(str(text))
    except ValueError:
        return None


class _Lines(HTMLParser):
    """The text of a page we wrote: its heading, the group names and the lines."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.lines: list[str] = []
        self._inside = False
        self.feed(page)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._inside = tag in ("h1", "h2", "p")
        if self._inside:
            self.lines.append("")

    def handle_endtag(self, tag: str) -> None:
        self._inside = False

    def handle_data(self, data: str) -> None:
        if self._inside:
            self.lines[-1] += data


def brief_page(day: str | None = None, *, show: bool = False) -> str:
    """Where the brief of `day` (or the newest one) is, how to send it, and its text when short.

    With `show`, Finder opens at the file. Nothing is sent to anybody.
    """
    asked = None if day is None else _as_day(day)
    if day is not None and asked is None:
        return "Give the day as YYYY-MM-DD, for example 2026-12-07."
    pages = _pages()
    if not pages:
        return NONE_YET
    if asked is not None and asked not in pages:
        nearest = min(sorted(pages), key=lambda found: abs(found - asked))
        return f"No brief of {asked}. The nearest one is of {nearest}."
    chosen = asked or max(pages)
    path = pages[chosen]
    parts = []
    today = last_completed_day(datetime.now(UTC)).date()  # the day a scan writes now
    if asked is None and chosen < today:
        parts.append(f"The brief of {today} is not there yet. The newest one is of {chosen}.")
    parts += [str(path), HOW_TO_SEND]
    if show and not _show_in_finder(path):
        parts.append("Finder could not be opened here.")
    text = "\n".join(_Lines(path.read_text(encoding="utf-8")).lines)
    if len(text) > MOST_TEXT:
        text = f"The text is longer than {MOST_TEXT:,} characters; it is in the file."
    return "\n".join([*parts, "", text])


def _show_in_finder(path: Path) -> bool:
    try:
        done = subprocess.run(["/usr/bin/open", "-R", str(path)], check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0
