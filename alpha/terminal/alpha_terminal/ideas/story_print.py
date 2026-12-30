"""The two outputs of a story: its Notebook page, and one HTML file to print. Both hold a drawing.

Why it is built this way: the Notebook cannot print, and a browser saves any page as a PDF. So the
parts that `ideas/story.py` puts together are drawn twice, here in one place, so that the outputs
cannot differ. The file to print is whole by itself: its own style, no script, no address outside
it, and every text is escaped, because an idea's name or a script can hold anything. The same
records give the same bytes, so a file that would not change is not written. It is private and
stays in the state folder; the terminal hands it out by its id alone, to this computer only.

Prompt: "Give me the story of this idea as a PDF."
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Sequence
from hashlib import sha256
from html import escape
from pathlib import Path

from lse_terminal.backtest.contract import run_pin_hash
from starlette.responses import HTMLResponse

from alpha_terminal.engine.clean import row_source
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.files import write_whole
from alpha_terminal.ideas.records import key_of
from alpha_terminal.ideas.story_records import Code, Item, Part, Records, Table, market_name, paid
from alpha_terminal.notebook import Line, layout
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.svg import (
    DARK,
    WIDTH,
    data_address,
    image_block,
    one_line,
    svg_document,
    svg_text,
)
from alpha_terminal.reports.words import market_parts
from alpha_terminal.terminal_api import default_url
from alpha_terminal.text import table

ID = re.compile(r"[a-z0-9-]{1,80}")
SLUG_CHARS = 60
DRAWING_NAME = "The way of the data"
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
}
BODY_STYLE = "font: 11pt/1.45 Georgia, serif; color: #111827; max-width: 174mm; margin: 0 auto"
STYLE = (
    f"@page {{ size: A4; margin: 18mm }}\nbody {{ {BODY_STYLE} }}\n"
    + """
h1 { font-size: 20pt } h2 { font-size: 13pt; margin: 1.4em 0 .4em; break-after: avoid }
p { margin: .4em 0 }
pre { font: 9pt/1.4 Menlo, monospace; white-space: pre-wrap; overflow-wrap: anywhere;
  border-left: 2px solid #d1d5db; padding-left: 8px }
table { border-collapse: collapse; font-size: 10pt; margin: .6em 0 }
th, td { text-align: left; padding: 2px 14px 2px 0; border-bottom: 1px solid #e5e7eb }
tr, img { break-inside: avoid } img { max-width: 100% }
""".strip()
)
NO_STORY = "There is no story with this id. Ask for the story again."
DRAWING_HEIGHT = 124
_BOX, _GAP = 124, 24  # five boxes and four arrows fill the 720 pixels
_BOX_CHARS, _BOX_LINES = 18, 5  # what fits in a box
_GREY = "#6b7280"


def story_id(name: str) -> str:
    """The name of the file: readable words, and six digits that tell equal words apart."""
    key = key_of(name)
    slug = re.sub(r"[^a-z0-9]+", "-", key).strip("-")[:SLUG_CHARS].strip("-")
    return f"{slug or 'story'}-{sha256(key.encode()).hexdigest()[:6]}"


# --- the way of the data -------------------------------------------------------------------------


def _stations(records: Records) -> list[tuple[str, list[str]]]:
    """The five boxes and their words, from the newest finished run and the ledger."""
    count = len(records.rows)
    runs = f"{count} run{'' if count == 1 else 's'} of this idea"
    row = records.newest
    if row is None:
        none = ["no finished run"]
        titles = ("Bars", "Cleaning", "Rule", "Engine")
        return [*((title, none) for title in titles), ("Ledger", [runs])]
    readings = row.get("readings") or {}
    dropped = [v for k, v in readings.items() if k.startswith("alphaBarsDropped")]
    unit = "days" if market_parts(row)[1] == "1d" else "bars"
    idea, digits = records.idea, row.get("script_hash")
    # The row of a setup test holds no hash; the saved idea holds the code of its own run only.
    if not digits and idea and idea.get("code") and idea["run"] == row["run_index"]:
        digits = run_pin_hash(idea["code"])
    tries = earlier_looks(list(records.ledger), str(row.get("market") or ""), "")[0]
    source = row_source(row) or "source not on record"
    return [
        ("Bars", [market_name(row), f"{row.get('bar_count') or 0:,} {unit}", source]),
        ("Cleaning", [f"{sum(dropped):,} bars dropped" if dropped else "not on record"]),
        ("Rule", [f"code {digits[:8]}" if digits else "not on record"]),
        ("Engine", [f"version {row.get('engine_version')}", paid(row)]),
        ("Ledger", [runs, f"{tries} {'try' if tries == 1 else 'tries'} on this market"]),
    ]


def _box_lines(words: Sequence[str]) -> list[str]:
    """The words of a box as lines; "..." says that a long source goes on in the story itself."""
    lines = [line for one in words for line in textwrap.wrap(one_line(one), _BOX_CHARS)]
    if len(lines) > _BOX_LINES:
        kept, rest = lines[: _BOX_LINES - 1], " ".join(lines[_BOX_LINES - 1 :])
        # `textwrap` cuts between two words.
        lines = [*kept, *textwrap.wrap(rest, _BOX_CHARS, max_lines=1, placeholder="...")]
    return lines


def way_of_the_data(records: Records) -> str:
    """The SVG text of the drawing."""
    parts, middle = [], DRAWING_HEIGHT // 2
    for number, (title, words) in enumerate(_stations(records)):
        x = 2 + number * (_BOX + _GAP - 1)
        if number:
            tip = x - 3
            parts.append(
                f'<path d="M{x - _GAP + 3} {middle}H{tip}M{tip - 5} {middle - 4}L{tip} {middle}'
                f'L{tip - 5} {middle + 4}" fill="none" stroke="{_GREY}"/>'
            )
        parts.append(
            f'<rect x="{x}" y="4" width="{_BOX}" height="{DRAWING_HEIGHT - 8}" fill="none" '
            f'stroke="{_GREY}"/>'
        )
        parts.append(svg_text(x + 8, 24, title, 'font-weight="bold"'))
        parts += [svg_text(x + 8, 43 + 16 * k, line) for k, line in enumerate(_box_lines(words))]
    name = escape(one_line(f"{DRAWING_NAME}: {records.title}"))
    return svg_document(WIDTH, DRAWING_HEIGHT, 12, [f"<title>{name}</title>", *parts], DARK)


# --- the Notebook page ---------------------------------------------------------------------------


def _lines(item: Item) -> Line:
    if isinstance(item, Table):
        return Line(table(item.rows), mono=True)
    if isinstance(item, Code):
        return Line(item.text.strip("\n"), 13, mono=True)
    return Line(item)


def story_blocks(title: str, parts: Sequence[Part], drawing: str) -> list[dict]:
    """The Notebook page of the story, with the drawing under its name."""
    head, y = layout([Line(title, 28, bold=True)])
    head.append(image_block(2, 40, y, WIDTH, DRAWING_HEIGHT, DRAWING_NAME, drawing))
    lines = []
    for part in parts:
        lines += [Line(part.heading, 18, bold=True), *map(_lines, part.items)]
    return head + layout(lines, y=y + DRAWING_HEIGHT + 16, first_id=3)[0]


# --- the page to print ----------------------------------------------------------------------------


def _html(item: Item) -> str:
    if isinstance(item, Code):
        return f"<pre>{escape(item.text.strip(chr(10)))}</pre>"
    if isinstance(item, Table):
        head, *rows = [
            "".join(f"<{cell}>{escape(text)}</{cell}>" for text in row)
            for cell, row in zip(["th", *["td"] * len(item.rows)], item.rows, strict=False)
        ]
        body = "".join(f"<tr>{row}</tr>" for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    return f"<p>{escape(item)}</p>"


def story_html(title: str, parts: Sequence[Part], drawing: str) -> str:
    """The whole page as text."""
    body = [
        f"<h1>{escape(title)}</h1>",
        f'<img alt="{DRAWING_NAME}" src="{data_address(drawing)}">',
    ]
    for part in parts:
        body += [f"<h2>{escape(part.heading)}</h2>", *map(_html, part.items)]
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head>\n<body>"
        + "\n".join(body)
        + "</body></html>\n"
    )


def _file(story: str) -> Path:
    return state_dir() / "stories" / f"{story}.html"


def write_print_page(name: str, title: str, parts: Sequence[Part], drawing: str) -> str:
    """Write the file and say how to make a PDF of it, or why there is none."""
    story = story_id(name)
    path, raw = _file(story), story_html(title, parts, drawing).encode("utf-8", "replace")
    try:
        if not path.is_file() or path.read_bytes() != raw:
            write_whole(path, raw)
    except OSError as error:
        return (
            f"There is no page to print: {path.parent} cannot be written "
            f"({error.strerror or error}). Correct that, then ask for the story again."
        )
    return (
        f"For a PDF open {default_url().rstrip('/')}/api/alpha/story/{story} in your browser and "
        "print it (Cmd+P, Save as PDF)."
    )


def story_page(story: str) -> HTMLResponse:
    """The answer of `GET /api/alpha/story/{story_id}`: the file of that id, or 404 with
    a page that says so, because the owner opens the address in a browser."""
    if not ID.fullmatch(story) or not _file(story).is_file():
        gone = (
            '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>No story</title>'
            f'</head>\n<body style="{BODY_STYLE}"><p>{NO_STORY}</p></body></html>\n'
        )
        return HTMLResponse(gone, status_code=404, headers=HEADERS)
    return HTMLResponse(_file(story).read_bytes(), headers=HEADERS)
