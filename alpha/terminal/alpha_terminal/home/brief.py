"""The daily brief: one Notebook page per day that keeps what Home said, after the board moves on.

Why it is built this way: the board shows today only, and an owner who wants to look back needs a
record. So a scan writes the same fixed sentences as "Things to know" and a few plain readings
(trend, breadth, volatility, crash flags) as text blocks, with no calculation of its own: every
number is read from the tables the scan just made. The page is named by its day, so a second scan
on the same day finds it and rewrites it, and a page of the owner's with the same name in another
folder is never touched. The terminal does not read blocks; their page draws them.

A value "at `day`" is the table's row at `day` with each market's last value carried forward for at
most `HOLD_ROWS` rows, the rule the trend breadth uses: on a crypto-only Sunday a stock's Friday
value still counts. Only completed days are in the tables, so nothing here looks ahead.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from alpha_terminal.home.bars import DAY_DEFINITION, FINDING_SENTENCES
from alpha_terminal.home.tables import column_name
from alpha_terminal.home.things import CRASH_NEW, CRASH_ON, THING_SENTENCES
from alpha_terminal.terminal_api import TerminalApi

BRIEF_FOLDER = "ALPHA briefs"
TOP = 5
HOLD_ROWS = 4
# The same words as ALPHA_LABEL in the widgets' shared script; a test keeps the two equal.
ALPHA_LABEL = "Reading; no tested edge; today's list (survivors only)."
_HIGH_VOLATILITY = (3, 4)
_TITLE_SIZE, _TEXT_SIZE = 28, 16
_TITLE_HEIGHT, _TEXT_HEIGHT = 60, 40
_LEFT, _WIDTH, _TOP, _GAP = 40, 720, 40, 16


def _row_at(done: Mapping[str, pd.DataFrame], name: str, day: pd.Timestamp) -> pd.Series | None:
    """The table's values at `day` (see the module docstring), without markets that have none."""
    table = done.get(name)
    if table is None or day not in table.index:
        return None
    return table.ffill(limit=HOLD_ROWS).loc[day].dropna()


def _sentences(code: int, table: Mapping[int, str], symbol: str, *, things: bool) -> list[str]:
    bits = [bit for bit in sorted(table) if code & bit]
    # A crash flag that turned on is also on; only "turned on" is said, as on the board.
    drop_on = things and CRASH_ON in bits and CRASH_NEW in bits
    return [table[b].format(symbol=symbol) for b in bits if not (drop_on and b == CRASH_ON)]


def _symbol(name: object) -> str:
    # The stored column name, as the board shows it: a scan's tables still hold the raw symbol.
    return column_name(name).upper()


def _names(values: pd.Series) -> str:
    return ", ".join(_symbol(name) for name in values.index) if len(values) else "None"


def _ranked(trend: pd.Series, label: str, *, strongest: bool) -> str:
    ordered = trend.sort_values(ascending=not strongest, kind="stable").head(TOP)
    listed = ", ".join(f"{_symbol(name)} ({value:.1f})" for name, value in ordered.items())
    return f"{label}: {listed}."


def _thing_lines(
    done: Mapping[str, pd.DataFrame], findings: Mapping[str, int], day: pd.Timestamp
) -> list[str]:
    codes = _row_at(done, "alpha_things", day)
    lines: list[str] = []
    if codes is not None:
        for name, code in codes.items():
            lines += _sentences(int(code), THING_SENTENCES, _symbol(name), things=True)
    for symbol, code in findings.items():
        lines += _sentences(code, FINDING_SENTENCES, _symbol(symbol), things=False)
    return lines


def brief_lines(
    done: Mapping[str, pd.DataFrame], findings: Mapping[str, int], day: pd.Timestamp
) -> list[str]:
    """The lines of the page, in the order it shows them; a table that is missing drops its line.

    The share of markets in an uptrend is rounded with Python's `round`, so 62.5 reads 62%.
    """
    lines = [
        f"Home brief, {day.strftime('%Y-%m-%d')} (the last completed UTC day).",
        ALPHA_LABEL,
        *_thing_lines(done, findings, day),
    ]
    breadth = _row_at(done, "alpha_trend_breadth", day)
    if breadth is not None and "all" in breadth:
        lines.append(f"Share of markets in uptrend: {round(breadth['all'])}%.")
    trend = _row_at(done, "alpha_trend", day)
    if trend is not None and len(trend):
        lines.append(_ranked(trend, "Strongest trend", strongest=True))
        lines.append(_ranked(trend, "Weakest trend", strongest=False))
    vol = _row_at(done, "alpha_vol_state", day)
    if vol is not None:
        lines.append(f"Volatility high or extreme: {_names(vol[vol.isin(_HIGH_VOLATILITY)])}.")
    crash = _row_at(done, "alpha_crash", day)
    if crash is not None:
        on = crash[crash == 1]
        lines.append(
            f"Crash flag on: {_names(on)}." if len(on) else "Crash flag: off in every market."
        )
    lines.append(DAY_DEFINITION)
    return lines


def brief_document(lines: list[str], name: str) -> dict:
    """A notebook document with one text block per line, the first as a title."""
    blocks = []
    y = _TOP
    for number, text in enumerate(lines, start=1):
        title = number == 1
        height = _TITLE_HEIGHT if title else _TEXT_HEIGHT
        block = {
            "id": f"b{number}",
            "type": "text",
            "x": _LEFT,
            "y": y,
            "w": _WIDTH,
            "h": height,
            "text": text,
            "size": _TITLE_SIZE if title else _TEXT_SIZE,
        }
        if title:
            block["bold"] = True
        blocks.append(block)
        y += height + _GAP
    return {
        "name": name,
        "folder": BRIEF_FOLDER,
        "blocks": blocks,
        "view": {"x": 0, "y": 0, "zoom": 1},
    }


def write_daily_brief(
    api: TerminalApi,
    done: Mapping[str, pd.DataFrame],
    findings: Mapping[str, int],
    day: pd.Timestamp,
) -> str:
    """Write the page for `day`, reusing the page of that day in our folder; return its id."""
    name = "Home brief " + day.strftime("%Y-%m-%d")
    page = next(
        (
            n["id"]
            for n in api.get("/api/notebooks")
            if n.get("name") == name and n.get("folder") == BRIEF_FOLDER
        ),
        None,
    )
    if page is None:
        page = api.post("/api/notebooks", {"name": name, "folder": BRIEF_FOLDER})["id"]
    api.put(f"/api/notebooks/{page}", brief_document(brief_lines(done, findings, day), name))
    return page
