"""The daily brief: one Notebook page per day that keeps what Home said, after the board moves on.

Why it is built this way: the board shows today only, and an owner who wants to look back needs a
record. So a scan writes the same fixed sentences as "Things to know" and a few plain readings
(trend, breadth, volatility, crash flags) as text blocks, with no calculation of its own: every
number is read from the tables the scan just made. The part "Tomorrow" looks ahead and comes ready
made from `home/tomorrow.py`, and so does the line on a finished research job, from
`research/agent_best.py`. The page goes through the report index under its
day, so a second scan on the same day rewrites it only while it is as we wrote it. When the owner
wrote on it, or it is not in the index, it stays and the brief goes to a new page.

A value "at `day`" is the table's row at `day` with each market's last value carried forward for at
most `HOLD_ROWS` rows, the rule the trend breadth uses: on a Sunday a stock's Friday value
still counts. Only completed days are in the tables, so nothing here looks ahead.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence

import pandas as pd

from alpha_terminal.home.bars import (
    FINDING_SENTENCES,
    MIN_BARS,
    NO_EDGE_LINE,
    SHORT,
    SHORT_SENTENCE,
    footer_line,
)
from alpha_terminal.home.tables import column_name
from alpha_terminal.home.things import CRASH_NEW, CRASH_ON, THING_SENTENCES
from alpha_terminal.home.trend import HOLD_ROWS
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.write import numbered_name, write_page
from alpha_terminal.terminal_api import TerminalApi

BRIEF_FOLDER = "ALPHA briefs"
# The part of the day a line is about, said where the line is made. The file for a phone
# (`home/brief_page.py`) shows them as headings in this order; the Notebook page has none.
THINGS, MARKETS, TOMORROW, ABOUT = GROUPS = ("Things to know", "Markets", "Tomorrow", "About")
TOP = 5
WRAP = 90  # letters in one line of a block; the lines of "Tomorrow" can be longer than that
_HIGH_VOLATILITY = (3, 4)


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


def _finding_words(bars: int | None) -> Mapping[int, str]:
    """The sentence of each finding; with the number of bars known, the one that says it."""
    if bars is None:
        return FINDING_SENTENCES
    counted = SHORT_SENTENCE.replace("{needed}", str(MIN_BARS)).replace("{bars}", str(bars))
    return {**FINDING_SENTENCES, SHORT: counted}


def _thing_lines(
    done: Mapping[str, pd.DataFrame],
    findings: Mapping[str, int],
    day: pd.Timestamp,
    short: Mapping[str, int],
) -> list[str]:
    codes = _row_at(done, "alpha_things", day)
    lines: list[str] = []
    if codes is not None:
        for name, code in codes.items():
            lines += _sentences(int(code), THING_SENTENCES, _symbol(name), things=True)
    for symbol, code in findings.items():
        words = _finding_words(short.get(symbol))
        lines += _sentences(code, words, _symbol(symbol), things=False)
    return lines


def _market_lines(done: Mapping[str, pd.DataFrame], day: pd.Timestamp) -> list[str]:
    """The plain readings of all markets; the share is rounded with `round`, so 62.5 reads 62%."""
    lines: list[str] = []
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
    return lines


def brief_pairs(
    done: Mapping[str, pd.DataFrame],
    findings: Mapping[str, int],
    day: pd.Timestamp,
    ahead: Sequence[str] = (),
    jobs: Sequence[str] = (),
    short: Mapping[str, int] | None = None,
) -> list[tuple[str, str]]:
    """The lines with the group of each, in the order the Notebook page shows them.

    A table that is missing drops its line. Two parts come ready made and stand before the
    last line: `ahead` is the part "Tomorrow" (`home/tomorrow.py`) and `jobs` names a finished
    research job (`research/agent_best.py`), which is a thing to know and not about the next day.
    `short` gives the number of bars of each market that has too few.
    """
    parts = [
        (ABOUT, [f"Home brief, {day:%Y-%m-%d} (the last completed UTC day).", NO_EDGE_LINE]),
        (THINGS, _thing_lines(done, findings, day, short or {})),
        (MARKETS, _market_lines(done, day)),
        (TOMORROW, ahead),
        (THINGS, jobs),
        (ABOUT, [footer_line(day)]),
    ]
    return [(group, line) for group, lines in parts for line in lines]


def brief_lines(
    done: Mapping[str, pd.DataFrame],
    findings: Mapping[str, int],
    day: pd.Timestamp,
    ahead: Sequence[str] = (),
    jobs: Sequence[str] = (),
    short: Mapping[str, int] | None = None,
) -> list[str]:
    """The lines of the Notebook page; the arguments are those of `brief_pairs`."""
    return [line for _, line in brief_pairs(done, findings, day, ahead, jobs, short)]


def write_daily_brief(
    api: TerminalApi,
    done: Mapping[str, pd.DataFrame],
    findings: Mapping[str, int],
    day: pd.Timestamp,
    ahead: Sequence[str] = (),
    jobs: Sequence[str] = (),
    short: Mapping[str, int] | None = None,
) -> str:
    """Write the page for `day` and return its id; a page the owner wrote on stays as it is."""
    # A block is as high as its line breaks say, so a long line without them runs into the next.
    wrapped = [[textwrap.fill(line, WRAP) for line in part] for part in (ahead, jobs)]
    title, *rest = brief_lines(done, findings, day, *wrapped, short)
    blocks, _ = layout([Line(title, size=28, bold=True), *(Line(text) for text in rest)])
    date = day.strftime("%Y-%m-%d")
    receipt = write_page(
        api,
        f"brief-{date}",
        BRIEF_FOLDER,
        blocks,
        lambda copy: numbered_name(f"Home brief {date}", copy),
    )
    return receipt.page_id
