"""Is this what you meant? A rule's matches, near misses and ordinary dates, before any number.

A result cannot show the owner that the rule finds what they had in mind, and once they have seen
the result they no longer judge the pictures freely. So each chart ends at its marked bar, the page
holds no outcome, and the marks lie so far apart that no chart shows what came after another mark.
The marks are kept in `setup-pages.json`, so that `answer_setup` can match the
owner's answers to them. A rule asked about again is first checked against those answers.

Example prompt: "Show me what you marked before any numbers."
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.files import locked, write_whole
from alpha_terminal.notebook import REPORT_FOLDER, Line, layout
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.svg import one_line, svg_text
from alpha_terminal.reports.write import ReportError, write_named_page
from alpha_terminal.setup_lab.ahead import check_lookahead, cut_counts
from alpha_terminal.setup_lab.conditions import Conditions, evaluate, rule_of, sentence
from alpha_terminal.setup_lab.confirm_answers import (
    MATCH,
    NEAR_MISS,
    ORDINARY_DATE,
    PAGES_FILE,
    agreement,
)
from alpha_terminal.setup_lab.controls import (
    CLUSTER_GAP_BARS,
    TRADES,
    counted_as,
    match_list,
    run_starts,
    separate_matches,
)
from alpha_terminal.setup_lab.facts import lookahead_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.pictures import (
    LEFT,
    PAGE_WIDTH,
    chart_svg,
    place_charts,
)
from alpha_terminal.setup_lab.report import market_line, matches_line
from alpha_terminal.setup_lab.study import (
    Rule,
    generator,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import cut, day, fit

SHOWN = 40  # bars in one chart, the marked bar included
APART = 60  # so a chart starts more than 20 bars after any earlier mark
MATCHES, NEAR_MISSES, ORDINARY = 8, 8, 4
UNDER_CHARS = 60  # characters of one line under a chart
NAME_CHARS, RULE_CHARS = 60, 800  # of a condition and of the rule, in the printed text
HEADINGS = {
    MATCH: "Matches: every condition is met",
    NEAR_MISS: "Near misses: exactly one condition is not met",
    ORDINARY_DATE: "Ordinary dates: two or more conditions are not met",
}
LEGEND = (
    f"Each chart: the {SHOWN} daily bars up to and including the marked bar, which has the orange "
    "band. A daily bar is a UTC calendar day with extended hours; stock lists hold survivors only."
)
ONE_CONDITION = (
    "With one condition there are no ordinary dates (bars where two or more conditions are not "
    "met), so that group is left out."
)
NOT_TESTED = (
    "No outcome after a marked bar is read, so nothing is tested and no try is counted; the "
    "numbers come later from setup_lab, which counts its own tries."
)
QUESTION = "Tell me for each number yes or no: is this what you mean?"
LAST_LINE = "The bars after each mark are hidden on purpose. Answer first."


@dataclass(frozen=True)
class Mark:
    bar: int
    group: str
    missed: str | None = None


@dataclass(frozen=True)
class Found:
    """What the conditions found, before the choice of the marks."""

    match_days: int
    match_runs: int
    counted: str
    separate: int
    matches: list[int]  # the separate ones, or every match when they are counted as trades
    near_misses: dict[str, list[int]]  # by the one condition that is False
    all_misses: bool  # whether every near miss of some condition can be drawn
    ordinary: list[int]


def _find(table: pd.DataFrame, warmup: int) -> Found:
    met = table.to_numpy()
    missing = (~met).sum(axis=1)
    usable = np.arange(len(table)) >= warmup
    matched = np.flatnonzero(usable & (missing == 0)).tolist()
    way = counted_as(matched)
    clear = usable.copy()
    # The matches of a rule that is true often lie so close that no day would be left.
    for bar in matched if way != TRADES else []:
        clear[max(0, bar - CLUSTER_GAP_BARS) : bar + CLUSTER_GAP_BARS + 1] = False
    # Each condition by itself: one that is often missed must not hide the misses of another.
    missed = {
        name: np.flatnonzero(clear & (missing == 1) & ~met[:, column]).tolist()
        for column, name in enumerate(table.columns)
    }
    ways = {name: counted_as(bars) for name, bars in missed.items()}
    return Found(
        match_days=len(matched),
        match_runs=len(run_starts(matched)),
        counted=way,
        separate=len(separate_matches(matched)),
        matches=match_list(matched, way),
        near_misses={name: match_list(bars, ways[name]) for name, bars in missed.items()},
        all_misses=TRADES in ways.values(),
        ordinary=np.flatnonzero(clear & (missing >= 2)).tolist(),
    )


def _choose(found: Found, seed_text: str) -> tuple[list[Mark], int]:
    """The marks in the order of the page, and how many matches were skipped to hide outcomes."""
    marks: list[Mark] = []

    def add(bar: int, group: str, missed: str | None = None) -> bool:
        if any(abs(bar - mark.bar) < APART for mark in marks):
            return False
        marks.append(Mark(bar, group, missed))
        return True

    skipped = 0
    for bar in reversed(found.matches):
        if len(marks) == MATCHES:
            break
        skipped += not add(bar, MATCH)
    full = len(marks) + NEAR_MISSES
    waiting = {name: list(bars) for name, bars in found.near_misses.items()}
    while any(waiting.values()) and len(marks) < full:
        for name, bars in waiting.items():
            while bars and len(marks) < full:
                if add(bars.pop(), NEAR_MISS, name):
                    break
    # Ordinary days come in long runs, and `separate_matches` keeps one day of a run. So the seed
    # orders them all first; the marks then lie APART, which is more than that thinning asks for.
    full = len(marks) + ORDINARY
    for bar in generator(seed_text).permutation(found.ordinary).tolist():
        if len(marks) == full:
            break
        add(bar, ORDINARY_DATE)
    return marks, skipped


def _lookahead(df: pd.DataFrame, rule: Rule, mask: np.ndarray, bars: Sequence[int]) -> dict:
    """What the look-ahead check of Setup Lab saw on all these bars."""
    # A rule can read the next bar and still answer alike on every bar where it is True, so the
    # bars where it is False are checked too.
    halves = [[p for p in bars if mask[p] == answer] for answer in (True, False)]
    checks = [check_lookahead(df, rule, mask, half) for half in halves]
    return {
        "flags": sorted(t for check in checks for t in check["flags"]),
        "errors": sum(check["errors"] for check in checks),
        "checked": sum(check["checked"] for check in checks),
    }


def _first_flag(check: dict) -> list[str]:
    """The sentences of a check, with the first flagged bar and a count."""
    flags = check["flags"]
    facts = lookahead_facts(check | {"flags": flags[:1]})
    if len(flags) > 1:
        facts[0] += f" Bars flagged in all: {len(flags)}."
    return facts


def suspicions(
    conditions: Conditions, df: pd.DataFrame, table: pd.DataFrame, warmup: int
) -> tuple[list[tuple[str | None, str]], tuple[int, int]]:
    """Each look-ahead sentence with its condition, or with None for the whole rule; and the counts
    of all checks together."""
    bars = range(warmup, len(df))
    checks: dict[str | None, dict] = {
        None: _lookahead(df, rule_of(conditions), table.all(axis=1).to_numpy(), bars)
    }
    checks |= {n: _lookahead(df, r, table[n].to_numpy(), bars) for n, r in conditions.items()}
    said = [(name, fact) for name, check in checks.items() for fact in _first_flag(check)]
    return said, cut_counts(*checks.values())


def suspicion_line(name: str | None, fact: str) -> str:
    return f"The whole rule: {fact}" if name is None else f'Condition "{name}": {fact}'


def _drawing(df: pd.DataFrame, mark: Mark, number: int, title: str, symbol: str) -> tuple[str, str]:
    """The name and the SVG of one chart. Its number and date are all it says of the marked bar."""
    when = day(int(df["ts"].iloc[mark.bar]))
    under = [svg_text(LEFT, 218, f"No. {number}: {when}", 'font-weight="bold"')]
    if mark.missed is not None:
        lines = textwrap.wrap(
            f"Missed only: {one_line(mark.missed)}", UNDER_CHARS, max_lines=2, placeholder="..."
        )
        under += [svg_text(LEFT, 235 + 17 * i, line) for i, line in enumerate(lines)]
    # Only the bars up to the mark are handed over, so the picture cannot hold a later one.
    seen = df.iloc[: mark.bar + 1]
    svg = chart_svg(seen, mark.bar, title, under, before=SHOWN - 1, after=0)
    return f"No. {number} {symbol} {when}", svg


def _document(
    df: pd.DataFrame, marks: list[Mark], stated: list[str], name: str, symbol: str, groups: list
) -> list[dict]:
    """The blocks of the page. It holds no count of all bars, because later bars change those."""
    head = [Line(f"Is this what you meant? {name} on {symbol}", 28, bold=True)]
    head += [Line(line) for line in (*stated, LEGEND)]
    blocks, y = layout(head, w=PAGE_WIDTH)
    numbered = list(enumerate(marks, start=1))
    for group in groups:
        drawings = [
            _drawing(df, mark, number, f"{symbol}: {name}", symbol)
            for number, mark in numbered
            if mark.group == group
        ]
        heading = HEADINGS[group] + ("" if drawings else ". None to draw")
        placed, y = place_charts(blocks, heading, drawings, y)
        blocks += placed
    last, _ = layout([Line(LAST_LINE)], y=y, w=PAGE_WIDTH, first_id=len(blocks) + 1)
    return blocks + last


def _keep(symbol: str, name: str, entry: dict) -> str:
    """Store the marks of this page; the answer is empty, or says why they were not kept."""
    path = state_dir() / PAGES_FILE
    try:
        with locked(path, SetupLabError):
            pages = json.loads(path.read_bytes()) if path.exists() else {}
            if not isinstance(pages, dict):
                raise SetupLabError("it does not hold a list of pages per market")
            pages.setdefault(symbol, {})[name] = entry
            write_whole(path, json.dumps(pages, indent=2, sort_keys=True).encode())
    except (OSError, ValueError) as error:  # SetupLabError and a damaged file are ValueErrors
        return (
            f"The marks were not kept, so your answers cannot be stored later: {path} cannot be "
            f"used ({error}). Move the file aside, then ask for this page again."
        )
    return ""


def _entry(df: pd.DataFrame, marks: list[Mark], names: list[str], page: str) -> dict:
    return {
        "page": page,
        "conditions": names,
        "marks": [
            {
                "number": number,
                "ts": int(df["ts"].iloc[mark.bar]),
                "group": mark.group,
                "missed": mark.missed,
            }
            for number, mark in enumerate(marks, start=1)
        ],
    }


def _per_group(marks: list[Mark], groups: list[str]) -> str:
    """How many charts each group has: marks lie far apart, so a short history can fill up."""
    drawn = [mark.group for mark in marks]
    return ", ".join(f"{group}: {drawn.count(group)}" for group in groups)


def _head(df: pd.DataFrame, symbol: str, stated: str, found: Found, skipped: int) -> list[str]:
    ts = df["ts"]
    facts = {
        "symbol": symbol,
        "bars_from": int(ts.iloc[0]),
        "bars_to": int(ts.iloc[-1]),
        "bar_count": len(df),
    }
    were = "match was" if skipped == 1 else "matches were"
    return [
        market_line(facts, "Marked bars"),
        *([df.attrs["note"]] if df.attrs.get("note") else []),
        cut(stated, RULE_CHARS),
        matches_line(found.match_days, found.separate, found.counted, found.match_runs),
        f"{skipped} {were} skipped: fewer than {APART} bars from a newer mark, so one chart would "
        "show what came after the other.",
    ]


def _misses_heading(found: Found) -> str:
    said = [
        *([] if found.all_misses else ["more than 10 bars apart"]),
        *([] if found.counted == TRADES else ["not within 10 bars of a match"]),
    ]
    return f"Near misses{', ' if said else ''}{' and '.join(said)}:"


def confirm_setup(
    conditions: Conditions,
    df: pd.DataFrame,
    *,
    symbol: str,
    name: str,
    warmup: int = 0,
    api: TerminalApi | None = None,
) -> str:
    """Draw what the rule marks, what it just misses and ordinary dates, with the outcome hidden.

    `conditions` is a dictionary, plain name to function; each function gives one True or False per
    bar of `df`, the frame of `load_bars`. `warmup` is the longest window a condition uses. The same
    name on the same market replaces the page, unless the owner changed it, and the text then starts
    with how the rule agrees with the answers kept by `answer_setup`.
    """
    name, shown = one_line(name), one_line(symbol)
    if not name:
        raise SetupLabError("Give the setup a name: its page is found by it.")
    if warmup < 0:
        raise SetupLabError("warmup must be 0 or more.")
    stated = sentence(conditions)
    if len(df) <= warmup:
        return f"{shown} has {len(df)} bars, too few for a warmup of {warmup}."
    table = evaluate(conditions, df)
    agreed = agreement(table, df["ts"], symbol=shown, name=name)
    found = _find(table, warmup)
    marks, skipped = _choose(found, f"confirm|{name}|{shown}")
    suspected, _ = suspicions(conditions, df, table, warmup)
    single = [ONE_CONDITION] if len(conditions) == 1 else []
    groups = [MATCH, NEAR_MISS] if single else [MATCH, NEAR_MISS, ORDINARY_DATE]
    on_page = [stated, *(suspicion_line(*each) for each in suspected), *single]
    blocks = _document(df, marks, on_page, name, shown, groups)
    try:
        title = f"Is this what you meant? {name} on {shown}"
        page = write_named_page(title, title, blocks, api).name
    except (ReportError, TerminalApiError, OSError) as error:
        end = [f"The page was not written. {error}"]
    else:
        trouble = _keep(shown, name, _entry(df, marks, list(conditions), page))
        end = [
            f"Charts drawn: {len(marks)} ({_per_group(marks, groups)}). "
            f"Open Workspace, Notebook, {REPORT_FOLDER}, {page}.",
            *([trouble] if trouble else []),
            QUESTION,
        ]
    return fit(
        [*agreed, *_head(df, shown, stated, found, skipped)],
        [
            *(suspicion_line(n and cut(n, NAME_CHARS), fact) for n, fact in suspected),
            _misses_heading(found),
            *(f"Missed only: {cut(n, NAME_CHARS)}: {len(b)}" for n, b in found.near_misses.items()),
        ],
        [*single, NOT_TESTED, *end],
        left_out=lambda n: (
            f"{n} more lines are left out here; the page has every look-ahead note." if n else ""
        ),
    )
