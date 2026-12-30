"""The page of a saved idea without figures: one that has no test yet, or a test of another kind.

Why it is built this way: an idea is worth a page before it is tested, and a ranking or a market
study is an idea too. The fields of such a test mean something else in each kind, so this page
copies no figure: it names the run, and the assistant can give its figures. The lines about what
the idea held before stand on every page of a saved idea, so they are written here once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alpha_terminal.engine.kinds import kind_words
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.page import idea_lines
from alpha_terminal.reports.words import SAVED_RUN, error_line, run_line

NOT_TESTED = "Not tested yet."
NO_RULE = "No rule text is kept with this idea."
EARLIER_SHOWN = 5


def market_of(idea: Mapping) -> str:
    return f"{idea['symbol']} {idea['timeframe']}".strip()


def _earlier_line(held: Mapping) -> str:
    what = "a rule text without a test"
    if held["run"] is not None:
        what = f"run {held['run']}, {kind_words(held['kind'])}, {market_of(held)}"
    return f"Held before: {what}, saved on {held['saved_at'][:10]}."


def earlier_lines(before: Sequence[Mapping]) -> list[str]:
    """What the idea held before, the newest first, as one block; `before` is oldest first."""
    if not before:
        return []
    lines = [_earlier_line(held) for held in reversed(before[-EARLIER_SHOWN:])]
    more = len(before) - len(lines)
    if more:
        lines.append(f"{more} more {'is' if more == 1 else 'are'} not shown here.")
    return ["\n".join(lines)]


def _run_lines(row: Mapping) -> list[str]:
    figures = (
        "The figures of this kind of test are not on this page. "
        f"The assistant can give them: ask for run {row['run_index']}."
    )
    return [run_line(row, SAVED_RUN), error_line(row) or figures]


def plain_document(
    name: str, row: Mapping | None, code: str | None, remarks: Sequence[str], stated: Sequence[str]
) -> list[dict]:
    """`row` is the saved run, None for an idea without a test. `code` is the rule text, if one is
    kept; `remarks` are about the saving, and `stated` are the lines of the idea's card."""
    lines = [
        Line(name, 28, bold=True),
        *idea_lines(stated),
        *(Line(text) for text in ([NOT_TESTED] if row is None else _run_lines(row))),
        *(Line(text) for text in remarks),
    ]
    if code:
        lines += [Line("Rule", 18, bold=True), Line(code.strip("\n"), mono=True)]
    elif row is not None:
        lines.append(Line(NO_RULE))
    return layout(lines)[0]
