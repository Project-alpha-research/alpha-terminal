"""The answer of `mine_shapes` in words, and its Notebook page with one small line for each group.

Why it is built this way: a search over many shapes always finds one that did well, so no group is
chosen here. Every group has its line, in the order of its unseen matches and never of its returns,
and beside the count of ranges that leave out zero stands the count that luck alone gives. This
module only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence

import httpx
import numpy as np

from alpha_terminal.notebook import Line, ink_line, layout
from alpha_terminal.reports.write import ReportError, write_named_page
from alpha_terminal.research.reading import pct
from alpha_terminal.setup_lab.many_report import GROUP_WORDS, WIDE, library_fault_lines
from alpha_terminal.shapes.mined import Mined
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import MAX_TEXT, day, fit

FLAT = 0.3  # a smaller step between two turning points is no direction
LUCK = 20  # one in so many 95% ranges leaves out zero by luck alone
CHART_WIDTH, CHART_HEIGHT = 240, 110
WRAP = 90  # letters in one line of the page: a block gets its height from its line breaks
NAMES = {**GROUP_WORDS, "all": "all markets", WIDE: "coins, with those that left"}


def shape_words(centre: np.ndarray) -> str:
    """The way from each turning point to the next, on the rescaled prices of a group's centre."""
    return ", ".join(
        "flat" if abs(step) < FLAT else "up" if step > 0 else "down" for step in np.diff(centre)
    )


def _group_word(data: Mapping) -> str:
    return NAMES.get(data["group"], data["group"])


def answer_data(mined: Mined, facts: Mapping) -> dict:
    """What `.data` holds: the groups numbered as they are shown, and what they rest on."""
    ranked = sorted(mined.rows, key=lambda row: (-row["unseen"]["matches"], row["group"]))
    rows = [
        {**row, "number": number, "shape": shape_words(mined.groups.centers[row["group"]])}
        for number, row in enumerate(ranked, start=1)
    ]
    return {
        **facts,
        "rows": rows,
        "centers": mined.groups.centers,
        "silhouette": mined.groups.silhouette,
        "unseen_from": day(mined.split),
        "markets": mined.markets,
        "left_out": mined.left_out,
        "one_part": mined.one_part,
        "windows": mined.windows,
    }


def _clear(part: Mapping) -> bool:
    """Whether the 95% range leaves out zero."""
    return part["range"] is not None and not part["range"][0] <= 0 <= part["range"][1]


def _figures(part: Mapping) -> str:
    if not part["matches"]:
        return "none"
    if part["range"] is not None:
        span = " to ".join(pct(v) for v in part["range"])
    elif part["blocks"] == 1:
        span = "one block"
    else:
        span = f"no range: only {part['blocks']} blocks of days"
    return f"{part['matches']} {pct(part['difference'])} ({span}) {part['blocks']}"


def _group_line(row: Mapping) -> str:
    return (
        f"{row['number']} {row['shape']} | {_figures(row['training'])} | {_figures(row['unseen'])}"
    )


def _named(numbers: Sequence[int]) -> str:
    return f"group{'' if len(numbers) == 1 else 's'} {', '.join(map(str, numbers))}"


def _facts(rows: Sequence[Mapping]) -> list[str]:
    """What the ranges say, group by group, with no advice; a group without an unseen range has
    nothing to say here."""
    rows = [row for row in rows if row["unseen"]["range"] is not None]
    if not rows:
        return ["No group has enough unseen days for a range."]
    unseen = [row["number"] for row in rows if _clear(row["unseen"])]
    training = [
        row["number"] for row in rows if _clear(row["training"]) and not _clear(row["unseen"])
    ]
    turned = [
        row["number"]
        for row in rows
        if _clear(row["unseen"])
        and _clear(row["training"])
        and row["unseen"]["difference"] * row["training"]["difference"] < 0
    ]
    lines = [
        f"The unseen range leaves out zero in {_named(unseen)}."
        if unseen
        else "No group's unseen range leaves out zero: what followed that first day cannot be told "
        "apart from other days."
    ]
    if training:
        lines.append(f"{_named(training).capitalize()} held in training only.")
    if turned:
        lines.append(f"The difference changed its sign after training in {_named(turned)}.")
    return lines


def _with_reason(markets: Mapping[str, str], what: str) -> str:
    """How many markets, and the first of them with its reason."""
    if not markets:
        return f"none {what}"
    symbol, why = next(iter(markets.items()))
    more = f" and {len(markets) - 1} more" if len(markets) > 1 else ""
    return f"{len(markets)} {what}: {symbol} ({why.rstrip('.')}){more}"


def _markets_line(data: Mapping) -> str:
    if data["wide"]:
        about = (
            "coins that left are in it, but a shape in a coin's last days has no return, so its "
            "end does not count"
        )
    else:
        about = "stock lists hold survivors only"
    said = [f"{data['markets']} markets read", _with_reason(data["left_out"], "left out")]
    if data["one_part"]:
        said.append(_with_reason(data["one_part"], "read in one part only"))
    return f"{', '.join(said)}. UTC days; {about}."


def _cost_line(data: Mapping) -> str:
    cost = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    after = "" if cost > 0 else ", so not after costs"
    return (
        f"Commission {cost:.2f}% a side ({source}){after}; it is on both sides of a difference, so "
        "any commission gives the same difference."
    )


def _tail(data: Mapping, all_shown: bool, with_names: bool) -> list[str]:
    rows = data["rows"]
    ranges = sum(row["unseen"]["range"] is not None for row in rows)
    clear = sum(_clear(row["unseen"]) for row in rows)
    shown = "all are shown" if all_shown else "all are in .data"
    return [
        f"{len(rows)} groups were made and {shown}. About 1 in {LUCK} ranges leaves out zero by "
        f"luck alone: here that is {ranges / LUCK:g}; in the unseen part it is {clear}.",
        f"Unseen part from {data['unseen_from']}. The groups were made without it.",
        f"How clearly the groups stand apart: {data['silhouette']:.2f} of 1 (near 0: the shapes "
        "run into each other, the groups are cuts in a cloud).",
        _markets_line(data),
        _cost_line(data),
        *library_fault_lines(data, with_names),
        *data["notes"],
        *_facts(rows),
        *([data["page"]] if data["page"] else []),
        data["recorded"],
    ]


def _head(data: Mapping) -> list[str]:
    return [
        f"Shapes that repeat in {_group_word(data)}: windows of {data['window']} daily bars, "
        f"{day(data['bars_from'])} to {day(data['bars_to'])}, cut down to 5 turning points.",
        f"Each part: matches, difference (95% range), blocks of days. Difference: the return over "
        f"{data['horizon']} bars from the next open, less that of all days of the same market.",
        f"A match counts from the first day on which the last {data['window']} bars fall into the "
        "group. The shape can need some more days to be whole, so its last part can lie in the "
        "figure.",
        "Group | training | unseen",
    ]


def _whole(data: Mapping, with_names: bool) -> str:
    """The text with every group."""
    tail = _tail(data, True, with_names)
    return "\n".join([*_head(data), *map(_group_line, data["rows"]), *tail])


def render(data: Mapping) -> str:
    """The text; groups that do not fit are counted, those with the fewest unseen matches first."""
    with_names = not data["wide"]
    if len(full := _whole(data, with_names)) < MAX_TEXT:
        return full
    lines = [_group_line(row) for row in data["rows"]]
    tail = _tail(data, False, with_names)
    return fit(_head(data), lines, tail, left_out=lambda n: f"and {n} more in .data")


# --- the page ---


def page_blocks(data: Mapping, title: str) -> list[dict]:
    """The text with every group, then each group's centre as a line with its two rows of figures.

    A page has room for all, so it never sends the owner to `.data`.
    """
    whole = _whole(data, with_names=True)
    answer = "\n".join(textwrap.fill(line, WRAP) for line in whole.split("\n"))
    blocks, y = layout([Line(title, 28, bold=True), Line(answer, 13)])
    for row in data["rows"]:
        heading, y = layout(
            [Line(f"Group {row['number']}: {row['shape']}", 18, bold=True)],
            y=y,
            first_id=len(blocks) + 1,
        )
        blocks += heading
        centre = data["centers"][row["group"]].tolist()
        chart = ink_line(f"b{len(blocks) + 1}", centre, x=40, y=y, w=CHART_WIDTH, h=CHART_HEIGHT)
        blocks += [chart] if chart else []
        words = "\n".join(f"{part}: {_figures(row[part])}" for part in ("training", "unseen"))
        under, y = layout(
            [Line(words, 13, mono=True)], y=y + CHART_HEIGHT + 12, first_id=len(blocks) + 1
        )
        blocks += under
    return blocks


def write_page(api: TerminalApi | None, data: Mapping) -> str:
    """Write the page and return the sentence to print, also when it could not be written."""
    title = f"Shapes in {_group_word(data)}: windows of {data['window']} bars"
    key = f"mine-shapes|{data['group']}|{data['window']}|{data['horizon']}"
    try:
        page = write_named_page(key, title, page_blocks(data, title), api).name
    except (ReportError, TerminalApiError, httpx.HTTPError, OSError) as error:
        return f"The page was not written. {error}"
    return f"Open Workspace, Notebook, {page}."
