"""The text of a rule taken apart, short enough for the assistant to quote whole.

The versions that cannot be told apart from the full rule stand first, because they answer the
owner's question. A rule of many parts makes a long text, so it is drawn wide first and then in
tighter forms: names are cut and equal sentences are said once, before any version is left out. It
only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from dataclasses import dataclass

from alpha_terminal.setup_lab.conditions import sentence
from alpha_terminal.setup_lab.confirm import suspicion_line
from alpha_terminal.setup_lab.report import costs_line, market_line, percent
from alpha_terminal.text import MAX_TEXT, cut, fit

CONDITION = "condition"
TIME_LIMIT = "time limit"
DEFAULT_RISK = 2.0  # average ranges, for a target without a stop
LONGER = 5  # times the time limit, for the version that stands for "no time limit"
EACH_BAR = "Each bar that met the rule counts, so the figures differ a little from setup_lab's."
LEGEND = (
    "Each line: bars, mean (earlier | recent third of the time). Under each part, without it: also "
    "the full rule's mean less that (95% range)."
)
SAME = (
    "the result cannot be told apart from the full rule, so the simpler rule is as good a "
    "description"
)
LONGER_LIMIT = "A trade must end some day, so the time limit is made longer, not removed."
ALONE = (
    "Each part is removed alone. Two parts that do the same job can both look useless; removing "
    "both was not tested."
)
FEW = "With few matches the ranges are wide, and a part that works can also look like this."


@dataclass(frozen=True)
class _Form:
    """How tight the text is drawn."""

    name_chars: int  # of a condition, under the rule
    rule_chars: int
    notes: int  # look-ahead notes in full; the others are named
    grouped: bool  # the sentence on the parts that change nothing is said once for all of them


FORMS = (
    _Form(60, 400, 2, grouped=False),
    _Form(40, 400, 2, grouped=False),
    _Form(60, 400, 2, grouped=True),
    _Form(20, 200, 1, grouped=True),
)


def count_bars(count: int) -> str:
    return f"{count} bar{'' if count == 1 else 's'}"


def _leave(data: dict) -> str:
    """How the rule leaves, in one or two sentences."""
    exits = data["exits"]
    if exits is None:
        return f"Leave at the close {count_bars(data['horizon'])} later."
    ways = []
    if exits["stop_atr"] is not None:
        ways.append(f"at the stop ({exits['stop_atr']:g} average ranges)")
    if exits["target_r"] is not None:
        ways.append(f"at the target ({exits['target_r']:g} times the risk)")
    comma = "," if len(ways) > 1 else ""
    text = f"Leave {', '.join(ways)}{comma} or after {count_bars(exits['max_bars'])}."
    if exits["stop_atr"] is None:
        text += f" There is no stop; the risk is taken as {DEFAULT_RISK:g} average ranges."
    return text


def _holds_0(row: dict) -> bool:
    return row["range"] is not None and row["range"][0] <= 0 <= row["range"][1]


def _figures(row: dict) -> str:
    return (
        f"{count_bars(row['n'])}, {percent(row['mean'])} "
        f"({percent(row['earlier']['mean'])} | {percent(row['recent']['mean'])})"
    )


def _did(row: dict) -> str:
    """What the part had thrown away, or the trades that it ended."""
    if row["kind"] == CONDITION:
        thrown = row["thrown"]
        mean = f", {percent(thrown['mean'])}" if thrown["n"] else ""
        return f"threw away {count_bars(thrown['n'])}{mean}"
    ended = row["ended"]
    if not ended["n"]:
        return "ended no trade"
    other = "with the longer one" if row["kind"] == TIME_LIMIT else "without"
    trades = "1 trade" if ended["n"] == 1 else f"{ended['n']} trades"
    return (
        f"ended {trades}, {percent(ended['mean'])} with it, "
        f"{percent(ended['mean_without'])} {other}"
    )


def _compared(row: dict, data: dict) -> str:
    """The figures of one version beside the full rule."""
    if row["range"] is None:
        limits = f"no range: all bars fall in one block of {data['block_days']} days"
    else:
        limits = " to ".join(f"{value * 100:+.2f}" for value in row["range"])
    every = "every bar: " if row["kind"] == CONDITION and len(data["conditions"]) == 1 else ""
    return (
        f"{every}{_figures(row)}; difference {row['diff'] * 100:+.2f} points ({limits}); "
        f"{_did(row)}"
    )


def _lead(row: dict, data: dict, form: _Form) -> str:
    if row["kind"] == TIME_LIMIT:
        limit = data["exits"]["max_bars"]
        longer = f"A time limit of {count_bars(limit * LONGER)}"
        if _holds_0(row):
            return f"{longer} cannot be told apart from {limit}."
        return f"{longer} instead of {limit}:"
    without = f"Without '{cut(row['part'], form.name_chars)}'"
    return f"{without} {SAME}." if _holds_0(row) else f"{without}:"


def _version_lines(data: dict, form: _Form) -> list[str]:
    """The versions that cannot be told apart first, then the others, each in the rule's order."""
    ordered = sorted(data["versions"][1:], key=lambda row: not _holds_0(row))
    same = [row for row in ordered if _holds_0(row) and row["kind"] != TIME_LIMIT]
    if not form.grouped or len(same) < 2:
        same = []
    lines = [
        f"'{cut(row['part'], form.name_chars)}': {_compared(row, data)}"
        if row in same
        else f"{_lead(row, data, form)}\n  {_compared(row, data)}"
        for row in ordered
    ]
    if same:
        # One item with the first version, so that the count of what is left out stays true.
        lines[0] = f"Without each of these alone {SAME}:\n{lines[0]}"
    return lines


def _notes(data: dict, form: _Form) -> list[str]:
    """The notes on the data, then look-ahead: the first in full, the others by name."""
    found = [(name and cut(name, form.name_chars), fact) for name, fact in data["lookahead"]]
    lines = [suspicion_line(name, fact) for name, fact in found[: form.notes]]
    more = dict.fromkeys(f"'{name or 'the whole rule'}'" for name, _ in found[form.notes :])
    if more:
        lines.append(f"The look-ahead check also has a note on: {', '.join(more)}.")
    return [*data["notes"], *lines]


def _head(data: dict, form: _Form) -> list[str]:
    recent = data["too_recent"]
    late = (
        f" {recent} more {'is' if recent == 1 else 'are'} too recent: the longest version needs "
        f"{count_bars(data['longest'])} after them."
    )
    start = f" Bars count from bar {data['first']} (average range)."
    return [
        market_line(data, "Rule taken apart"),
        *([data["bars_note"]] if data["bars_note"] else []),
        cut(sentence(dict.fromkeys(data["conditions"])), form.rule_chars),
        f"{_leave(data)} Long only. {costs_line(data['commission_pct'], data['commission_from'])}",
        *_notes(data, form),
        EACH_BAR + (start if data["first"] > data["warmup"] else ""),
        f"The full rule: {_figures(data['versions'][0])}." + (late if recent else ""),
        LEGEND,
    ]


def render_apart(data: dict) -> str:
    tail = [
        ALONE,
        FEW,
        *([LONGER_LIMIT] if data["exits"] else []),
        f"{len(data['versions'])} versions, each one a try (run {data['run_id']})."
        if data["run_id"]
        else "Not recorded; not in the try count.",
    ]
    for form in FORMS:
        head, lines = _head(data, form), _version_lines(data, form)
        if len("\n".join([*head, *lines, *tail])) < MAX_TEXT:
            break
    return fit(
        head,
        lines,
        tail,
        left_out=lambda n: f"{n} more versions are left out here for length." if n else "",
    )
