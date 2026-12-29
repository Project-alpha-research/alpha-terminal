"""Two recorded runs side by side: what changed, what the result did, and what the days can tell.

A prompt that leads here: "What changed between run 12 and run 18, and is one really better?"

    from alpha_terminal.compare_runs import compare
    print(compare(12, 18))

Why it is built this way: two results differ because of the code, the data or a setting, and a
glance at two Sharpe ratios shows none of that. So the code, the data with the settings, and the
result are three separate statements, and a cause is named only when one single thing on record
differs. The source can correct old prices without a word, so the stored bars themselves are
compared and not only their dates. Whether one Sharpe is higher is read from the days both runs saw,
drawn again together (`engine/paired.py`); the text gives the range and picks no run.

`code_changes` and `setting_changes` also tell the story of an idea what changed from step to step.
They read a script and a ledger row, so they can be asked about a run of any kind.

Nothing is fetched or run again. The call writes one ledger row, which adds no try, because both
results were already seen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from difflib import unified_diff

from alpha_terminal.engine.costs import row_pct
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.paired import sharpe_difference
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Reading,
    Recorded,
    RecordedError,
    headlines,
    load_run,
    record_look,
)
from alpha_terminal.engine.run_series import returns_by_bar, side_by_bar
from alpha_terminal.engine.split_bars import bars_line
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.text import cut, day, fit, minute, table

MAX_CODE_LINES = 12
CODE_WIDTH = 90
NOT_ON_RECORD = "not on record"
NOT_SET = "not set"
_DATES = ("First bar", "Last bar", "Number of bars")
_ALWAYS_TOLD = ("Market", "First bar", "Last bar", "Commission")  # also when a row lacks it
_PLURAL = ("dates", "bars")

# Each figure of the table: its key in the readings, its digits and its unit.
_READINGS = {
    "Return a year": ("alphaReturnPerYearPct", 1, "%"),
    "Sharpe": ("sharpeRatio", 2, ""),
    "Worst fall": ("maxDrawdownPct", 1, "%"),
    "Trades": ("totalTrades", 0, ""),
    "Net profit": ("netProfit", 2, ""),
    "Time in a trade": (None, 1, "%"),  # worked out from the stored trades
}


@dataclass
class _Changes:
    """What differs between the two runs: `causes` names each thing, the rest is for the text."""

    code: str = ""
    code_lines: list[str] = field(default_factory=list)
    settings: list[str] = field(default_factory=list)
    causes: list[str] = field(default_factory=list)


def _name(rec: Recorded) -> str:
    return " ".join(part for part in rec.market if part)


def _daily(rec: Recorded) -> bool:
    return bool((rec.bars["ts"] % 86400 == 0).all())


def _beside(name: str, first: Mapping, one: str, second: Mapping, two: str) -> str:
    return f"{name}: {one} in run {first['run_index']}, {two} in run {second['run_index']}."


def code_changes(old: str, new: str) -> list[str]:
    """The lines taken out (-) and put in (+); empty when only spaces at line ends differ."""
    before, after = ([line.rstrip() for line in text.splitlines()] for text in (old, new))
    # The first two lines name the files. A removed line can start with "---" too, so they go by
    # their place; a line of code never starts with "@@", because its sign stands before it.
    changed = [
        line
        for line in list(unified_diff(before, after, n=0, lineterm=""))[2:]
        if not line.startswith("@@")
    ]
    # `text.cut` joins spaces, and in Python code a changed indent is a change.
    return [line if len(line) <= CODE_WIDTH else line[: CODE_WIDTH - 3] + "..." for line in changed]


def _add_code(found: _Changes, first: Recorded, second: Recorded) -> None:
    if first.row["script_sha256"] == second.row["script_sha256"]:
        found.code = "The code is the same."
        return
    if first.row["script_hash"] == second.row["script_hash"]:
        found.code = "The code is the same; only the market line or spaces differ."
        return
    found.code = f"The code differs (- is run {first.run}, + is run {second.run}):"
    found.code_lines = code_changes(first.script, second.script)
    found.causes.append("code")


def _capital(row: Mapping) -> float | None:
    """The capital as the engine read it; None for a test without an account or a usable amount."""
    if row.get("source") != "engine":
        return None
    options = row.get("options") or {}
    try:
        return float(options.get("capital", options.get("initial_capital", 100_000)))
    except (TypeError, ValueError):  # a run that ended with an error may hold any text here
        return None


def rate_words(cost: float) -> str:
    return f"{cost:.2f}% a side" if round(cost, 2) == cost else f"{cost:.4g}% a side"


def _fields(row: Mapping) -> dict[str, tuple[object, str]]:
    """What stands on record beside the settings: each value, and how it is printed."""
    ends = [row.get("bars_from"), row.get("bars_to")]
    stamp = day if all((ts or 0) % 86400 == 0 for ts in ends) else minute
    shown = {
        "Market": (row.get("market"), lambda name: " ".join(filter(None, name.split("|")))),
        "First bar": (ends[0], stamp),
        "Last bar": (ends[1], stamp),
        "Number of bars": (row.get("bar_count"), "{:,}".format),
        "Commission": (row_pct(row), rate_words),
        "Capital": (_capital(row), "{:,.10g}".format),
        "Engine version": (row.get("engine_version"), str),
    }
    return {
        name: (value, NOT_ON_RECORD if value is None else words(value))
        for name, (value, words) in shown.items()
    }


def _hashes(rec: Recorded) -> dict[str, str]:
    return {entry["name"]: entry["sha256"] for entry in rec.row["data"]}


def _file_lines(first: Recorded, second: Recorded) -> list[str]:
    one, two = _hashes(first), _hashes(second)
    lines = []
    for name in dict.fromkeys([*one, *two]):
        if name == "candles" or one.get(name) == two.get(name):
            continue
        shown = cut(name, 24)
        if name in one and name in two:
            lines.append(f"Data file {shown}: its content differs.")
        else:
            reader = first if name in one else second
            lines.append(f"Data file {shown}: only run {reader.run} read it.")
    return lines


def _setting_lines(first: Mapping, second: Mapping) -> dict[str, str]:
    """One line for each setting that differs, by its name."""
    one, two = ((row.get("options") or {}).get("params") or {} for row in (first, second))
    lines = {}
    for name in dict.fromkeys([*one, *two]):
        if name in one and name in two and one[name] == two[name]:
            continue
        shown = [cut(params[name], 30) if name in params else NOT_SET for params in (one, two)]
        label = f"Setting {cut(name, 24)}"
        lines[name] = _beside(label, first, shown[0], second, shown[1])
    return lines


def setting_changes(first: Mapping, second: Mapping) -> list[str]:
    """One sentence for each thing that differs between two ledger rows of any kind.

    A row without a market, a date or a commission is told as such, so no line means the same.
    """
    one, two = _fields(first), _fields(second)
    held = [n for n in one if None not in (one[n][0], two[n][0])]
    differ = [n for n in one if (one[n][0] != two[n][0] if n in held else n in _ALWAYS_TOLD)]
    lines = [_beside(n, first, one[n][1], second, two[n][1]) for n in differ]
    return [*lines, *_setting_lines(first, second).values()]


def _add_data_and_settings(found: _Changes, first: Recorded, second: Recorded) -> None:
    one, two = _fields(first.row), _fields(second.row)
    differ = [name for name in one if one[name][0] != two[name][0]]
    same = [name.lower() for name in one if name not in differ]
    settings, files = _setting_lines(first.row, second.row), _file_lines(first, second)
    if not settings:
        same.append("settings")
    lines = [_beside(n, first.row, one[n][1], second.row, two[n][1]) for n in differ]
    if same:
        lines.append(f"The same in both: {', '.join(same)}.")
    data, changed = ["market"] if "Market" in differ else [], ""
    if any(name in differ for name in _DATES):
        data.append("dates")
    if "Market" not in differ:
        sentence = "The bars are the same."
        if _hashes(first)["candles"] != _hashes(second)["candles"]:
            sentence, changed = bars_line(
                first, second, daily=_daily(first), same_dates="dates" not in data
            )
        lines.append(sentence)
        data += ["bars"] if changed == "bars" else []
    data += ["other data"] if files else []
    found.settings = [*lines, *files, *settings.values()]
    # The data is one cause, whatever part of it differs; one part alone goes by its own name.
    found.causes += data if len(data) < 2 else ["data"]
    found.causes += [name.lower() for name in ("Commission", "Capital") if name in differ]
    found.causes += [f"setting {cut(name, 24)}" for name in settings]
    found.causes += ["engine version"] if "Engine version" in differ else []
    # A split is no change of the data, so it is a cause only when nothing else can be one.
    if not found.causes and changed == "split":
        found.causes.append("split")


def _middle(found: _Changes, shown: Sequence[tuple[str, str]]) -> list[str]:
    """The code and the settings as printed, with how many lines of each are left out."""
    code = [line for kind, line in shown if kind == "code"]
    settings = [line for kind, line in shown if kind == "settings"]
    lines = [found.code, *code]
    if left := len(found.code_lines) - len(code):
        lines.append(
            "1 more changed line is not shown."
            if left == 1
            else f"{left} more changed lines are not shown."
        )
    lines += settings
    if left := len(found.settings) - len(settings):
        lines.append(
            "1 more difference in settings is not shown."
            if left == 1
            else f"{left} more differences in settings are not shown."
        )
    return lines


def _figures(first: Recorded, second: Recorded) -> dict[str, dict[str, float | None]]:
    """Each figure of the table for both runs; None when a run does not have it on record."""
    found = {}
    for label, (key, _, _) in _READINGS.items():
        if key is None:
            one, two = (float(side_by_bar(rec).abs().mean()) * 100 for rec in (first, second))
        else:
            one, two = ((rec.row.get("readings") or {}).get(key) for rec in (first, second))
        gap = None if one is None or two is None else two - one
        found[label] = {"first": one, "second": two, "difference": gap}
    return found


def _table(first: Recorded, second: Recorded, figures: dict) -> str:
    rows = [["", f"Run {first.run}", f"Run {second.run}", "Difference"]]
    for label, (_, digits, unit) in _READINGS.items():
        cells = figures[label]
        row = [label]
        for value in (cells["first"], cells["second"]):
            # Adding 0.0 turns a rounded -0.0 into 0.0.
            shown = None if value is None else round(value, digits) + 0.0
            row.append(NOT_ON_RECORD if shown is None else f"{shown:,.{digits}f}{unit}")
        gap = cells["difference"]
        if gap is None:
            row.append(NOT_ON_RECORD)
        elif not round(gap, digits):
            row.append("about 0" if gap else "0")
        else:
            row.append(f"{gap:+,.{digits}f}{' points' if unit else ''}")
        rows.append(row)
    return table(rows)


def _two(value: float) -> str:
    return f"{round(value, 2) + 0.0:.2f}"


def _range_lines(first: Recorded, second: Recorded, found: dict, other_days: bool) -> list[str]:
    unit = "days" if _daily(first) else "bars"
    low, high, gap = (_two(found[key]) for key in ("low", "high", "difference"))
    saw = f"On the {found['bars']:,} {unit} both runs saw, "
    if not found["difference"]:
        line = f"{saw}both runs have the same Sharpe, with a 95% range of the difference"
    else:
        way = "higher" if found["difference"] > 0 else "lower"
        line = f"{saw}run {second.run} has a Sharpe {gap.lstrip('-')} {way}, with a 95% range"
    told = "The range does not hold 0."
    if found["low"] <= 0 <= found["high"]:
        told = f"So these {unit} cannot tell the two apart."
    lines = [f"{line} from {low} to {high}. {told}"]
    if other_days:
        lines.append(
            f"On these {unit} the Sharpe of run {first.run} is {_two(found['first'])} and of run "
            f"{second.run} {_two(found['second'])}. The table is for all {unit} of each run, so "
            "its figures can differ."
        )
    return lines


def _sharpe_lines(first: Recorded, second: Recorded) -> tuple[list[str], dict | None]:
    """Whether one Sharpe is higher on the common days, and how many tries stand on the market."""
    sizes = {rec.market[1] for rec in (first, second)} - {""}
    if len(sizes) > 1:
        line = (
            "The bars differ in size, so their Sharpe ratios are not set side by side day by day."
        )
        return [line], None
    one, two = returns_by_bar(first), returns_by_bar(second)
    found = sharpe_difference(one, two, first.per_year, f"{first.run}|{second.run}")
    if found is None:
        lines = ["Too few common days (or returns that do not vary) for a range."]
    else:
        lines = _range_lines(first, second, found, not one.index.equals(two.index))
    if first.row["market"] == second.row["market"]:
        lines.append(_tries_line(first, ranged=found is not None))
    return lines, found


def _tries_line(rec: Recorded, *, ranged: bool) -> str:
    try:
        tries = earlier_looks(read_rows(), rec.row["market"], "")[0]
    except LedgerError as error:
        return f"The tries on {_name(rec)} could not be counted: {error}"
    stand = "There is 1 try" if tries == 1 else f"There are {tries:,} tries"
    line = (
        f"{stand} on {_name(rec)}. When the best of many tries is picked, its lead is usually "
        "too large."
    )
    return f"{line} This range does not allow for that." if ranged else line


def _results_differ(first: Recorded, second: Recorded, figures: dict) -> bool:
    if any(cells["difference"] for cells in figures.values()):
        return True
    # A bar without a trade returns 0, so more bars alone are no other result.
    one, two = (returns_by_bar(rec) for rec in (first, second))
    return not one[one != 0].equals(two[two != 0])


def _reason(causes: Sequence[str], differ: bool) -> str:
    """The cause, only when one single thing on record differs."""
    if not causes:
        if not differ:
            return "No difference was found."
        return (
            "Nothing on record differs, but the results do. A script with random numbers and no "
            "seed can do this."
        )
    if len(causes) == 1:
        only = f"Only the {causes[0]} {'differ' if causes[0] in _PLURAL else 'differs'}"
        if differ:
            return f"{only}, so the difference in the result comes from it."
        return f"{only}, and the results are the same."
    named = causes if len(causes) <= 6 else [*causes[:5], f"{len(causes) - 5} more"]
    listed = f"{', '.join(named[:-1])} and {named[-1]} {'both' if len(named) == 2 else 'all'}"
    return (
        f"{listed[0].upper()}{listed[1:]} changed, so this comparison cannot say which of them "
        "moved the result. Change one at a time."
    )


def _head(first: Recorded, second: Recorded) -> list[str]:
    lines = headlines(first, second)
    if first.market[0] == second.market[0]:
        return lines
    line = f"Two different markets, {_name(first)} and {_name(second)}"
    same_size = first.market[1] == second.market[1]
    return [f"{line}, compared on the days both hold." if same_size else f"{line}.", *lines]


def compare(first_run: int, second_run: int) -> Reading:
    """What differs between two recorded backtests, and whether one Sharpe is higher.

    `data` holds the causes, the figures of the table and the range of the Sharpe difference.
    """
    try:
        first, second = load_run(first_run), load_run(second_run)
    except RecordedError as problem:
        return Reading(str(problem), {})
    found = _Changes()
    _add_code(found, first, second)
    _add_data_and_settings(found, first, second)
    figures = _figures(first, second)
    sharpe_lines, sharpe = _sharpe_lines(first, second)
    reason = _reason(found.causes, _results_differ(first, second, figures))
    recorded = record_look(second.row, "compare", {"with": first.run})
    # `fit` takes lines away from the end, and the code lines are the first to go.
    items = [("settings", line) for line in found.settings]
    items += [("code", line) for line in found.code_lines[:MAX_CODE_LINES]]
    text = fit(
        _head(first, second),
        items,
        [_table(first, second, figures), *sharpe_lines, reason, SURVIVORS, recorded],
        left_out=lambda _: "",  # `_middle` says it, beside the lines it is about
        draw=lambda shown: _middle(found, shown),
    )
    return Reading(text, {"causes": found.causes, "figures": figures, "sharpe": sharpe})
