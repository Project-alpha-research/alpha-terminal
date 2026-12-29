"""The short table of `run_idea`: one line for each version and market of a setup.

Why it is built this way: several runs of one setup are read side by side, so that a good one is
never seen without the others. This module only draws; `run.py` makes the runs, and each figure
comes from the data of the run itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha_terminal.engine.data_flags import Span, by_kind, fault_lines, largest_faults
from alpha_terminal.setup_lab.controls import FEW_MATCHES, TRADES, kept_matches
from alpha_terminal.setup_lab.report import percent
from alpha_terminal.setup_lab.study import match_spans
from alpha_terminal.text import table

STAR = (
    "* The days of the rule lie close together, so trades that do not overlap are counted, for "
    "each h in turn."
)
FEW = f"No range: fewer than {FEW_MATCHES} matches."
NAMED = 20  # runs named in one sentence before the rest is only counted


@dataclass
class Table:
    """The runs of one table: those made, those that failed and those left out."""

    done: list[tuple[str, object, dict]] = field(default_factory=list)  # market, version, data
    failed: dict[str, list] = field(default_factory=dict)  # the runs or markets of each reason
    unread: dict[str, Exception] = field(default_factory=dict)  # why a market has no bars
    left: list[str] = field(default_factory=list)
    bars: dict[str, pd.DataFrame | None] = field(default_factory=dict)  # None: they did not load


def _name(symbol: str, version: object) -> str:
    return symbol if version is None else f"{symbol} {version}"


def names_of(runs: Sequence[tuple[str, object]]) -> str:
    more = f" and {len(runs) - NAMED} more" if len(runs) > NAMED else ""
    return ", ".join(_name(*run) for run in runs[:NAMED]) + more


def _bare(value: float | None) -> str:
    return percent(value).rstrip("%")


def _cells(row: dict) -> list[str]:
    """The figures of one horizon; the head of the table says that they are percents."""
    if not row["n"]:
        return ["no match", "", "", "", ""]
    # The reason stands once under the table: here it would widen every line and push runs out.
    limits = "no range"
    if row["range"] is not None:
        limits = " to ".join(_bare(end) for end in row["range"])
    return [
        _bare(row["mean"]),
        _bare(row["random_mean"]),
        f"{_bare(row['diff'])} ({limits})",
        _bare(row["earlier"]["mean"]),
        _bare(row["recent"]["mean"]),
    ]


def _matches_cell(data: dict) -> str:
    """The separate matches; as trades, those of each horizon in the order of the table."""
    if data["counted"] != TRADES:
        return str(len(data["match_bars"]))
    return "/".join(str(row["n"]) for row in data["horizons"].values()) + "*"


def _has_star(made: Table) -> bool:
    return any(data["counted"] == TRADES for *_, data in made.done)


def cell_lines(made: Table) -> list[str]:
    """What stands once under the table: the star, and why a cell has no range."""
    counts = [row["n"] for *_, data in made.done for row in data["horizons"].values()]
    return [
        *([STAR] if _has_star(made) else []),
        *(["No range: one match."] if 1 in counts else []),
        *([FEW] if any(1 < n < FEW_MATCHES for n in counts) else []),
    ]


def table_text(made: Table) -> str:
    first = made.done[0][2]
    head = ["market", "version", "matches"]
    for horizon in first["horizons"]:
        head += [f"h={horizon} mean", "random", "difference (95% range)", "earlier", "recent"]
    rows = [
        [
            symbol,
            "-" if version is None else str(version),
            _matches_cell(data),
            *(cell for row in data["horizons"].values() for cell in _cells(row)),
        ]
        for symbol, version, data in made.done
    ]
    after = "after costs" if first["commission_pct"] > 0 else "not after costs"
    # A run with a star does not count separate matches.
    over = " over h bars" if _has_star(made) else ", h bars after each separate match"
    title = f"Setup Lab, daily bars. Mean % {after}{over}."
    return f"{title}\n{table([head, *rows])}"


def bar_fault_lines(made: Table) -> list[str]:
    """The faults in the bars of each market with a line, once however many versions it has.

    A match is open on a jump when one of the runs on that market had it open.
    """
    spans: dict[str, list[Span]] = {}
    for symbol, _, data in made.done:
        ts, matches = made.bars[symbol]["ts"].to_numpy(dtype=np.int64), data["match_bars"]
        own = spans.setdefault(symbol, [])
        for horizon in data["horizons"]:
            own += match_spans(ts, kept_matches(matches, data["counted"], horizon), [horizon])
    found = {symbol: largest_faults(made.bars[symbol], own) for symbol, own in spans.items()}
    return fault_lines(by_kind(found), len(found))


def repeat_lines(made: Table) -> list[str]:
    """The sentence that names the earlier run of each line of the table that is no new test."""
    old = [(s, v, data["repeat"].run) for s, v, data in made.done if data["repeat"].run]
    named = ", ".join(
        f"{_name(symbol, version)} (run {run})" for symbol, version, run in old[:NAMED]
    )
    more = f" and {len(old) - NAMED} more" if len(old) > NAMED else ""
    return [f"Made before with the same matches and settings: {named}{more}."] if old else []


def lookahead_lines(made: Table) -> list[str]:
    """The two sentences of the look-ahead check, each with every run it is true for."""
    flagged, unchecked = [], []
    for symbol, version, data in made.done:
        check = data["lookahead"]
        for count, runs in ((len(check["flags"]), flagged), (check["errors"], unchecked)):
            if count:
                runs.append(f"{_name(symbol, version)} ({count} of {check['checked']})")
    lines = []
    if flagged:
        lines.append(
            f"Look-ahead suspected in {', '.join(flagged)}: the rule gave a different answer at "
            "that many of the bars checked when later bars were removed or changed."
        )
    if unchecked:
        lines.append(
            f"Look-ahead not checked everywhere in {', '.join(unchecked)}: the rule raised an "
            "error on that many cut copies of the bars."
        )
    return lines
