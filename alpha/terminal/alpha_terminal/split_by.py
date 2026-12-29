"""A recorded run split by an outside series: by the VIX, by funding, by crowded positions.

Prompts that lead here: "Does this only work when the VIX is low?" and "Is run 12 worse when
funding is very high?"

    from alpha_terminal.split_by import split_by
    print(split_by(12, "VIXCLS"))

Why it is built this way: a figure on a day is easy to put beside the return of the same day, and
then the split knows the future. Here the return into a bar belongs to the value that was known at
the close of the bar before, from `context.known_on`, and a group that depends on a series' own
history uses only the bars up to that one. Nothing runs again: the returns and the trades are the
stored ones. The groups are looked at after the run was known, so each group with a bar counts as
one try, and the text says that a rule made from one needs its own test.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd

from alpha_terminal.context import known_on
from alpha_terminal.context.sources import BY_SYMBOL, COT, find_series
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.split import last_third
from alpha_terminal.fall_warnings import warning, warning_line
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.text import MAX_TEXT, Reading, fit, table

NOT_KNOWN = "not known"
FEW_BARS = 30
_VIX = ([15, 20, 30], ["under 15", "15 to 20", "20 to 30", "over 30"])
_CROWDING = ([10, 90], ["under 10", "10 to 90", "over 90"])
_SLOPE = ([0], ["under 0", "0 and over"])
_FIXED = {
    "VIXCLS": _VIX,
    "recession": ([0.5], ["no", "yes"]),
    "T10Y2Y": _SLOPE,
    "T10Y3M": _SLOPE,
}
_FUNDING = ("funding", "funding_binance")
_TOP = ("not in the top 5%", "in the top 5%")
_THIRDS = ("lowest third", "middle third", "highest third")
_WINDOWS = {_TOP[0]: 365, _THIRDS[0]: 756}  # the bars that a group named by a place looks back on
_AFTERWARDS = "The day of the high is only known afterwards. This describes the past."
_BEFORE = (
    "The return into a bar belongs to the value known at the close of the bar before. Returns are "
    "means a year; the recent part is the last third of the time."
)
_MARKET_ALONE = (
    "The market's returns leave dividends and interest out; the run's returns hold the ones it "
    "was tested with."
)
_NEW_IDEA = (
    "The groups were looked at after the run was known. A rule made from one is a new idea and "
    "needs its own test."
)


def _place(values: np.ndarray, window: int, least: int) -> np.ndarray:
    """Where each value stands in its own last `window` bars, from 0 to 1; nan before `least` of
    them. Equal values share the middle of their places, so a series that rests is not at the top.
    """
    rolling = pd.Series(values, dtype="float64").rolling(window, min_periods=least)
    return ((rolling.rank() - 0.5) / rolling.count()).to_numpy()


def _named(edges: Sequence[float]) -> list[str]:
    shown = [f"{edge:g}" for edge in edges]
    between = [f"{low} to {high}" for low, high in zip(shown, shown[1:], strict=False)]
    return [f"under {shown[0]}", *between, f"{shown[-1]} and over"]


def _fixed(name: str) -> tuple[list[float], list[str]] | None:
    """The edges and group names of a series whose groups are made from its values themselves."""
    return _CROWDING if name.endswith("_crowding") else _FIXED.get(name)


def group_bars(
    name: str, values: np.ndarray, edges: Sequence[float] | None = None
) -> tuple[list[str], np.ndarray]:
    """The names of the groups, and for each bar the number of its group; -1 is not known.

    `values` holds what was known at the close of each bar. A lower edge belongs to the group above
    it.
    """
    values = np.asarray(values, dtype="float64")
    if edges:
        cuts = sorted(set(edges))
        names = _named(cuts)
    elif fixed := _fixed(name):
        cuts, names = fixed
    elif name in _FUNDING:
        values = _place(values, _WINDOWS[_TOP[0]], 180)
        cuts, names = [0.95], list(_TOP)
    else:
        values = _place(values, _WINDOWS[_THIRDS[0]], 252)
        cuts, names = [1 / 3, 2 / 3], list(_THIRDS)
    codes = np.searchsorted(cuts, values, side="right")
    return list(names), np.where(np.isnan(values), -1, codes)


def _asked(edges: object, fall: object, within: object) -> None:
    """A setting that cannot be used is one sentence, before anything is read."""

    def number(value: object) -> bool:
        real = isinstance(value, Real) and not isinstance(value, bool)
        return real and math.isfinite(value)

    listed = isinstance(edges, Sequence) and not isinstance(edges, str)
    if edges is not None and not (listed and all(map(number, edges))):
        raise RecordedError("edges= takes numbers, such as [18, 25].")
    if not number(fall) or not 0 < fall < 100:
        raise RecordedError("fall= is a percentage between 0 and 100, such as 10.")
    if not isinstance(within, int) or isinstance(within, bool) or within < 1:
        raise RecordedError("within= is a whole number of bars, 1 or more, such as 63.")


class _Split:
    """The run cut into the groups; every figure of a group comes from here."""

    def __init__(self, rec: Recorded, names: list[str], codes: np.ndarray) -> None:
        stamps = rec.bars["ts"].to_numpy(dtype="int64")
        self.names, self.codes = names, codes
        self.close = rec.bars["close"].to_numpy(dtype="float64")
        self.per_year = float(rec.row.get("bars_per_year") or rec.per_year)
        # The state that the return into each bar belongs to; the first bar has no bar before it.
        self.before = np.r_[-1, codes[:-1]]
        self.returns = np.zeros(len(stamps))
        times = np.array(rec.result["ts"], dtype="int64")
        self.returns[np.searchsorted(stamps, times)] = rec.result["returns"]
        self.market = np.r_[0.0, self.close[1:] / self.close[:-1] - 1]
        self.recent = stamps >= last_third(stamps[0], stamps[-1])
        trades = rec.result["trades"]
        entered = np.searchsorted(stamps, np.array([t["entry_ts"] for t in trades], dtype="int64"))
        self.traded = self.before[entered] if trades else np.zeros(0, dtype="int64")
        self.won = np.array([(t["pnl"] or 0.0) > 0 for t in trades], dtype=bool)

    def _a_year(self, returns: np.ndarray, mask: np.ndarray) -> float | None:
        return float(returns[mask].mean()) * self.per_year * 100 if mask.any() else None

    def group(self, code: int) -> dict:
        mask = self.before == code
        mask[0] = False  # there is no return into the first bar
        traded = self.traded == code
        earlier, recent = mask & ~self.recent, mask & self.recent
        return {
            "name": NOT_KNOWN if code < 0 else self.names[code],
            "code": code,
            "bars": int(mask.sum()),
            "share": float(mask.sum() / (len(mask) - 1)),
            "run": self._a_year(self.returns, mask),
            "market": self._a_year(self.market, mask),
            "trades": int(traded.sum()),
            "winners": int(self.won[traded].sum()),
            "earlier": self._a_year(self.returns, earlier),
            "earlier_bars": int(earlier.sum()),
            "recent": self._a_year(self.returns, recent),
            "recent_bars": int(recent.sum()),
        }

    def groups(self) -> list[dict]:
        return [self.group(code) for code in (*range(len(self.names)), -1)]


def _pct(value: float | None) -> str:
    return NOT_DEFINED if value is None else f"{value:+.1f}%"


def _table(groups: Sequence[dict]) -> str:
    rows = [
        ["Group", "Bars", "Run a year", "Market a year", "Trades", "Earlier part", "Recent part"]
    ]
    for group in groups:
        won = f", {group['winners'] / group['trades']:.0%} won" if group["trades"] else ""
        few = " (few bars)" if group["bars"] < FEW_BARS else ""
        rows.append(
            [
                f"{group['name']}{few}",
                f"{group['bars']:,} ({group['share']:.0%})",
                _pct(group["run"]),
                _pct(group["market"]),
                f"{group['trades']}{won}",
                f"{_pct(group['earlier'])} ({group['earlier_bars']:,})",
                f"{_pct(group['recent'])} ({group['recent_bars']:,})",
            ]
        )
    return table(rows)


def _written(
    head: list[str],
    groups: list[dict],
    middle: list[str],
    warnings: dict[str, str],
    tail: list[str],
) -> str:
    """The text with as much as fits: the groups with the fewest bars lose their warning line
    first, then, with very many groups, their row of the table."""
    largest = sorted(groups, key=lambda group: -group["bars"])

    def lines_gone(gone: int) -> str:
        if not gone:
            return ""
        whose = "group" if gone == 1 else f"{gone} groups"
        lines = "line" if gone == 1 else "lines"
        verb = "is" if gone == 1 else "are"
        return (
            f"The warning {lines} of the {whose} with the fewest bars {verb} left out: the text "
            "would be too long."
        )

    lined = [group["name"] for group in largest if group["name"] in warnings]
    text = fit(
        [*head, _table(groups), *middle],
        lined,
        tail,
        left_out=lines_gone,
        draw=lambda kept: [line for name, line in warnings.items() if name in kept],
    )
    if len(text) < MAX_TEXT:
        return text
    return fit(
        head,
        largest,
        [*middle, *([lines_gone(len(lined))] if lined else []), *tail],
        left_out=lambda gone: f"{gone} groups with the fewest bars are not shown; use fewer edges.",
        draw=lambda kept: [_table([group for group in groups if group in kept])],
    )


def _series_lines(asked: str, column: str, read: str, told: str, names: list[str]) -> list[str]:
    lines = [f"Split by {told}"]
    if asked != column:
        lines.append(f"{asked} is read through {read}, its place in its last 3 years.")
    if window := _WINDOWS.get(names[0]):
        lines.append(f"The groups are its place in its own last {window} bars up to that bar.")
    if read == "recession":
        lines.append("A recession is counted from the day it was announced.")
    return lines


def _settings(
    read: str, edges: Sequence[float] | None, symbol: str, fall: float, within: int
) -> dict:
    """What was used and not what was typed, so that equal groups are one look in the record."""
    cuts = sorted({float(edge) for edge in edges or ()})
    fixed = _fixed(read)
    if fixed and cuts == fixed[0]:
        cuts = []
    settings = {"series": read, "edges": cuts or None, "fall": fall, "within": within}
    if read in BY_SYMBOL:
        # Another coin gives other groups, so it is another look and its tries count too.
        settings["symbol"] = symbol.upper()
    return settings


def _trades_line(split: _Split) -> str:
    count = len(split.won)
    if not count:
        return "The run has no trade."
    return f"All {count} trades: {split.won.sum() / count:.0%} winners."


def _base_line(whole: dict, fall: float, within: int) -> str:
    if whole["base"] is None:
        return f"As a warning: not read, because the run has no bar with {within} later bars."
    return (
        f"As a warning: a close at least {fall:g}% lower within the next {within} bars came after "
        f"{whole['base']:.1%} of all {whole['counted']:,} counted bars (the base rate)."
    )


def split_by(
    run: int,
    series: str,
    *,
    edges: Sequence[float] | None = None,
    symbol: str | None = None,
    fall: float = 10,
    within: int = 63,
) -> Reading:
    """The recorded test `run` in the groups of the outside series `series`.

    `edges=[18, 25]` makes your own groups. `symbol` is the coin or the stock of a series that has
    one; it comes from the run when you leave it out. `fall` and `within` say what the warning part
    calls a fall: a close that many percent lower within that many bars.
    """
    try:
        _asked(edges, fall, within)
        rec = load_run(run)
        asked, read = str(series), find_series(str(series))
        market, _, kind = read.rpartition("_")
        crowded = kind == "speculators" and market in COT and not edges
        if crowded:
            read = f"{market}_crowding"
        column = read if crowded else asked
        symbol = symbol or rec.market[0]
        known = known_on(rec.bars, [column], symbol)
    except (RecordedError, LocalDataError) as error:
        return Reading(str(error), {})
    if len(rec.bars) < 2:
        return Reading(f"Run {run} has one bar, so it has no return to split.", {})
    names, codes = group_bars(read, known[column].to_numpy(dtype="float64"), edges)
    split = _Split(rec, names, codes)
    groups = [group for group in split.groups() if group["bars"]]
    found = {
        group["name"]: warning(split.close, codes == group["code"], fall=fall, within=within)
        for group in groups
        if group["code"] >= 0
    }
    whole = warning(split.close, codes >= 0, fall=fall, within=within)
    settings = _settings(read, edges, symbol, fall, within)
    recorded = record_look(rec.row, "split_by", settings, variants=len(groups))
    income = {"alphaDividends", "alphaCashInterest"} & set(rec.row.get("readings") or {})
    head = [
        rec.headline(),
        *_series_lines(asked, column, read, known.attrs["known"][0], names),
        _BEFORE,
        *([_MARKET_ALONE] if income else []),
    ]
    middle = [_trades_line(split), _base_line(whole, fall, within)]
    lines = {}
    if whole["base"] is not None:
        lines = {name: warning_line(name, reading, within) for name, reading in found.items()}
    tail = [
        *([_AFTERWARDS] if lines else []),
        _NEW_IDEA,
        f"The bars fall into {len(groups)} group{'' if len(groups) == 1 else 's'}.",
        SURVIVORS,
        recorded,
    ]
    for group in groups:
        group["warning"] = found.get(group["name"])
    data = {"groups": groups, "group_of_bar": codes.tolist(), "base": whole["base"]}
    return Reading(_written(head, groups, middle, lines, tail), data)
