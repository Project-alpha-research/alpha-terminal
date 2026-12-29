"""Every setting of a rule on one page, with the middle one and the equal average beside the best.

A prompt that leads here: "How much does run 12 depend on its settings?"

    from alpha_terminal.versions import all_versions
    print(all_versions(12, {"fast": "5,10,20", "slow": "50:200:50"}))

`run_python` stops after 120 s and then returns nothing at all. For a long grid, send `timeout` 600
and `seconds=540`.

Why it is built this way: a walk-forward names the best setting, and the best of many is chosen
after the fact. Here each version of the recorded run is run again on the same bars with the same
cost and capital, and all results stand side by side: a wide area and one lucky point then look
different to the eye. The middle version and the equal average need no choice, so they show what a
person without hindsight would have had. The call writes one ledger row, and each version that ran
is one try, because the owner may keep the best one; the run's own settings count again.
"""

from __future__ import annotations

import io
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace

import numpy as np
from lse_terminal.backtest.research import expand_param_spec

from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Reading,
    Recorded,
    RecordedError,
    load_run,
    record_look,
    rerun,
)
from alpha_terminal.engine.settings_read import name_list, reads_line, recording, settings_seen
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures, sharpe_per_bar
from alpha_terminal.engine.walkforward import returns_of
from alpha_terminal.engine.walkforward_inputs import lists_as_text
from alpha_terminal.engine.walkforward_window import on_bars
from alpha_terminal.reports.words import NOT_DEFINED, text_table
from alpha_terminal.text import cut
from alpha_validation.dsr import expected_max_sharpe

MAX_VERSIONS = 200
MAX_ROWS, MAX_COLUMNS = 15, 14  # of the map
MAX_LISTED = 60  # results printed one by one
MAX_CHARS = 2900
_WIDE = "The map is too wide to print; use fewer values."
_USAGE = (
    "Give the settings and their values, such as "
    'all_versions(12, {"fast": "5,10,20", "slow": "50:200:50"}).'
)
_LATE = "late"

Settings = dict[str, float]


@dataclass(frozen=True)
class _Version:
    """One setting of the rule and its figures; `sharpe` is None when it is not defined."""

    settings: Settings
    sharpe: float | None = None
    per_bar_sharpe: float | None = None
    per_year_pct: float = 0.0
    worst_fall_pct: float = 0.0
    gained: bool = False
    problem: str = ""  # why there are no figures: `_LATE`, or the error of the rerun

    def cell(self) -> str:
        if self.problem:
            return "-" if self.problem == _LATE else "error"
        return "no Sharpe" if self.sharpe is None else f"{self.sharpe:.2f}"

    def row(self, name: str, settings: str) -> list[str]:
        shown = NOT_DEFINED if self.sharpe is None else f"{self.sharpe:.2f}"
        year, fall = f"{self.per_year_pct:+.1f}%", f"{self.worst_fall_pct:.1f}%"
        return [name, settings, year, shown, fall]


@dataclass(frozen=True)
class _Grid:
    values: dict[str, list[float]]  # each setting and its values, whole ones as integers
    own: Settings  # what the run itself used for these settings

    @property
    def size(self) -> int:  # not `__len__`, which cannot hold a very large number
        return math.prod(len(v) for v in self.values.values())

    @property
    def moving(self) -> list[str]:
        return [name for name, values in self.values.items() if len(values) > 1]

    def at(self, place: int) -> Settings:
        """Version `place` in grid order, the last setting moving first. A grid can hold more
        versions than fit in memory, so they are never all written out."""
        found = {}
        for name in reversed(self.values):
            place, k = divmod(place, len(self.values[name]))
            found[name] = self.values[name][k]
        return {name: found[name] for name in self.values}

    def taken(self) -> Iterator[Settings]:
        n = self.size
        if n <= MAX_VERSIONS:
            return map(self.at, range(n))
        return (
            self.at(min(int(k), n - 1)) for k in np.linspace(0, float(n - 1), MAX_VERSIONS).round()
        )


def _name(settings: Mapping[str, float], size: int = 60) -> str:
    return cut(", ".join(f"{cut(k, 20)} {v:.6g}" for k, v in settings.items()), size)


def _settings_read(rec: Recorded, params: Mapping) -> tuple[dict, str]:
    """The numeric settings the script reads with these `params`, each with the value it got."""
    with settings_seen() as seen:
        try:
            rerun(replace(rec, script=recording(rec.script)), params=params)
        except RecordedError as error:
            return seen, str(error)
    return seen, ""


def _read_grid(rec: Recorded, asked: object) -> _Grid:
    """The grid with its values as the script wants them, and the run's own settings.

    `expand_param_spec` gives floats and pandas refuses `rolling(10.0)`, so a whole value is an
    integer unless the script's own default for that name is a float.
    """
    if not isinstance(asked, Mapping) or not asked:
        raise RecordedError(_USAGE)
    try:
        # Steps of 0.1 add up to 0.30000000000000004, which would not match a run at 0.3.
        expanded = {
            str(k): list(dict.fromkeys(float(f"{v:.12g}") for v in expand_param_spec(spec)))
            for k, spec in asked.items()
        }
    except ValueError as error:
        raise RecordedError(f"The grid cannot be read: {error}.") from None
    others = {k: v for k, v in rec.params.items() if k not in expanded}
    defaults, _ = _settings_read(rec, others)
    own, problem = _settings_read(rec, rec.params)
    if problem:
        raise RecordedError(problem)
    values = {
        name: [
            int(v) if v.is_integer() and not isinstance(defaults.get(name), float) else v
            for v in found
        ]
        for name, found in expanded.items()
    }
    # A setting whose default is None is seen only when it gets a number.
    first, _ = _settings_read(rec, {**rec.params, **{k: v[0] for k, v in values.items()}})
    read = list(dict.fromkeys([*own, *defaults, *first]))
    if unknown := [name for name in values if name not in read]:
        raise RecordedError(
            f"The script has no setting named {name_list(unknown)}. {reads_line(read)}"
        )
    return _Grid(values, {name: own[name] for name in values if name in own})


def _figures(settings: Settings, ts: np.ndarray, equity: np.ndarray, capital: float) -> _Version:
    with call("look"):
        curve = np.column_stack([ts, equity]).tolist()
        per_year, sharpe, fall = curve_figures(curve, capital, float(equity[-1]))
    return _Version(settings, sharpe, None, per_year, fall, gained=bool(equity[-1] > capital))


def _run_one(rec: Recorded, settings: Settings) -> tuple[_Version, np.ndarray | None]:
    """The figures of one version on its own bars, and its equity on the bars of the run."""
    try:
        got = rerun(rec, params={**rec.params, **settings})
    except RecordedError as error:
        return _Version(settings, problem=str(error)), None
    if not len(got.equity):
        return _Version(settings, problem="The script left no bars."), None
    found = _figures(settings, got.ts, got.equity, rec.capital)
    if got.per_bar_sharpe is None:
        found = replace(found, sharpe=None)
    placed = on_bars(got.ts, got.equity, rec.bars["ts"].to_numpy(dtype="int64"), rec.capital)
    return replace(found, per_bar_sharpe=got.per_bar_sharpe), placed


def _run_all(
    rec: Recorded, grid: _Grid, late: Callable[[], bool]
) -> tuple[list[_Version], np.ndarray | None]:
    """Every version in grid order, and the mean of the equity curves of those that ran.

    The mean of the curves is an account split equally at the start whose parts are left alone. It
    has no cost of its own: each version already pays for its trades.
    """
    versions, total, ran, stopped = [], np.zeros(len(rec.bars)), 0, False
    for settings in grid.taken():
        stopped = stopped or late()
        if stopped:
            versions.append(_Version(settings, problem=_LATE))
            continue
        version, placed = _run_one(rec, settings)
        versions.append(version)
        if placed is not None:
            total, ran = total + placed, ran + 1
    return versions, total / ran if ran else None


def _map(grid: _Grid, versions: Sequence[_Version]) -> list[str]:
    """Two moving settings as a table, one as a list; more than two cannot be drawn."""
    moving = grid.moving
    cells = {
        tuple(v.settings[name] for name in moving): v.cell()
        + ("*" if v.settings == grid.own else "")
        for v in versions
    }
    marks = "* the settings of the run, - did not run"
    if len(moving) == 1 and len(cells) <= MAX_LISTED:
        name = moving[0]
        listed = ", ".join(
            f"{v.settings[name]:.6g}{'*' if v.settings == grid.own else ''} {v.cell()}"
            for v in versions
        )
        return [f"Sharpe a year for each {cut(name, 24)} ({marks}): {listed}"]
    if len(moving) not in (1, 2):
        return []
    down, across = (grid.values[name] for name in moving) if len(moving) == 2 else (cells, [])
    if len(down) > MAX_ROWS or len(across) > MAX_COLUMNS:
        return [_WIDE]
    rows = [["", *(f"{x:.6g}" for x in across)]]
    rows += [[f"{y:.6g}", *(cells.get((y, x), "-") for x in across)] for y in down]
    title = f"Sharpe a year: {cut(moving[0], 24)} down, {cut(moving[1], 24)} across ({marks}):"
    return [title, text_table(rows)]


def _in_order(sharpes: Sequence[float]) -> str:
    if len(sharpes) <= MAX_LISTED:
        shown = ", ".join(f"{s:.2f}" for s in sorted(sharpes))
        return f"All Sharpes from low to high: {shown}."
    tenths = ", ".join(f"{s:.2f}" for s in np.percentile(sharpes, range(0, 101, 10)))
    return f"Every tenth percentile from low to high: {tenths}."


def _place(grid: _Grid, found: _Version | None, ranked: list[_Version]) -> str:
    """Where the run's own settings stand, from the top; equal ones keep the order of the grid."""
    if found is None:  # a large grid holds more settings than the versions taken from it
        held = all(grid.own.get(name) in values for name, values in grid.values.items())
        return "in the grid, not taken" if held else "not in the grid"
    if found.problem == _LATE:
        return "did not run in the time"
    if found.sharpe is None:
        return "no Sharpe to place it by"
    return f"{ranked.index(found) + 1} of {len(ranked)} from the top"


def _table(
    rec: Recorded, grid: _Grid, ranked: list[_Version], versions: list[_Version], mean: _Version
) -> list[str]:
    rows = [["", "Settings", "Return a year", "Sharpe", "Worst fall"]]
    if ranked:
        # From the top the middle of an even number is one further down: the lower of the two.
        rows += [
            v.row(name, _name(v.settings))
            for name, v in (("Best", ranked[0]), ("Middle", ranked[len(ranked) // 2]))
        ]
    found = next((v for v in versions if v.settings == grid.own), None)
    where = _place(grid, found, ranked)
    if found is None or found.problem == _LATE:
        found, _ = _run_one(rec, {})
    rows.append(found.row(f"This run ({where})", _name(grid.own) or "as tested"))
    rows.append(mean.row("Equal average", "all that ran"))
    return [text_table(rows)]


def _count_lines(grid: _Grid, versions: Sequence[_Version], seconds: float) -> list[str]:
    """How many versions ran, and by name those that have no figures."""
    ran = [v for v in versions if not v.problem]
    lines = []
    if grid.size > len(versions):
        lines.append(
            f"The grid holds {grid.size:,} versions; {len(versions)} spread evenly over it were "
            "taken."
        )
    differ = f" The versions differ only in: {name_list(grid.moving)}." if grid.moving else ""
    lines.append(f"{len(ran)} of {len(versions)} versions ran.{differ}")
    if held := {name: v[0] for name, v in grid.values.items() if len(v) == 1}:
        lines.append(f"Held at one value: {_name(held)}.")
    if late := sum(v.problem == _LATE for v in versions):
        lines.append(f"{late} did not run: the time of {seconds:g} seconds was used up.")
    if broken := [v for v in versions if v.problem not in ("", _LATE)]:
        first = cut(broken[0].problem, 160).rstrip(".")
        lines.append(f"Ended with an error: {_listed(broken)}. The first: {first}.")
    if flat := [v for v in ran if v.sharpe is None]:
        lines.append(f"No defined Sharpe: {_listed(flat)}.")
    return lines


def _listed(versions: Sequence[_Version]) -> str:
    shown = "; ".join(_name(v.settings, 40) for v in versions[:3])
    more = f"; and {len(versions) - 3} more" if len(versions) > 3 else ""
    return f"{len(versions)} ({shown}{more})"


def _luck(rec: Recorded, versions: Sequence[_Version]) -> float | None:
    """The best yearly Sharpe that as many tries without skill would show with this spread."""
    per_bar = [v.per_bar_sharpe for v in versions if v.per_bar_sharpe is not None]
    if len(per_bar) < 2:
        return None
    ran = sum(not v.problem for v in versions)
    # Equal results can differ in the last digit; that is no spread.
    spread = float(np.var(per_bar, ddof=1)) if np.ptp(per_bar) > 1e-12 else 0.0
    return expected_max_sharpe(spread, ran) * math.sqrt(rec.per_year)


def _average(rec: Recorded, equity: np.ndarray | None) -> _Version:
    if equity is None:
        return _Version({})
    found = _figures({}, rec.bars["ts"].to_numpy(dtype="int64"), equity, rec.capital)
    return replace(found, sharpe=None) if sharpe_per_bar(returns_of(equity)) is None else found


def _text(
    rec: Recorded, grid: _Grid, versions: list[_Version], mean: _Version, seconds: float
) -> list[list[str]]:
    """The text as its parts: the head, the map and the rest."""
    ran = [v for v in versions if not v.problem]
    ranked = sorted((v for v in ran if v.sharpe is not None), key=lambda v: -v.sharpe)
    costs = " after costs" if rec.cost_pct > 0 else ", not after costs"
    rest = [_in_order([v.sharpe for v in ranked])] if ranked else ["No version has a Sharpe."]
    rest += _table(rec, grid, ranked, versions, mean)
    rest.append(f"Gained{costs}: {sum(v.gained for v in ran)} of {len(ran)} versions.")
    if (luck := _luck(rec, versions)) is not None:
        rest.append(
            f"With this spread, the best of {len(ran)} tries without skill would show a Sharpe of "
            f"{luck:.2f}."
        )
    rest += [
        "Equal average: the money split equally at the start, and none of it moved later.",
        "The best version was chosen after seeing all results. The middle one and the average were "
        "not.",
        SURVIVORS,
    ]
    head = [rec.headline(), *_count_lines(grid, versions, seconds)]
    return [head, _map(grid, versions), rest]


def all_versions(
    run: int,
    grid: Mapping[str, object],
    *,
    seconds: float = 100,
    clock: Callable[[], float] = time.monotonic,
) -> Reading:
    """Run the recorded test `run` again with every setting of `grid` and show all results.

    `grid` maps a setting to its values: "5,10,20", [5, 10, 20], "50:200:50" (from, to, step) or
    one value. `run_python` stops after 120 s and then returns nothing at all: for a long grid, send
    `timeout` 600 and `seconds=540`. `clock` is for tests.
    """
    began = clock()
    try:
        grid = lists_as_text(grid)
    except ValueError as error:
        return Reading(str(error), {})
    # A script that prints would bury the one page of this call under 200 copies.
    with redirect_stdout(io.StringIO()):
        try:
            rec = load_run(run)
            read = _read_grid(rec, grid)
        except RecordedError as error:
            return Reading(str(error), {})
        versions, equity = _run_all(rec, read, lambda: clock() - began > seconds)
        mean = _average(rec, equity)
        head, drawn, rest = _text(rec, read, versions, mean, seconds)
    settings: dict = {"grid": dict(grid)}
    if late := sum(v.problem == _LATE for v in versions):
        # The count takes one look once. A look cut short is not the whole one, so it says so.
        settings["did_not_run"] = late
    ran = sum(not v.problem for v in versions)
    sharpes = [v.per_bar_sharpe for v in versions if v.per_bar_sharpe is not None]
    recorded = record_look(rec.row, "all_versions", settings, variants=ran, sharpes=sharpes)
    text = "\n".join([*head, *drawn, *rest, recorded])
    if len(text) >= MAX_CHARS:
        text = "\n".join([*head, _WIDE, *rest, recorded])
    return Reading(
        text,
        {
            "versions": [asdict(v) for v in versions],
            "own": read.own,
            "average": asdict(mean),
            "average_equity": [] if equity is None else equity.tolist(),
            "luck": _luck(rec, versions),
        },
    )
