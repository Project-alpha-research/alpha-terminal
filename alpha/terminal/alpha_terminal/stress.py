"""One recorded run looked at harder: the opposite direction, noisy prices and nearby settings.

A good backtest can hang on one lucky setting or on exact prices, and a second look by hand would
write a ledger row per rerun. Here one call reruns the run's own stored script on its own stored
bars, inside one call state, so the inner runs write nothing and the whole look is one row whose
tries are the nearby settings. The bars are not fetched again: a new download is not the data the
run saw. The reruns share one time budget because `run_python` returns no text at all once it times
out; the nearby settings go before the noisy copies because a part of the copies still reads.

The text holds readings only: nothing is chosen, no figure is a cut-off and no word grades the run.
"""

from __future__ import annotations

import ast
import contextlib
import io
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from numbers import Integral, Real

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError, Trade

from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.recorded import Recorded, RecordedError, load_run
from alpha_terminal.engine.run_store import RunStoreError, load_data
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call, current
from alpha_terminal.engine.trials import look_key
from alpha_terminal.reports.words import KIND_WORDS, NOT_DEFINED, day, market_parts, text_table

COPIES = 50
MAX_SETTINGS = 6  # two reruns each, so at most 12
_PRICES = ["open", "high", "low", "close"]
# The list of the look-ahead check: their reader of trades raises these on a bar or price it cannot
# read, and `sys.exit()` in a script raises SystemExit, which their runner does not catch.
_FAILURES = (BacktestError, ValueError, TypeError, KeyError, OverflowError, SystemExit)
_RECORDER_LINE = "from alpha_terminal.stress import _Recorder; params = _Recorder(params)"
_SEEN: ContextVar[dict] = ContextVar("alpha_stress_settings")
_LATE = "it did not fit in the time"


class _Recorder(dict):
    """The script's `params`, noting each numeric setting it reads and the value it got."""

    def __init__(self, params: Mapping) -> None:
        super().__init__(params)
        # Taken now: a thread the script starts does not inherit the context variable.
        self._seen = _SEEN.get()

    def _note(self, name: object, value: object) -> object:
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
            self._seen.setdefault(name, value)
        return value

    def get(self, name: object, default: object = None) -> object:
        return self._note(name, super().get(name, default))

    def __getitem__(self, name: object) -> object:
        return self._note(name, super().__getitem__(name))


class _Flipped(AlphaEngine):
    """Swaps long and short before the accounting, so a trade with no size of its own is sized
    from the flipped account."""

    def _normalize(self, raw: list, df: pd.DataFrame) -> list[Trade]:
        trades = super()._normalize(raw, df)
        for trade in trades:
            trade.direction = "short" if trade.direction == "long" else "long"
        return trades


@dataclass(frozen=True)
class _Reading:
    sharpe: float | None = None  # a year; None when it is not defined
    per_bar: float | None = None
    per_year_pct: float = 0.0
    problem: str = ""  # why there are no figures: `_LATE`, or the error of the rerun


@dataclass(frozen=True)
class _Move:
    """One setting moved alone; a setting's two moves stand together, the lower value first."""

    name: str
    value: float  # as tested
    at: str
    reading: _Reading

    def cell(self) -> str:
        problem = self.reading.problem
        shown = "no time" if problem == _LATE else "error" if problem else _num(self.reading.sharpe)
        return f"{shown} at {self.at}"


class _Reruns:
    """The stored run, ready to be run again until the time is used up."""

    def __init__(self, rec: Recorded, deadline: float, clock: Callable[[], float]) -> None:
        row, self.script, self.files = rec.row, rec.script, rec.files
        self.bars = rec.bars.astype({name: "float64" for name in _PRICES})
        for side in row["data"][1:]:  # the bars come first; `load_run` checks only them
            load_data(side["sha256"])
        # The stored bars are already cut to the run's dates.
        kept = {k: v for k, v in row["options"].items() if k not in ("from", "to")}
        # The rate the run paid, not the option it sent: the default may have changed since.
        self.options = {**kept, "commission_pct": row["costs"]["pct"], "extended_stats": True}
        self.market = (row["symbol"], row["timeframe"])
        self.deadline, self.clock = deadline, clock

    def once(
        self,
        *,
        engine: AlphaEngine | None = None,
        script: str | None = None,
        bars: Callable[[], pd.DataFrame] | None = None,
        **changed: object,
    ) -> _Reading:
        """One inner run with one thing changed; `changed` replaces options."""
        left = self.deadline - self.clock()
        if left <= 0:
            return _Reading(problem=_LATE)
        options = {**self.options, "timeout": left, **changed}
        fed = (bars or self.bars.copy)()  # made only now: a copy past the budget costs nothing
        try:
            # A script that prints would bury the one text of this call under some 60 copies.
            with contextlib.redirect_stdout(io.StringIO()):
                result = (engine or AlphaEngine()).run(
                    script or self.script, fed, *self.market, options, self.files
                )
        except _FAILURES as error:
            named = "" if isinstance(error, BacktestError) else f"{type(error).__name__}: "
            late = self.clock() >= self.deadline
            return _Reading(problem=_LATE if late else _cut(f"{named}{error}", 80).rstrip("."))
        per_bar = current().per_bar_sharpe
        return _Reading(
            sharpe=None if per_bar is None else result.stats["sharpeRatio"],
            per_bar=per_bar,
            per_year_pct=result.stats["extended"]["annualizedReturn"],
        )


def _cut(text: object, size: int) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= size else line[: size - 3] + "..."


def _is_plain(row: Mapping) -> bool:
    return row.get("kind") == "run" and not row.get("error")


def _plain_run(run: int) -> dict | str:
    """The ledger row of a plain backtest, or one sentence that says which run to use."""
    rows = read_rows()
    row = next((r for r in rows if r["run_index"] == run), {})
    if _is_plain(row):
        return row
    kind = KIND_WORDS.get(row.get("kind"), str(row.get("kind")))
    what = f"Run {run} is not a plain backtest (its kind is {kind})"
    if not row:
        what = f"There is no run {_cut(run, 20)} in the ledger"
    elif row.get("error"):
        what = f"Run {run} ended with an error"
    plain = [r for r in rows if _is_plain(r)]
    if not plain:
        return f"{what}: run a backtest first, then use its run number."
    same = [r for r in plain if all(r[k] == row.get(k) for k in ("script_hash", "market"))]
    which = "the backtest of that script" if same else "the latest plain backtest"
    return f"{what}: use run {(same or plain)[-1]['run_index']}, {which}."


def _noisy(bars: pd.DataFrame, run: int, copy: int, sigma: float) -> pd.DataFrame:
    seed = int.from_bytes(sha256(f"price-noise:{run}:{copy}".encode()).digest())
    noise = np.random.default_rng(seed).normal(0.0, sigma, (len(bars), len(_PRICES)))
    out = bars.copy()
    out[_PRICES] = out[_PRICES].to_numpy() * np.exp(noise)
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"] = out[["low", "open", "close"]].min(axis=1)
    return out


def _recording(script: str) -> str:
    """The script with its `params` wrapped, after a `from __future__` import when it has one."""
    lines = script.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    imports = [node for node in ast.parse(script).body if isinstance(node, ast.ImportFrom)]
    at = max((node.end_lineno for node in imports if node.module == "__future__"), default=0)
    return "\n".join([*lines[:at], _RECORDER_LINE, *lines[at:]])


def _moves(value: float) -> tuple[float, float] | None:
    """The value at 80% and 120%, lower one first; None when they are the same."""
    if isinstance(value, Integral):
        step = max(1, round(abs(int(value)) / 5))
        return int(value) - step, int(value) + step
    low, high = sorted((float(value) * 0.8, float(value) * 1.2))
    return None if low == high else (low, high)


def _nearby(reruns: _Reruns) -> tuple[list[_Move], list[str]]:
    """Each numeric setting moved alone, and the sentences on what was not moved."""
    numeric: dict = {}
    token = _SEEN.set(numeric)
    try:
        recorded = reruns.once(script=_recording(reruns.script))
    finally:
        _SEEN.reset(token)
    if recorded.problem:
        return [], [f"The settings could not be read: {recorded.problem}."]
    if not numeric:
        return [], ["This script has no settings to move."]
    pairs = {name: pair for name, value in numeric.items() if (pair := _moves(value))}
    notes = []
    if zero := [name for name in numeric if name not in pairs]:
        notes.append(f"Not moved, because 80% and 120% of 0 are 0: {_names(zero)}.")
    if left := list(pairs)[MAX_SETTINGS:]:
        notes.append(f"Not moved (at most {2 * MAX_SETTINGS} reruns): {_names(left)}.")
    params = reruns.options.get("params") or {}
    found = [
        _Move(
            _cut(name, 20),
            numeric[name],
            f"{moved:.6g}",
            reruns.once(params={**params, name: moved}),
        )
        for name in list(pairs)[:MAX_SETTINGS]
        for moved in pairs[name]
    ]
    return found, notes


def _names(items: Sequence[object]) -> str:
    shown = ", ".join(_cut(item, 20) for item in items[:3])
    return shown if len(items) <= 3 else f"{shown} and {len(items) - 3} more"


def _num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return NOT_DEFINED
    return f"{value:.{digits}f}" if abs(value) < 1e6 else f"{value:.2e}"


def _opposite_line(base: _Reading, flipped: _Reading) -> str:
    if flipped.problem:
        return f"not read: {flipped.problem}."
    return (
        f"return a year {_num(base.per_year_pct, 1)}% as tested, "
        f"{_num(flipped.per_year_pct, 1)}% flipped; "
        f"Sharpe {_num(base.sharpe)} as tested, {_num(flipped.sharpe)} flipped."
    )


def _noise_lines(base: _Reading, copies: Sequence[_Reading]) -> list[str]:
    late = sum(c.problem == _LATE for c in copies)
    errors = [c.problem for c in copies if c.problem not in ("", _LATE)]
    sharpes = np.array([c.sharpe for c in copies if c.sharpe is not None], dtype="float64")
    lines = []
    if len(sharpes):
        low, middle, high = np.percentile(sharpes, [5, 50, 95])
        flips = "not counted, because the Sharpe as tested is not defined"
        if base.sharpe is not None:
            flips = f"{np.mean(sharpes * base.sharpe < 0):.0%} of {len(sharpes)} copies"
        lines.append(
            f"Middle Sharpe {_num(middle)}; 5th to 95th percentile {_num(low)} to {_num(high)}; "
            f"sign flipped: {flips}."
        )
    undefined = len(copies) - late - len(errors) - len(sharpes)
    first = f" (the first: {errors[0]})" if errors else ""
    lines.append(
        f"Copies left out: {undefined} with no defined Sharpe, {len(errors)} with an error{first}, "
        f"{late} that did not fit in the time."
    )
    return lines


def _most_line(base: _Reading, moves: Sequence[_Move]) -> str:
    """The setting with the largest change of the Sharpe, up or down."""
    # The engine shows a Sharpe that is not defined as 0, so it counts as 0 here too: a setting
    # that leaves no trades must not drop out of the comparison.
    shifts = [
        (abs((move.reading.sharpe or 0.0) - (base.sharpe or 0.0)), move)
        for move in moves
        if not move.reading.problem
    ]
    size, top = max(shifts, key=lambda shift: shift[0], default=(0, None))
    if top is None or size == 0:
        return "No setting moved the Sharpe." if shifts else "No setting could be compared."
    sharpe = top.reading.sharpe
    counted = " (not defined counts as 0)" if None in (base.sharpe, sharpe) else ""
    return (
        f"{top.name} moves the result most: Sharpe {_num(base.sharpe)} as tested, "
        f"{_num(sharpe)} at {top.at}{counted}."
    )


def _setting_lines(base: _Reading, moves: Sequence[_Move]) -> list[str]:
    table = [["Setting", "Value", "Sharpe lower", "As tested", "Sharpe higher"]]
    for low, high in zip(moves[::2], moves[1::2], strict=True):
        table.append([low.name, f"{low.value:.6g}", low.cell(), _num(base.sharpe), high.cell()])
    lines = [text_table(table), _most_line(base, moves)]
    errors = [m for m in moves if m.reading.problem not in ("", _LATE)]
    if errors:
        first = f"{errors[0].name} at {errors[0].at}: {errors[0].reading.problem}"
        lines.append(f"Reruns with an error: {len(errors)} (the first: {first}).")
    return lines


def _record(row: Mapping, run: int, moves: Sequence[_Move]) -> str:
    """Write the look's one row and say so; a ledger that fails never withholds the text."""
    ran = [move.reading for move in moves if not move.reading.problem]
    # Its own name before the hash: with the run's key the count would take this look for a repeat
    # of that run and leave its tries out.
    hashes = [d["sha256"] for d in row["data"]]
    key = look_key(f"stress:{row['script_hash']}", hashes, row["options"])
    values = {
        **row,  # the market, bars, data, costs and labels of the run
        "source": "stress",
        "kind": "stress",
        "engine_version": ENGINE_VERSION,
        "look_key": key,
        "options": {**row["options"], "run": run},
        "variants": len(ran),
        "variant_sharpes": [r.per_bar for r in ran if r.per_bar is not None],
        "readings": {},
        "result_sha256": None,
    }
    try:
        index = append_row(values)["run_index"]
    except LedgerError as error:
        return f"NOT RECORDED: this look is not recorded in the try count. {_cut(error, 200)}"
    return f"Recorded as run {index}; nearby settings counted as tries: {len(ran)}."


def _head(row: Mapping, run: int) -> list[str]:
    costs, labels = row["costs"], row["labels"]
    after = "" if costs["on"] else ": not after costs"
    lines = [
        f"A harder look at run {run}: {_cut(' '.join(market_parts(row)), 40)}, "
        f"{day(row['bars_from'])} to {day(row['bars_to'])}, {row['bar_count']} bars. "
        f"Commission {costs['pct']:g}% a side{after}."
    ]
    return lines + ([f"Labels of that run: {', '.join(labels)}."] if labels else [])


def stress(
    run: int,
    *,
    sigma: float = 0.001,
    seconds: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Look harder at the recorded plain backtest `run`; the text is for `print`.

    `sigma`, `seconds` and `clock` are for tests; the assistant leaves them out.
    """
    deadline = clock() + seconds
    try:
        row = _plain_run(run)
        if isinstance(row, str):
            return row
        reruns = _Reruns(load_run(run := row["run_index"]), deadline, clock)  # `run` may be 1.0
    except LedgerError as error:
        return str(error)
    except (RecordedError, RunStoreError, KeyError) as error:  # KeyError: an old row, no hashes
        if "stored result" in str(error):
            return str(error)  # `load_run` opens the result too; the bars are not to blame for it
        return f"The stored script or bars of run {run} are missing or damaged: run the test again."
    with call("stress") as state:
        base = reruns.once()
        if base.problem:
            return f"Run {run} could not be run again, so nothing was read: {base.problem}."
        flipped = reruns.once(engine=_Flipped())
        moves, notes = _nearby(reruns)
        copies = [
            reruns.once(bars=partial(_noisy, reruns.bars, run, copy, sigma))
            for copy in range(COPIES)
        ]
    lines = [
        *_head(row, run),
        *(sentence for sentence in state.notes if sentence.startswith("Split reading")),
        "1. Opposite direction (same dates, fill prices and commission rate): "
        + _opposite_line(base, flipped),
        f"2. Noisy prices ({COPIES} copies, each price moved by about {sigma:.2%}):",
        *_noise_lines(base, copies),
        "3. Nearby settings (each moved alone to 80% and 120%):",
        *(_setting_lines(base, moves) if moves else []),
        *notes,
        f"Readings only: nothing was chosen from them. Time allowed: {seconds:g} s.",
        _record(row, run, moves),
    ]
    return "\n".join(lines)
