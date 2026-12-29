"""The look-ahead check: rerun the script on a cut history and see whether its trades move.

A script can decide on a bar's close and fill at that same bar's open, read `shift(-1)`, or use a
centred window or a full-sample statistic. Their engine cannot tell, and the numbers then look like
an edge nobody could trade. At a few cut points `t` the script is run twice more:

- test A drops every bar after `t`: a trade that closed before `t` must come back unchanged;
- test B keeps all bars but sets bar `t`'s high, low and close to its open, so only what was known
  at that open is left: every entry and every exit at or before `t` must come back unchanged.

It is built as a rerun of the script itself, not as a rule about its text, because a script is free
Python and only its trades say what it used. A difference is a reading, never a refusal: the result
still comes back with a plain note. The same difference also appears for a stop or limit inside the
bar (test B hides that bar's range) and for a script that is not repeatable, so the note says to
check the script rather than that it cheats.

A Monte Carlo is checked on its base run. A walk-forward is checked on one variant, the best over
all bars, which is run once more for it: checking every variant would take 17 runs for each.

Their `_normalize` reads the rerun trades, not ours: ours would also count a fill on the hidden bar,
which is not a difference in trades.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError, BacktestResult, Trade
from lse_terminal.backtest.runner import PythonRunner

from alpha_terminal.engine.datastore import RecordedDatasets
from alpha_terminal.engine.script_errors import FAILURES
from alpha_terminal.engine.state import CallState, note
from alpha_terminal.text import day, minute

DEFAULT_CHECKS = 8
# The check runs the script 17 times: a first run near this length would take 85 s, and one twice
# as long would pass the assistant tool's 150 s wait.
SKIP_AFTER_SECONDS = 5.0
# The assistant's tool waits 300 s for a walk-forward or a Monte Carlo. The rest is left for the
# work that is not a script run (the paths, the ledger row).
CALL_SECONDS = 260.0

SIDE_NOTE = "Side datasets were not cut for the look-ahead check."


@dataclass(frozen=True)
class Lookahead:
    checked: int  # cut points checked
    reruns: int  # script runs made: two for each cut point
    flags: tuple[tuple[int, str], ...]  # (bar, "A" or "B") for each test with a difference
    errors: int  # reruns that raised, which is no evidence either way

    @property
    def flagged_cuts(self) -> int:
        return len({bar for bar, _ in self.flags})

    @property
    def first_bar(self) -> int | None:
        return min((bar for bar, _ in self.flags), default=None)


UNCHECKED = -1  # a number, because the table for Home holds nothing else
NOT_CHECKED = Lookahead(checked=0, reruns=0, flags=(), errors=0)


def cut_points(entry_bars: Iterable[int], k: int) -> list[int]:
    """Up to `k` distinct entry bars spread evenly from the first to the last."""
    bars = sorted(set(entry_bars))
    if k == 0 or not bars:
        return []
    picks = [bars[int(j)] for j in np.linspace(0, len(bars) - 1, min(k, len(bars)))]
    return list(dict.fromkeys(picks))


def _same(a: object, b: object) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        # An unset quantity is nan on both sides, and nan never equals itself.
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12)
    return a == b


def _order(row: tuple) -> tuple:
    # Every column takes part, with a nan at a fixed place: rows that tie on their first columns
    # (two entries on one bar) would otherwise keep the order of their exits, which may move.
    return tuple((1, 0.0) if isinstance(v, float) and math.isnan(v) else (0, v) for v in row)


def _equal(first: Sequence[tuple], second: Sequence[tuple]) -> bool:
    ordered = [sorted(rows, key=_order) for rows in (first, second)]
    if len(ordered[0]) != len(ordered[1]):
        return False
    return all(
        len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
        for a, b in zip(*ordered, strict=True)
    )


def _whole(trades: Sequence[Trade], before: int) -> list[tuple]:
    return [
        (t._entry_i, t._exit_i, t.direction, t.entry_price, t.exit_price, t.qty)
        for t in trades
        if t._exit_i < before
    ]


def _entries(trades: Sequence[Trade], bar: int) -> list[tuple]:
    return [(t._entry_i, t.direction, t.entry_price, t.qty) for t in trades if t._entry_i <= bar]


def _exits(trades: Sequence[Trade], bar: int) -> list[tuple]:
    return [(t._entry_i, t._exit_i, t.exit_price) for t in trades if t._exit_i <= bar]


def _moved_by_a(base: Sequence[Trade], rerun: Sequence[Trade], bar: int) -> bool:
    return not _equal(_whole(base, bar), _whole(rerun, bar))


def _moved_by_b(base: Sequence[Trade], rerun: Sequence[Trade], bar: int) -> bool:
    return not _equal(_entries(base, bar), _entries(rerun, bar)) or not _equal(
        _exits(base, bar), _exits(rerun, bar)
    )


def _hide(df: pd.DataFrame, bar: int) -> pd.DataFrame:
    # By position: the labels of a frame are the script's business, not ours.
    # The prices become float64 first: a whole-number or float32 column cannot hold a float open.
    hidden = df.copy()
    for column in ("open", "high", "low", "close"):
        hidden[column] = hidden[column].astype("float64")
    opened = hidden.iloc[bar, hidden.columns.get_loc("open")]
    for column in ("high", "low", "close"):
        hidden.iloc[bar, hidden.columns.get_loc(column)] = opened
    return hidden


def _source_row(df: pd.DataFrame, seen: pd.DataFrame, bar: int) -> int | None:
    """The row of the original `df` that the script called bar `bar`, or None when unknown.

    A script may drop rows from the frame it is given, and its bar numbers then count the rows it
    kept. Rows are matched on `ts` because that is the one column a script has no reason to alter.
    """
    if len(seen) == len(df):
        return bar
    if "ts" not in seen.columns:
        return None
    rows = np.flatnonzero(df["ts"].to_numpy() == seen["ts"].iloc[bar])
    return int(rows[0]) if len(rows) == 1 else None


def check(
    runner: PythonRunner,
    script: str,
    df: pd.DataFrame,
    params: dict,
    datasets: Mapping,
    timeout: float,
    base: list[Trade],
    k: int,
    seen: pd.DataFrame | None = None,
) -> Lookahead:
    """Rerun `script` at up to `k` cut points and list the tests whose trades moved.

    `df` is the frame as it was before the script first ran: the script gets `df` itself and may
    re-index it or drop rows. `seen` is the frame as the script left it, which the bar numbers of
    `base` count; it defaults to `df`. A flag names the row of `df`.
    """
    seen = df if seen is None else seen
    fresh = datasets.fresh if isinstance(datasets, RecordedDatasets) else lambda: datasets
    points = cut_points((t._entry_i for t in base), k)
    flags: list[tuple[int, str]] = []
    errors = 0
    for bar in points:
        row = _source_row(df, seen, bar)
        if row is None:
            errors += 2
            continue
        tests = (("A", df.iloc[: row + 1].copy(), _moved_by_a), ("B", _hide(df, row), _moved_by_b))
        for name, frame, moved in tests:
            try:
                raw, _ = runner._execute(script, frame, params, fresh(), timeout)
                rerun = PythonRunner._normalize(runner, raw, frame)
            except FAILURES:
                errors += 1
                continue
            if moved(base, rerun, bar):
                flags.append((row, name))
    return Lookahead(len(points), 2 * len(points), tuple(flags), errors)


def readings(found: Lookahead, first_bar: str) -> dict:
    return {
        "alphaLookaheadChecked": found.checked,
        "alphaLookaheadReruns": found.reruns,
        "alphaLookaheadFlags": found.flagged_cuts,
        "alphaLookaheadFirstBar": first_bar,
        "alphaLookaheadErrors": found.errors,
    }


def flagged_note(ts: int) -> str:
    return (
        f"Look-ahead suspected: trades up to {day(ts)} changed when later bars were removed "
        "or that bar's high, low and close were hidden. The script may read future bars; "
        "a stop inside the bar or unseeded random numbers can also cause this."
    )


def skipped_note(seconds: float) -> str:
    return (
        f"Look-ahead check skipped: the script took {seconds:.1f} s, more than "
        f"{SKIP_AFTER_SECONDS:g} s, and the check reruns it {2 * DEFAULT_CHECKS} times. "
        "This run is not checked for look-ahead."
    )


def left_out(state: CallState, took: float, made: int = 1) -> str:
    """Why the check is left out for a script that takes `took` seconds a run; "" when it is not.

    `made` is 0 when the first of the 17 runs is still to be made and 1 when it was just made.
    """
    if took > SKIP_AFTER_SECONDS:
        return skipped_note(took)
    runs = 1 + 2 * DEFAULT_CHECKS
    whole_call = state.seconds_used + (runs + state.runs_after) * took
    if not state.check_inner or whole_call <= CALL_SECONDS:
        return ""
    return (
        f"Look-ahead check skipped: this call took {state.seconds_used + made * took:.0f} s so far "
        f"and the check would add {(runs - made) * took:.0f} s. "
        "This call is not checked for look-ahead."
    )


def read(
    runner: PythonRunner,
    state: CallState,
    fed: tuple[str, pd.DataFrame, dict, Mapping, float],
    trades: list[Trade],
    took: float,
) -> dict:
    """The look-ahead readings of a run; an inner run has them only when its call asks for them."""
    if state.depth and not state.check_inner:
        return {}
    if sentence := left_out(state, took):
        note(sentence)
        return readings(NOT_CHECKED, "")
    script, df, params, datasets, timeout = fed
    # The script got `df` itself and may have changed it; the check starts from the copy kept
    # before it ran.
    original = df if state.fed_candles is None else state.fed_candles
    found = check(runner, script, original, params, datasets, timeout, trades, DEFAULT_CHECKS, df)
    shown = ""
    if found.first_bar is not None:
        state.lookahead_flagged = True
        ts = int(original["ts"].iloc[found.first_bar])
        note(flagged_note(ts))
        shown = minute(ts)
    if state.fed_datasets:
        note(SIDE_NOTE)
    return readings(found, shown)


def suspected_cuts(readings: Mapping, without_count: int = 0) -> int | None:
    """The flagged cut points of a recorded run; `UNCHECKED` for a run not checked, None without.

    A 0 alone does not say whether anything was looked at. `without_count` is the answer for a 0
    whose row does not say how many cut points were checked, as the row of a panel test.
    """
    flags = readings.get("alphaLookaheadFlags")
    if flags is None or flags > 0:
        return flags
    checked = readings.get("alphaLookaheadChecked")
    if checked is None:
        return without_count
    return flags if checked else UNCHECKED


def found_in(stats: Mapping) -> dict:
    return {k: v for k, v in stats.items() if k.startswith("alphaLookahead")}


def figures_in(readings: Mapping) -> dict:
    """The readings without those of this check, which say nothing about the result."""
    return {k: v for k, v in readings.items() if k not in found_in(readings)}


def read_best(
    state: CallState,
    run: Callable[[dict], BacktestResult],
    result: Mapping,
    spent: Sequence[float],
) -> dict:
    """The look-ahead readings of a walk-forward: its best variant over all bars, run once more.

    `spent` holds the seconds of each run, in grid order. A variant too slow to be checked is
    not run again, so a call that fits the assistant's wait without the check still fits.
    """
    variants = result["alpha"]["variants"]
    ran = [i for i, variant in enumerate(variants) if not variant["error"]]
    best = max(ran, key=lambda i: variants[i]["perBarSharpe"])  # the first one on a tie
    # The run overwrites these two, and the ledger row and the deflated Sharpe read them after it.
    kept = state.returns, state.per_bar_sharpe
    state.check_inner = True
    try:
        if sentence := left_out(state, spent[state.best_place], made=0):
            note(sentence)
            return readings(NOT_CHECKED, "")
        looked = found_in(run(dict(variants[best]["params"])).stats)
    except BacktestError as error:
        note(
            f"Look-ahead check not made: the best variant failed when it was run again ({error}). "
            "This call is not checked for look-ahead."
        )
        return readings(NOT_CHECKED, "")
    finally:
        state.check_inner = False
        state.returns, state.per_bar_sharpe = kept
    if looked["alphaLookaheadChecked"]:
        note(_best_note(result["alphaBestParams"], len(variants)))
    return looked


def _best_note(name: str, variants: int) -> str:
    if variants == 1:
        return "Look-ahead was checked on the one variant that was run."
    return (
        f"Look-ahead was checked on one variant, the best over all bars ({name}). "
        "The other variants were not checked."
    )
