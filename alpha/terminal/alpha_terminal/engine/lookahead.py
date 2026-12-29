"""The look-ahead check: rerun the script with other later bars and see whether its trades move.

A script can decide on a bar's close or volume and fill at that same bar's open, read `shift(-1)` or
five bars ahead, or use a centred window or a full-sample statistic. Their engine cannot tell, and
the numbers then look like an edge nobody could trade. At a few cut points `t` the script is run
twice more, on a pair of copies of `later_bars`, whose bars after `t` are changed:

- entries: at most of the cut points, bars where a trade begins, bar `t` too keeps only
  its open: every entry up to `t` and every exit before `t` must come back unchanged;
- exits: at the other cut points, bars where a trade ends, every exit up to `t` must come back
  unchanged. What a trade may know of bar `t` depends on its price. When all trades leave at the
  open of `t`, the bar is hidden too. When they leave at its close, it stays whole. When one leaves
  inside it, the bar is widened: a stop or a limit keeps its price there, and a price made from the
  high or the low, which only the finished day shows, moves. When one leaves inside it at a price
  far better than its close, one of the two copies also closes on the other side of that price: an
  order is still hit there, and an exit that the close decided is gone.

A full check has one exit cut for each kind of `exit_kinds` that the run has, so that no kind goes
unseen. A small one, as on each of many markets, still has one exit cut.

A hidden bar `t` has two pairs of copies, a flat one and a shaped one, because a rule in a "not"
form gives its old answer on a flat bar. The cut points take the pairs in turn; when they are few,
each gets both. What counts as a change is in `trades_moved`, which excuses an honest purchase at
the close of a hidden bar.

It is built as a rerun of the script itself, not as a rule about its text, because a script is free
Python and only its trades say what it used. A difference is a reading, never a refusal: the result
still comes back with a plain note. The same difference also appears for a stop or limit inside the
bar (that bar's range is hidden) and for a script that is not repeatable, so the note says to check
the script rather than that it cheats.

A Monte Carlo is checked on its base run. A walk-forward is checked on one variant, the best over
all bars, which is run once more for it: checking every variant would take 17 runs for each.

`best_price` counts the fills at the high or the low of their bar on the trades as they are, so a
run whose check was skipped is looked at too, and `suspected` joins the two.

Their `_normalize` reads the rerun trades, not ours: ours would also count a fill on the hidden bar,
which is not a difference in trades.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError, BacktestResult, Trade
from lse_terminal.backtest.runner import PythonRunner

from alpha_terminal.engine.best_price import BestPrice, count
from alpha_terminal.engine.datastore import RecordedDatasets
from alpha_terminal.engine.later_bars import changed_copies
from alpha_terminal.engine.script_errors import FAILURES
from alpha_terminal.engine.state import CallState, note
from alpha_terminal.engine.trades_moved import exit_kinds, moved
from alpha_terminal.text import day, minute

DEFAULT_CHECKS = 8
FEW_ENTRIES = 3  # up to this many entry bars, each is checked on both pairs of copies
# Each pair of copies of `later_bars` by its name.
PAIRS: dict[str, dict[str, Any]] = {
    "whole": {},
    "flat": {"hide": True},
    "shaped": {"hide": True, "shaped": True},
    "widened": {"widen": True},
    "over": {"widen": True, "closes_at": "high"},
    "under": {"widen": True, "closes_at": "low"},
}
# The pair for each kind of exit. A bar left at its open is hidden.
PAIR_OF_EXIT = {"close": "whole", "inside": "widened", "over": "over", "under": "under"}
# The check runs the script up to 17 times: a first run near this length would take 85 s, and one
# twice as long would pass the assistant tool's 150 s wait.
SKIP_AFTER_SECONDS = 5.0
# The assistant's tool waits 300 s for a walk-forward or a Monte Carlo. The rest is left for the
# work that is not a script run (the paths, the ledger row).
CALL_SECONDS = 260.0

OTHER_CAUSES = (
    "a stop or limit order inside the bar, a purchase at the same close that the rule reads, or "
    "unseeded random numbers can also cause this."
)
SIDE_NOTE = "Side datasets were not cut for the look-ahead check."


@dataclass(frozen=True)
class Lookahead:
    checked: int  # cut points checked, those at entries and those at exits together
    reruns: int  # script runs made: two for each pair of copies
    flags: tuple[tuple[int, str], ...]  # (bar, "entry" or "exit") for each cut point that moved
    errors: int  # reruns that raised, which is no evidence either way

    @property
    def flagged_cuts(self) -> int:
        return len(self.flags)

    @property
    def first_bar(self) -> int | None:
        return min((bar for bar, _ in self.flags), default=None)


UNCHECKED = -1  # a number, because the table for Home holds nothing else
NOT_CHECKED = Lookahead(checked=0, reruns=0, flags=(), errors=0)


def cut_points(trade_bars: Iterable[int], k: int) -> list[int]:
    """Up to `k` distinct bars spread evenly from the first to the last."""
    bars = sorted(set(trade_bars))
    if k == 0 or not bars:
        return []
    picks = [bars[int(j)] for j in np.linspace(0, len(bars) - 1, min(k, len(bars)))]
    return list(dict.fromkeys(picks))


def _frames(df: pd.DataFrame, row: int, pairs: Iterable[str]) -> Iterator[tuple[str, pd.DataFrame]]:
    for pair in pairs:
        quiet, wild = changed_copies(df, row, **PAIRS[pair])
        # Only the wild copy of these two has another close.
        yield "widened" if pair in ("over", "under") else pair, quiet
        yield pair, wild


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


def most_reruns(k: int) -> int:
    """The most script runs that a check at up to `k` cut points makes."""
    return 2 * min(DEFAULT_CHECKS, 2 * k)


def _hidden_pairs(bars: Sequence[int], both: int) -> dict[int, tuple[str, ...]]:
    """Each hidden bar with its pairs of copies: the first `both` bars get two."""
    return {
        bar: ("flat", "shaped") if place < both else (("flat", "shaped")[place % 2],)
        for place, bar in enumerate(bars)
    }


def _exit_cuts(kinds: Mapping[int, str], k: int) -> list[int]:
    """The exit bars to cut at: in a full check the first of each kind, else a quarter, spread."""
    first = {kind: bar for bar, kind in reversed(kinds.items())}
    if k == DEFAULT_CHECKS and len(first) > 1:
        return sorted(first.values())
    return cut_points(kinds, max(1, k // 4))


def _plan(
    base: Sequence[Trade], seen: pd.DataFrame, k: int
) -> list[tuple[int, str, tuple[str, ...]]]:
    """The cut points: bar, "entry" or "exit", and the names of the pairs of copies."""
    kinds = exit_kinds(base, seen)
    exits = _exit_cuts(kinds, k)
    entries = cut_points((t._entry_i for t in base), k - max(1, k // 4, len(exits)))
    # No more second pairs than there is room for, or many exit cuts would make the check run the
    # script more often than `most_reruns` says.
    room = DEFAULT_CHECKS - len(exits) - len(entries)
    both = min(FEW_ENTRIES, room) if len(entries) <= FEW_ENTRIES else 0
    hidden = [bar for bar in exits if kinds[bar] == "open"]
    if len(exits) > 1 and len(hidden) == 1:
        pairs = {hidden[0]: ("shaped",)}  # it finds more of the exits that read their own bar
    else:
        pairs = _hidden_pairs(hidden, 1 if len(exits) == 1 else 0)
    plan = [(bar, "entry", names) for bar, names in _hidden_pairs(entries, both).items()]
    return plan + [(bar, "exit", pairs.get(bar) or (PAIR_OF_EXIT[kinds[bar]],)) for bar in exits]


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
    """Rerun `script` at up to `k` cut points and list those whose trades moved.

    `df` is the frame as it was before the script first ran: the script gets `df` itself and may
    re-index it or drop rows. `seen` is the frame as the script left it, which the bar numbers of
    `base` count; it defaults to `df`. A flag names the row of `df`.
    """
    seen = df if seen is None else seen
    fresh = datasets.fresh if isinstance(datasets, RecordedDatasets) else lambda: datasets
    plan = _plan(base, seen, k)
    flags: list[tuple[int, str]] = []
    errors = reruns = 0
    for bar, kind, pairs in plan:
        row = _source_row(df, seen, bar)
        if row is None:
            errors += 2
            continue
        differs = False
        for pair, frame in _frames(df, row, pairs):
            reruns += 1
            try:
                raw, _ = runner._execute(script, frame, params, fresh(), timeout)
                rerun = PythonRunner._normalize(runner, raw, frame)
            except FAILURES:
                errors += 1
                continue
            # Read after the run, as `seen` is: the script may drop rows of the copy or round it.
            own = _source_row(frame, df, row)
            close = float("nan") if own is None else float(frame["close"].iloc[own])
            differs |= moved(base, rerun, bar, kind, seen, pair, close)
        if differs:
            flags.append((row, kind))
    return Lookahead(len(plan), reruns, tuple(flags), errors)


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
        f"Look-ahead suspected: trades up to {day(ts)} changed when later bars, or "
        "that bar's high, low, close and volume, were changed. The script may read future bars; "
        f"{OTHER_CAUSES}"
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
    script, df, params, datasets, timeout = fed
    fills = state.best_price = count(trades, df)
    if state.depth and not state.check_inner:
        return {}
    best = _best_price_readings(state, fills)
    if sentence := left_out(state, took):
        note(sentence)
        return {**readings(NOT_CHECKED, ""), **best}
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
    return {**readings(found, shown), **best}


def _best_price_readings(state: CallState, found: BestPrice) -> dict:
    """The readings of the counted fills; the notes and the label are set here."""
    for sentence in found.sentences:
        state.lookahead_flagged = True
        note(sentence)
    return found.readings


def suspected(readings: Mapping) -> bool:
    """Did a rerun move a trade, or are most fills at the best price of their bar?"""
    return (readings.get("alphaLookaheadFlags") or 0) > 0 or bool(
        readings.get("alphaBestPriceFlag")
    )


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
    return {k: v for k, v in stats.items() if k.startswith(("alphaLookahead", "alphaBestPrice"))}


def figures_in(readings: Mapping) -> dict:
    """The readings without those of this check, which say nothing about the result."""
    return {k: v for k, v in readings.items() if k not in found_in(readings)}


def read_best(
    state: CallState,
    run: Callable[[dict], BacktestResult],
    result: Mapping,
    spent: Sequence[float],
    fills: Sequence[BestPrice | None],
) -> dict:
    """The look-ahead readings of a walk-forward: its best variant over all bars, run once more.

    `spent` holds the seconds of each run and `fills` its counted fills, in grid order.
    A variant too slow to be checked is not run again, so a call that fits the assistant's wait
    without the check still fits.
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
            return _unchecked(state, fills)
        looked = found_in(run(dict(variants[best]["params"])).stats)
    except BacktestError as error:
        note(
            f"Look-ahead check not made: the best variant failed when it was run again ({error}). "
            "This call is not checked for look-ahead."
        )
        return _unchecked(state, fills)
    finally:
        state.check_inner = False
        state.returns, state.per_bar_sharpe = kept
    if looked["alphaLookaheadChecked"]:
        note(_best_note(result["alphaBestParams"], len(variants)))
    return looked


def _unchecked(state: CallState, fills: Sequence[BestPrice | None]) -> dict:
    found = fills[state.best_place]
    assert found is not None  # the best variant is one whose run ended
    return {**readings(NOT_CHECKED, ""), **_best_price_readings(state, found)}


def _best_note(name: str, variants: int) -> str:
    if variants == 1:
        return "Look-ahead was checked on the one variant that was run."
    return (
        f"Look-ahead was checked on one variant, the best over all bars ({name}). "
        "The other variants were not checked."
    )
