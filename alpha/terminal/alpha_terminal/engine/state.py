"""The state of one outside call to the engine (a run, a Monte Carlo or a walk-forward).

It lives in a context variable because one engine instance serves every request from the server's
thread pool. Each request runs in its own context, so two calls never see each other's state, and
nothing is kept on `self`. The frames and the Sharpe it keeps are what the ledger row of the
outside call records. Walk-forward and Monte Carlo call `run` inside: an inner call joins the
state of the outside call, so the whole call collects its notes and bar range in one place.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # `best_price` reads `accounting`, which reads this module
    from alpha_terminal.engine.best_price import BestPrice


@dataclass
class CallState:
    kind: str  # "run", "montecarlo" or "walkforward"
    depth: int = 0  # 0 inside the outside call, 1 or more inside a run it makes
    notes: list[str] = field(default_factory=list)
    bars_from: int | None = None  # epoch seconds of the first bar of the call's first window
    bars_to: int | None = None
    bar_count: int = 0
    split: dict = field(default_factory=dict)  # the split readings of the call's base run
    # The plain backtest of the call beside holding and random dates; empty for a walk-forward.
    beside: dict = field(default_factory=dict)
    # The cost readings of the call's first run; a walk-forward's total is its best variant's.
    cost: dict = field(default_factory=dict)
    fills_outside: int = 0  # fills outside their bar, counted by the latest `_normalize`
    fills_flagged: bool = False  # any run of the call had a fill outside its bar
    lookahead_flagged: bool = False  # the look-ahead check found a change, or `best_price` did
    best_price: BestPrice | None = None  # the counted fills of the latest run that ended
    check_inner: bool = False  # the inner run being made is to be checked for look-ahead
    # What the time limit of a call counts beside the runs it bounds: the look-ahead check
    # (`lookahead.left_out`) and the shuffled histories of a Monte Carlo.
    seconds_used: float = 0.0  # since the start of the call; set once its first runs are made
    script_seconds: float = 0.0  # one run of the script, the latest that was not a rerun
    best_place: int = 0  # a walk-forward: which of its runs, in grid order, was the best variant's
    runs_after: int = 0  # a Monte Carlo: the script runs of its permutation test
    fed_candles: pd.DataFrame | None = (
        None  # the first windowed frame of the call, as the script saw it
    )
    fed_datasets: dict[str, pd.DataFrame] = field(default_factory=dict)  # each side frame read
    per_bar_sharpe: float | None = None  # of the latest run's per-bar returns, not annualised
    # per-bar, of the latest run; a walk-forward sets the best variant's
    returns: np.ndarray = field(default_factory=lambda: np.array([]))
    # A walk-forward's joined test returns, the series of its out-of-sample Sharpe; None otherwise.
    oos_returns: np.ndarray | None = None
    # The result file's content for the row (see `run_store`): a run sets it from its own result,
    # a walk-forward from its best variant.
    stored_result: dict | None = None
    variants: int = 0  # parameter combinations tried; 0 until the call has succeeded
    variant_sharpes: list[float] = field(default_factory=list)
    # The bars the cleaning dropped, by the cleaner's keys.
    dropped: dict[str, int] = field(default_factory=dict)
    daily: bool = False  # the cleaning read the whole series as daily bars
    data_source: str = ""  # which data the launcher chose, when it chose; "" otherwise


_CALL: ContextVar[CallState | None] = ContextVar("alpha_engine_call", default=None)


@contextmanager
def call(kind: str) -> Iterator[CallState]:
    outer = _CALL.get()
    if outer is not None:
        outer.depth += 1
        try:
            yield outer
        finally:
            outer.depth -= 1
        return
    made = CallState(kind=kind)
    token = _CALL.set(made)
    try:
        yield made
    finally:
        _CALL.reset(token)


def current() -> CallState:
    found = _CALL.get()
    if found is None:
        # A bug in the engine, never something the user did.
        raise RuntimeError("the engine has no call state here: wrap the work in state.call()")
    return found


def note(sentence: str) -> None:
    notes = current().notes
    if sentence not in notes:
        notes.append(sentence)
