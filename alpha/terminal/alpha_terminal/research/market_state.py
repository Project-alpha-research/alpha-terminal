"""Calm or stormy, known at the close of each bar, and a recorded run held to it.

`state_on(df)` gives each bar its state from the past alone, so a rule may use it. `only_calm(12)`
puts three such filters on the trades of run 12, one at a time. A prompt that leads here: "Only
trade in calm markets, and tell me if that helps."

Why it is built this way: a split of a finished run by states that were fitted on the whole period
explains the past, and nobody could have traded it. Here the model of `research.calm` is fitted once
a year on the bars before that year (Hamilton 1989 through the carried `alpha_validation.regimes`),
and each trade is judged on the bar before its entry, when its order was made. The trades are the
script's own; a filter only leaves some out, and the engine's accounting books what is left. All
rows start on the same bar, the first one on which all three filters are known, because a row that
also held the flat bars before it would show another Sharpe for no reason in the market.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_core import DataError
from alpha_terminal.engine.accounting import account
from alpha_terminal.engine.paired import sharpe_difference
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    raw_trades,
    record_look,
)
from alpha_terminal.engine.walkforward import returns_of, sharpe
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research.calm import (
    CALM,
    FIRST_FIT,
    MIN_EACH,
    ONE_STATE,
    REFIT,
    STORMY,
    Switch,
    calm_less_stormy,
    fit_switch,
    kept,
    states,
)
from alpha_terminal.setup_lab import states as setup_states
from alpha_terminal.text import Reading, day
from alpha_terminal.text import table as text_table
from alpha_validation.metrics import cagr, max_drawdown

DAY_SECONDS = 86_400
KEEP_FITS = 256
FILTERS = ("Not in a storm", "Above the 200-bar average", "Not in the wild third")
CHANCE = "This cannot be told apart from chance."
_FITS: dict[str, Switch | None] = {}


def _kept_fit(past: np.ndarray) -> Switch | None:
    """`fit_switch`, once for the same moves.

    Setup Lab reruns a rule on changed copies of the bars. The fits up to the change get the same
    moves, so they get the same numbers here at no cost; only the later ones are made again.
    """
    key = hashlib.sha256(np.ascontiguousarray(past).tobytes()).hexdigest()
    if key not in _FITS:
        if len(_FITS) >= KEEP_FITS:
            _FITS.clear()
        _FITS[key] = fit_switch(past)
    return _FITS[key]


def state_on(df: pd.DataFrame) -> pd.DataFrame:
    """Three states of each daily bar, all known at its close; the index is that of `df`.

    `state`: "calm", "stormy", "one state" where the market moved the same all the time, or None in
    the first 500 bars. `average`: "above" or "below" the 200-bar average. `volatility`: "calm
    third", "middle third" or "wild third" of the bars before.
    `attrs["unsettled"]` is the number of yearly fits that did not settle; last year's numbers then
    go on. 2,500 bars take about a second, and the look-ahead check of Setup Lab about 15 times as
    long. As a filter in a Setup Lab rule, with `warmup=500`:

        lambda df: my_rule(df) & (state_on(df)["state"] != "stormy").to_numpy()

    A market with one state keeps its days that way.
    """
    found, unsettled = states(df["close"].to_numpy(dtype="float64"), _kept_fit)
    table = setup_states.states(df)
    out = pd.DataFrame(
        {
            "state": found,
            "average": table["200-bar average"].to_numpy(dtype=object),
            "volatility": table["volatility"].to_numpy(dtype=object),
        },
        index=df.index,
        dtype=object,
    )
    out.attrs["unsettled"] = unsettled
    return out


def _allowed(table: pd.DataFrame) -> list[np.ndarray]:
    """For each filter True, False or None (not known yet) on each bar."""
    answers = (
        ("state", table["state"] != STORMY),
        ("average", table["average"] == "above"),
        ("volatility", table["volatility"] != "wild third"),
    )
    return [yes.astype(object).where(table[name].notna(), None).to_numpy() for name, yes in answers]


def _booked(
    rec: Recorded, trades: Sequence[Trade], frame: pd.DataFrame, start: int
) -> tuple[dict, pd.Series, list[Trade]]:
    """The figures of these trades from bar `start` on, their returns by bar, and the trades."""
    own = [copy.copy(trade) for trade in trades]  # the accounting writes on what it is given
    booked = account(own, frame, rec.capital, rec.cost_pct / 100)
    equity = np.array([value for _, value in booked.equity_curve], dtype="float64")[start:]
    returns = returns_of(equity)
    varies = len(returns) > 1 and float(np.std(returns, ddof=1)) > 0
    per_bar = sharpe(returns) if varies else None
    try:
        grown, fall = cagr(equity, periods_per_year=rec.per_year), -max_drawdown(equity)
    except DataError:  # the account was lost: a yearly figure has no meaning
        grown = fall = None
    figures = {
        "trades": len(own),
        "return": grown,
        "per_bar": per_bar,
        "sharpe": None if per_bar is None else per_bar * math.sqrt(rec.per_year),
        "fall": fall,
        "held": booked.bars_in_market / len(equity),
    }
    times = frame["ts"].to_numpy(dtype="int64")[start + 1 :][: len(returns)]
    return figures, pd.Series(returns, index=times), own


def _shown(value: float | None, form: str) -> str:
    if value is None:
        return NOT_DEFINED
    text = format(value, form)
    # A small loss that rounds to nothing is 0.0 and not -0.0.
    return text if text.strip("-0.%") else text.lstrip("-")


def _table(rows: Sequence[Mapping]) -> str:
    head = ["Trades taken", "Trades", "Return a year", "Sharpe", "Worst fall", "Bars in a trade"]
    lines = [[*head, "Sharpe less the run's (95% range)"]]
    for name, row in zip(("As tested", *FILTERS), rows, strict=True):
        gap = row["gap"]
        beside = "no range"
        if name == "As tested":
            beside = ""
        elif gap is not None:
            less, low, high = (_shown(gap[key], ".2f") for key in ("difference", "low", "high"))
            beside = f"{less} ({low} to {high})"
        lines.append(
            [
                name,
                str(row["trades"]),
                _shown(row["return"], ".1%"),
                _shown(row["sharpe"], ".2f"),
                _shown(row["fall"], ".1%"),
                f"{row['held']:.0%}",
                beside,
            ]
        )
    return text_table(lines)


def _matters(found: Mapping | None) -> str:
    """Does a trade made in calm markets end differently from one made in stormy markets?"""
    if found is None:
        return f"Fewer than {MIN_EACH} trades in one of the states."
    low, high = found["range"]
    calm, stormy, gap = (_shown(found[key], ".1f") for key in ("calm", "stormy", "gap"))
    said = (
        f"A trade in calm markets made {calm}% on average, one in stormy markets {stormy}%. The "
        f"difference is {gap} points, 95% range {_shown(low, '.1f')} to {_shown(high, '.1f')}."
    )
    return f"{said} {CHANCE}" if low <= 0 <= high else said


def _newest_fit(close: np.ndarray) -> Switch | None:
    """The numbers that give the newest bar its state."""
    moves = close[1:] / close[:-1] - 1
    starts = reversed(range(FIRST_FIT, len(close), REFIT))
    return next((fit for s in starts if (fit := _kept_fit(moves[: s - 1])) is not None), None)


def _now(table: pd.DataFrame, frame: pd.DataFrame) -> tuple[str, tuple[float, float] | None]:
    """The state on the newest bar, and the usual daily move in each state when it has two."""
    seen = table["state"].tolist()
    changes = [i for i, (one, two) in enumerate(pairwise(seen), start=1) if one != two]
    lasted = len(seen) - (changes[-1] if changes else 0)
    text = (
        f"Now ({day(int(frame['ts'].iloc[-1]))}): {seen[-1]}, for {lasted} "
        f"{'bar' if lasted == 1 else 'bars'}."
    )
    if seen[-1] == ONE_STATE:
        return f"{text} The newest yearly fit found no calm and stormy days to tell apart.", None
    known = [state for state in seen if state is not None]
    numbers = _newest_fit(frame["close"].to_numpy(dtype="float64"))
    assert numbers is not None  # a state is known, so one fit has settled
    calm, stormy = (math.sqrt(value) for value in numbers.variances)
    text += (
        f" {known.count(CALM) / len(known):.0%} of the bars were calm. Calm days move about "
        f"{calm:.1%}, stormy ones about {stormy:.1%}. When the two moves are close to each other, "
        "the states mean little."
    )
    return text, (calm, stormy)


def _one_state(table: pd.DataFrame) -> list[str]:
    """How many bars have one state only; nothing when there is none."""
    count, known = int((table["state"] == ONE_STATE).sum()), int(table["state"].notna().sum())
    if not count:
        return []
    return [
        f"On {count:,} of {known:,} bars the model found no two states: this market moved the same "
        "all the time, so there was nothing to filter."
    ]


def _read(run: int) -> tuple[Recorded, list[Trade], pd.DataFrame, pd.DataFrame, int]:
    """The run, its trades, their bars, the states, and the first bar on which all are known."""
    rec = load_run(run)
    times = rec.bars["ts"].to_numpy()
    if len(times) < 2 or float(np.median(np.diff(times))) != DAY_SECONDS:
        raise RecordedError(
            f"Run {run} is not on daily bars. The states are fitted once a year of 252 daily bars, "
            "so use a daily run."
        )
    trades, frame = raw_trades(rec)
    if not trades:
        raise RecordedError(f"Run {run} made no trades, so there is nothing to filter.")
    table = state_on(frame)
    known = table.notna().all(axis=1).to_numpy()
    if not known.any():
        why = f"The first state needs {FIRST_FIT} bars before it"
        if len(frame) > FIRST_FIT:
            why = "No yearly fit found two states in them"
        raise RecordedError(
            f"Run {run} has {len(frame)} bars. {why}, so there is no state to filter with."
        )
    start = int(known.argmax())
    if all(trade._entry_i <= start for trade in trades):  # type: ignore[attr-defined]
        raise RecordedError(
            f"In run {run} every trade was entered before the first known state "
            f"({day(int(frame['ts'].iloc[start]))}), so there is nothing to filter."
        )
    return rec, trades, frame, table, start


def only_calm(run: int) -> Reading:
    """The recorded daily run `run` with three filters on its trades, each judged from the past.

    One ledger row with three tries, because the owner may keep one of the three.
    """
    try:
        rec, trades, frame, table, start = _read(run)
    except RecordedError as error:
        return Reading(str(error), {})
    used = [t for t in trades if t._entry_i > start]  # type: ignore[attr-defined]
    own, returns, booked = _booked(rec, used, frame, start)
    rows, allowed = [{**own, "gap": None}], _allowed(table)
    for number, answers in enumerate(allowed):
        chosen = [used[i] for i in kept(used, answers)]
        figures, held, _ = _booked(rec, chosen, frame, start)
        gap = sharpe_difference(returns, held, rec.per_year, f"only-calm:{run}:{number}")
        rows.append({**figures, "gap": gap})
    before = table["state"].to_numpy()[[t._entry_i - 1 for t in used]]  # type: ignore[attr-defined]
    # A trade that found no free cash was never made: its result of 0 would pull a mean to 0.
    made = np.array([trade.qty > 0 for trade in booked]) & (before != ONE_STATE)
    results = np.array([trade.pnl_pct for trade in booked])
    matters = calm_less_stormy(results[made], before[made] == CALM, f"only-calm:{run}")
    now, moves = _now(table, frame)
    unsettled, left_out = table.attrs["unsettled"], len(trades) - len(used)
    more = f"; {left_out} earlier trades are left out" if left_out else ""
    lines = [
        rec.headline(),
        f"All rows are read from {day(int(frame['ts'].iloc[start]))}, the first day on which all "
        f"three filters are known{more}. Each filter is read on the bar before the entry.",
        _table(rows),
        f"Does the state matter at all? {_matters(matters)}",
        *_one_state(table),
        now,
        *([f"{unsettled} yearly fits did not settle; the year before went on."] * bool(unsettled)),
        "Trades were left out; none was added. A script that waits for its own exit might have "
        "taken another trade instead. Three filters were looked at after the run was known.",
        SURVIVORS,
        record_look(
            rec.row,
            "only_calm",
            {},
            variants=len(FILTERS),
            sharpes=[row["per_bar"] for row in rows[1:] if row["per_bar"] is not None],
        ),
    ]
    data = {"rows": rows, "states": matters, "moves": moves, "left_out": left_out}
    return Reading("\n".join(lines), data)
