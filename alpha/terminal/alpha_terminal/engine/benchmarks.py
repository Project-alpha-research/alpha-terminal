"""A backtest beside holding the market, and beside its own trades on random dates.

Why it is built this way: a result alone cannot say whether the dates of the trades added
anything. So the random side keeps everything else of the strategy (number of trades, directions,
holding lengths in bars, size as a share of the account, order, commission) and moves only the
start bars. Both sides use the same bars and the accounting convention of `engine.accounting`: the
size is taken at the price and each side's fee is charged on top. It is a reading: no figure here
decides anything.

A random trade enters at a bar's open and leaves at the open `holding` bars later, or at the same
bar's close for a same-bar trade. The strategy's own return is worked out the same way before the
two are compared, so fills of its own cannot tilt the comparison.

On bars that carry dividends or a cash rate, holding gets its dividends. The random side works with
price ratios only, so there the strategy's trades are first booked again on prices alone.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import Account, account
from alpha_terminal.engine.stats import annual_return, curve_figures, measured_bars_per_year

DRAWS = 1000
INCOME_COLUMNS = ("dividend", "cash_rate")
PRICES_ONLY = "Both sides of this comparison leave dividends and interest out."


class NoPlacement(ValueError):
    """The trades cannot be placed on random dates; the message says why in plain words."""


def hold(df: pd.DataFrame, capital: float, side_rate: float) -> Account:
    """Buy at the first bar's open, sell at the last bar's close, with the whole account."""
    ts, last = df["ts"].to_numpy(dtype="int64"), len(df) - 1
    trade = Trade(
        entry_ts=int(ts[0]),
        exit_ts=int(ts[last]),
        direction="long",
        entry_price=float(df["open"].iloc[0]),
        exit_price=float(df["close"].iloc[last]),
        qty=float("nan"),
        pnl=0.0,
        pnl_pct=0.0,
        bars_held=last,
    )
    trade._entry_i, trade._exit_i = 0, last  # type: ignore[attr-defined]
    return account([trade], df, capital, side_rate)


def shares(trades: Sequence[Trade], capital: float) -> np.ndarray:
    """Each booked trade's size over the account at its entry; the trades do not overlap."""
    before = capital + np.r_[0.0, np.cumsum([t.pnl for t in trades])[:-1]]
    size = np.array([t.qty * t.entry_price for t in trades], dtype="float64")
    return np.where(before > 0, size / np.where(before > 0, before, 1.0), 0.0)


def placements(holding: np.ndarray, n_bars: int, draws: int, rng: np.random.Generator):
    """Start bars, one row per draw, uniformly over all placements in order without overlap.

    A trade takes `holding` bars (a same-bar trade takes its one bar) and the next may start
    where it ends. The spare bars are shared between the gaps by choosing where the trades stand
    among `spare + trades` positions, which gives every placement the same chance.
    """
    count = len(holding)
    width = np.maximum(holding, 1)
    # A last trade held over bars also needs the bar whose open it leaves at.
    spare = n_bars - int(width.sum()) - int(holding[-1] > 0)
    if spare < 0:
        raise NoPlacement("the trades do not fit into the bars one after another")
    picks = np.stack(
        [np.sort(rng.choice(spare + count, count, replace=False)) for _ in range(draws)]
    )
    return picks - np.arange(count) + np.r_[0, np.cumsum(width)[:-1]]


def _random_starts(trades: Sequence[Trade], holding: np.ndarray, n_bars: int, seed_text: str):
    if not trades:
        raise NoPlacement("there are no trades")
    entries = np.array([t._entry_i for t in trades])  # type: ignore[attr-defined]
    if (entries[1:] < entries[:-1] + np.maximum(holding[:-1], 1)).any():
        raise NoPlacement("some trades overlap")
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest(), "big")
    return entries, placements(holding, n_bars, DRAWS, np.random.default_rng(seed))


def _random_dates(
    trades: Sequence[Trade], df: pd.DataFrame, capital: float, side_rate: float, seed_text: str
) -> dict:
    holding = np.array([t.bars_held for t in trades], dtype="int64")
    entries, starts = _random_starts(trades, holding, len(df), seed_text)
    opens = df["open"].to_numpy(dtype="float64")
    closes = df["close"].to_numpy(dtype="float64")
    sign = np.array([1.0 if t.direction == "long" else -1.0 for t in trades])
    size = shares(trades, capital)

    def growth(at: np.ndarray) -> np.ndarray:
        leave = np.where(holding > 0, opens[at + holding], closes[at])
        ratio = leave / opens[at]
        factor = 1.0 + size * (sign * (ratio - 1.0) - side_rate - side_rate * ratio)
        # An account that lost everything stays at nothing.
        return np.prod(np.maximum(factor, 0.0), axis=-1)

    per_year = measured_bars_per_year(df["ts"].to_numpy(dtype="float64"))
    drawn = growth(starts)
    yearly = np.array([annual_return(1.0, g, len(df), per_year) for g in drawn])
    with np.errstate(invalid="ignore"):
        low, middle, high = np.percentile(yearly, [5, 50, 95])
    return {
        "alphaRandomDraws": DRAWS,
        "alphaRandomReturnPerYearPct": float(middle),
        "alphaRandomLowPct": float(low),
        "alphaRandomHighPct": float(high),
        "alphaRandomBeatPct": float((growth(entries) > drawn).mean() * 100.0),
    }


def _without_income(
    trades: Sequence[Trade], df: pd.DataFrame, capital: float, side_rate: float
) -> tuple[Sequence[Trade], pd.DataFrame]:
    """The trades and the bars on prices alone: income made the booked sizes larger."""
    carried = [column for column in INCOME_COLUMNS if column in df]
    if not carried:
        return trades, df
    copies, plain = [copy.copy(t) for t in trades], df.drop(columns=carried)
    for trade in copies:
        trade.qty = trade._asked_qty  # type: ignore[attr-defined]
    account(copies, plain, capital, side_rate)
    return copies, plain


def _words(found: dict, prices_only: bool) -> list[str]:
    needed = ("alphaRandomReturnPerYearPct", "alphaRandomLowPct", "alphaRandomHighPct")
    if not all(key in found for key in (*needed, "alphaHoldReturnPerYearPct")):
        return []
    middle, low, high = (found[key] for key in needed)
    shared = f" {PRICES_ONLY}" if prices_only else ""
    return [
        f"Random dates: the same trades placed on random dates made {middle:.1f}% a year "
        f"(middle), from {low:.1f}% to {high:.1f}%; the strategy beat "
        f"{found['alphaRandomBeatPct']:.0f}% of them.{shared} Holding the market made "
        f"{found['alphaHoldReturnPerYearPct']:.1f}% a year."
    ]


def compare(
    trades: Sequence[Trade],
    df: pd.DataFrame,
    booked: Account,
    capital: float,
    side_rate: float,
    seed_text: str,
) -> tuple[dict, list[str]]:
    """The flat readings of both comparisons and their sentences, for trades `account` booked."""
    held = hold(df, capital, side_rate)
    per_year, sharpe, fall = curve_figures(held.equity_curve, capital, held.final_equity)
    own = curve_figures(booked.equity_curve, capital, booked.final_equity)
    found = {
        "alphaReturnPerYearPct": own[0],
        "alphaHoldReturnPerYearPct": per_year,
        "alphaHoldSharpe": sharpe,
        "alphaHoldMaxDrawdownPct": fall,
    }
    sentences: list[str] = []
    try:
        placed, plain = _without_income(trades, df, capital, side_rate)
        found |= _random_dates(placed, plain, capital, side_rate, seed_text)
    except NoPlacement as why:
        sentences.append(f"Random dates: not computed, because {why}.")
    finite = {key: value for key, value in found.items() if math.isfinite(value)}
    if len(finite) < len(found):
        left_out = ", ".join(key for key in found if key not in finite)
        sentences.append(f"Not defined for this run, so left out: {left_out}.")
    return finite, sentences + _words(finite, plain is not df)
