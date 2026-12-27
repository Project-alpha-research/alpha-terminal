"""The lines of a recorded run: its returns, its account, what it held and what the market did.

Why it is built this way: pictures, extra numbers and the reasons for a loss all start from the same
few series. Built once here from what the run stored, they cannot differ between two pages. Each
is indexed by the bar's epoch seconds, so two runs or a market can be joined on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import Recorded, RecordedError


def returns_by_bar(rec: Recorded) -> pd.Series:
    """The return into each bar after the first."""
    return pd.Series(rec.result["returns"], index=rec.result["ts"], dtype="float64")


def equity_by_bar(rec: Recorded) -> pd.Series:
    """The account at each bar's close, from the first bar on.

    The stored returns start after the first bar, so what a trade made or paid on the first bar is
    not in them. The stored net profit fixes the end of the line, and the line then starts at the
    account after the first bar. A run without that figure starts at the capital.
    """
    steps = returns_by_bar(rec)
    growth = np.r_[1.0, np.cumprod(1.0 + steps.to_numpy())]
    net = (rec.row.get("readings") or {}).get("netProfit")
    end = None if net is None else rec.capital + net
    start = end / growth[-1] if end is not None and end > 0 and growth[-1] > 0 else rec.capital
    return pd.Series(start * growth, index=[_first_bar(rec, steps), *steps.index])


def _first_bar(rec: Recorded, steps: pd.Series) -> int:
    """The bar before the first return: the first bar, or the first one the script kept."""
    ts = rec.bars["ts"].to_numpy(dtype="int64")
    if not len(steps):
        return int(ts[0])
    early = [t["entry_ts"] for t in rec.result["trades"] if t["entry_ts"] < steps.index[0]]
    return int(min(early, default=ts[max(int(ts.searchsorted(steps.index[0])) - 1, 0)]))


def _places(rec: Recorded) -> dict[int, int]:
    return {int(t): i for i, t in enumerate(rec.bars["ts"])}


def side_by_bar(rec: Recorded) -> pd.Series:
    """1 long, -1 short, 0 out: the side held from each bar into the next."""
    place = _places(rec)
    held = np.zeros(len(rec.bars))
    for trade in rec.result["trades"]:
        sign = 1.0 if trade["direction"] == "long" else -1.0
        held[place[trade["entry_ts"]] : place[trade["exit_ts"]]] += sign
    return pd.Series(np.clip(held, -1, 1), index=rec.bars["ts"].to_numpy())


def exposure_by_bar(rec: Recorded) -> pd.Series:
    """The value held at each bar's close over the account: 1 is all of it long, -0.5 half short.

    A side says nothing about size: a run that puts a tenth of the account in each trade loses a
    tenth of a market fall. It is nan where there is no account to divide by: before the first bar
    the script kept, and from the bar on which the account was gone. A run recorded before sizes
    were kept raises RecordedError.
    """
    if any(trade.get("qty") is None for trade in rec.result["trades"]):
        raise RecordedError(
            f"Run {rec.run} was recorded before trade sizes were kept. Run the test again."
        )
    place, close = _places(rec), rec.bars["close"].to_numpy(dtype="float64")
    value = np.zeros(len(rec.bars))
    for trade in rec.result["trades"]:
        span = slice(place[trade["entry_ts"]], place[trade["exit_ts"]])
        sign = 1.0 if trade["direction"] == "long" else -1.0
        value[span] += sign * trade["qty"] * close[span]
    held = pd.Series(value, index=rec.bars["ts"].to_numpy())
    # A script can drop bars from its frame; the account of such a bar is the one before it.
    equity = equity_by_bar(rec).reindex(held.index).ffill()
    return held / equity.where(equity > 0)


def market_by_bar(rec: Recorded) -> pd.Series:
    """The market's own close-to-close return into each bar after the first."""
    moves = rec.bars["close"].pct_change()
    moves.index = rec.bars["ts"].to_numpy()
    return moves.iloc[1:]
