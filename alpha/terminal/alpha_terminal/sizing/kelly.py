"""How large a position the trades of a run support, and how sure that is.

Example prompt: "How large could I bet with the trades of run 12?"

The size with the fastest growth is the one that maximises the mean log growth of the account over
the trades (Kelly 1956, "A New Interpretation of Information Rate"; Thorp 1969, "Optimal Gambling
Systems for Favorable Games"). It takes the average of the past as certain, and the average of a
few trades is not. So the same size is worked out once more with every trade moved down by the same
amount, until their mean is the low end of its 95% range.

Why it is built this way: everything comes from the stored result and bars, so the script is not
rerun. A trade's profit is after commission and in percent of the money in that trade; a size s is
the value of the position over the account, so the account changes by s times that profit. The
trades are taken one after the other in their order. That hides a fall inside a trade, so one line
gives the worst fall of the run day by day. This describes sizes and picks none, so a look adds no
try. It reads closed trades only and gives no signal, so it cannot look ahead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.optimize import brentq

from alpha_core import DataError
from alpha_terminal.engine.checks import SHARPE_INTERVAL_MAX_BARS
from alpha_terminal.engine.held import empty_line, held_trades, still_open
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    RecordedError,
    find_row,
    record_look,
    sizes_used,
    warnings_of,
    with_interest,
)
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.reports.words import market_parts
from alpha_terminal.text import Reading, day, table
from alpha_validation.bootstrap import block_bootstrap_ci

KINDS = ("run", "montecarlo", "walkforward")  # the kinds that store their trades
FEWEST = 3
SEED = 20261227
NAMES = {
    "used": "used in this run",
    "full": "full (fastest growth)",
    "half": "half of it",
    "quarter": "a quarter of it",
    "low": "full, at the low end",
}
BEST_SETTINGS = (
    "These are the trades of its best settings, chosen on the same bars, so the sizes below are "
    "too large."
)
NO_LOSS = (
    "No trade lost, so these trades give no limit for the size. That is a sign of too few trades, "
    "not of safety."
)
NO_EDGE = "The mean trade is not above 0, so the size with the fastest growth is 0."
NO_EDGE_LOW = "At the low end of the range there is no edge, so the size there is 0."
SAME_TRADES = (
    "These sizes were worked out from the same trades they are shown on, so the growth beside them "
    "is the best case."
)
KELLY = (
    "Kelly uses the average of the past as if it were certain. In the textbook case, an account at "
    "full size has about one chance in two to fall to half of its start at some time."
)
BORROWED = "A size above 1.00 needs borrowed money, and its interest is not counted."
OVERLAP = "Some trades overlap. This treats them as one after the other."
NOT_A_STOP = "This is not a stop size. For shares with a stop, use position_size."


def growth_optimal(ret: np.ndarray) -> float:
    """The size that maximises mean log growth; 0 without an edge. It needs one losing trade."""
    if float(ret.mean()) <= 0:
        return 0.0
    upper = (1 - 1e-9) / -float(ret.min())

    def slope(size: float) -> float:
        return float(np.mean(ret / (1 + size * ret)))

    return float(brentq(slope, 0.0, upper, xtol=1e-14, rtol=1e-14))


def _path(changes: np.ndarray) -> tuple[float, float]:
    """Where an account of 1.00 ends after these changes in turn, and its worst fall in percent."""
    # An account that is gone stays gone: it cannot turn positive again with the next change.
    account = np.cumprod(np.r_[1.0, np.maximum(0.0, 1 + changes)])
    fall = 1 - account / np.maximum.accumulate(account)
    return float(account[-1]), float(fall.max()) * 100


def outcome(ret: np.ndarray, size: float) -> dict:
    """The account from 1.00 over the trades in their order, always holding `size` of it."""
    final, fall = _path(size * ret)
    return {
        "size": size,
        "final": final,
        "worst_fall_pct": fall,
        "worst_trade_pct": max(0.0, -float(ret.min())) * size * 100,
    }


def _mean_range(ret: np.ndarray) -> tuple[float, float] | None:
    """The 95% range of the mean trade; None when it cannot be computed."""
    if len(ret) > SHARPE_INTERVAL_MAX_BARS:  # its redraws would not fit in the memory
        return None
    try:
        found = block_bootstrap_ci(
            ret, lambda v: float(v.mean()), confidence=0.95, n_resamples=2000, seed=SEED
        )
    except DataError:
        return None
    ends = found.lower, found.upper
    return ends if all(map(math.isfinite, ends)) else None


def _during(trades: Sequence[Mapping]) -> list[bool]:
    return [bool(still) for still in still_open(trades)]


def _load(run: int) -> tuple[dict, dict]:
    row = find_row(run)
    if row.get("kind") not in KINDS:
        raise RecordedError(f"Run {run} keeps no trades. Use the number of a backtest.")
    if "error" in (row.get("labels") or []):
        raise RecordedError(f"Run {run} ended with an error, so it has no trades to read.")
    return row, with_interest(row, load_result(row.get("result_sha256") or ""))


def _head(row: Mapping) -> list[str]:
    symbol, frame = market_parts(row)
    pct = (row.get("costs") or {}).get("pct")
    cost = f"commission {pct:g}% a side" if pct else "not after costs"
    dates = f"{day(row['bars_from'])} to {day(row['bars_to'])}"
    lines = [f"Run {row['run_index']}: {symbol} {frame}, {dates}, {cost}.", *warnings_of(row)]
    return lines + ([BEST_SETTINGS] if row["kind"] == "walkforward" else [])


def _mean_line(ret: np.ndarray, ends: tuple[float, float] | None) -> str:
    mean = f"{len(ret)} trades. Mean trade {ret.mean():+.2%} of the money in it"
    if ends is None:
        return f"{mean}. The range of the mean trade could not be computed, so its row is left out."
    return f"{mean}, 95% range {ends[0]:+.2%} to {ends[1]:+.2%}."


def _rows(ret: np.ndarray, used: float, low: float | None) -> list[dict]:
    full = growth_optimal(ret)
    sizes = {"used": used, "full": full, "half": full / 2, "quarter": full / 4}
    if low is not None:
        # The same trades with a smaller edge: each moved down until their mean is the low end.
        sizes["low"] = growth_optimal(ret - ret.mean() + low) if low > 0 else 0.0
    return [
        {"name": name, **outcome(ret, size)} for name, size in sizes.items() if math.isfinite(size)
    ]


def _amount(value: float) -> str:
    return f"{value:.4f}" if value < 1e4 else f"{value:.3e}"


def _table(rows: Sequence[Mapping]) -> str:
    cells = [
        ["", "size", "account from 1.00", "worst fall, trade to trade", "loss on the worst trade"]
    ]
    cells += [
        [
            NAMES[row["name"]],
            f"{row['size']:.2f}",
            _amount(row["final"]),
            f"{row['worst_fall_pct']:.2f}%",
            f"{row['worst_trade_pct']:.2f}%",
        ]
        for row in rows
    ]
    return table(cells)


def bet_size(run: int) -> Reading:
    """The sizes that the closed trades of run `run` support; 1.00 is the whole account."""
    try:
        row, result = _load(run)
    except (RecordedError, RunStoreError) as error:
        return Reading(str(error), {})
    side_rate = ((row.get("costs") or {}).get("pct") or 0.0) / 100
    trades, empty = held_trades(result, side_rate)
    if len(trades) < FEWEST:
        made = "no trades" if not trades else f"only {len(trades)} closed"
        return Reading(f"Run {run} made {made}, and a size needs at least {FEWEST} trades.", {})
    ret = np.array([trade["pnl_pct"] for trade in trades]) / 100
    ends = _mean_range(ret)
    data: dict = {"trades": len(ret), "returns": ret.tolist(), "mean_pct": float(ret.mean()) * 100}
    data["empty"] = empty
    data["day_by_day_fall_pct"] = _path(np.array(result["returns"], dtype="float64"))[1]
    if ends is not None:
        data["low_pct"], data["high_pct"] = (end * 100 for end in ends)
    lines = [*_head(row), _mean_line(ret, ends), *([empty_line(empty)] if empty else [])]
    if ret.min() >= 0:
        lines.append(NO_LOSS)
    else:
        known = sizes_used({**result, "trades": trades})
        known = known[np.isfinite(known)]
        used = float(np.median(known)) if len(known) else math.nan
        # Moved up instead of down, the trades would show more than was measured.
        data["rows"] = _rows(ret, used, None if ends is None else min(ends[0], float(ret.mean())))
        lines += [_table(data["rows"]), *([NO_EDGE] if ret.mean() <= 0 else [])]
        if ends is not None and ends[0] <= 0:
            lines.append(NO_EDGE_LOW)
        lines += [SAME_TRADES, KELLY, BORROWED]
    lines.append(f"Day by day this run fell {data['day_by_day_fall_pct']:.2f}% at worst.")
    if any(_during(trades)):
        lines.append(OVERLAP)
    lines += [NOT_A_STOP, record_look(row, "bet_size", {}), SURVIVORS]
    return Reading("\n".join(lines), data)
