"""Do candle patterns work on a market? The 18 candles of `candles.py`, tested as one family.

Why it is built this way: whoever tests one candle at a time finds a good one by luck. So all of
them are read in one call, each p value is corrected for their number, and the ledger row counts
each one as a try, because a person can choose any of them. Every candle keeps its line in the
order of the file, never by size, so a poor one cannot be left out. Each has its own random
numbers, so one candle never moves the figure of another.

The assistant uses it for a question like "Do candle patterns work on SPY?":

    from alpha_terminal.setup_lab import candle_table; print(candle_table(df, symbol="SPY"))
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note, dividend_note
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.setup_lab.ahead import check_lookahead, cut_counts
from alpha_terminal.setup_lab.candles import WARMUP, candles
from alpha_terminal.setup_lab.facts import lookahead_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.report import bare, costs_words, parts_cell, percent
from alpha_terminal.setup_lab.study import (
    complete_returns,
    forward_returns,
    generator,
    look_key,
    read_market,
    record,
    split_parts,
)
from alpha_terminal.setup_lab.when import corrected, surprise
from alpha_terminal.text import Reading, day

KIND = "candle_table"
# The owner's check, on walks made as in the test: 2,500 bars, seeds 0 to 299, horizon 5 and 0.10% a
# side. 4 of 5,371 candle tests had a corrected p under 0.05, and 4.2% a raw one. The count hangs a
# little on the random draws: this module with seed 7 gives 5 of the same 5,371, and 4.1%.
LUCK_CHECK = "In a check on 300 random price series, 4 such tables showed a corrected p under 0.05."
OUR_LIMITS = "Programs draw the limits of a candle in different ways; these are ours."
LSE_HOURS = (
    "LSE's daily bar is a UTC day with the hours before and after the market, so its candles "
    "differ from a chart of regular hours."
)


def _kept(mask: np.ndarray, horizon: int) -> list[int]:
    """The matches from the warm-up on, each more than `horizon` bars after the last kept one.

    So no two returns of one candle share a day.
    """
    kept: list[int] = []
    for bar in np.flatnonzero(mask).tolist():
        if bar >= WARMUP and (not kept or bar - kept[-1] > horizon):
            kept.append(bar)
    return kept


def _rows(
    ts: np.ndarray, found: pd.DataFrame, usable: tuple[Any, Any], horizon: int, seed: int
) -> list[dict]:
    """One row per candle in the order of the file, also for one without a match."""
    rows = []
    for name in found.columns:
        matches = _kept(found[name].to_numpy(), horizon)
        complete, own = complete_returns(matches, usable)
        row = {
            "candle": name,
            "n": len(complete),
            "too_recent": len(matches) - len(complete),
            "bars": complete.tolist(),
            "returns": own.tolist(),
        }
        if len(complete):
            rng = generator(f"candle|{name}|{horizon}|{seed}")
            row |= {
                "mean": float(own.mean()),
                **split_parts(ts, complete, own),
                "p": surprise(own, usable[1], rng),
            }
        rows.append(row)
    tested = [row for row in rows if row["n"]]
    for row, value in zip(tested, corrected([row["p"] for row in tested]), strict=True):
        row["corrected_p"] = value
    return rows


def _p(value: float) -> str:
    # Two digits would print the smallest p values as 0.
    return f"{value:.2f}" if value >= 0.1 else f"{value:.4f}"


def _line(row: dict) -> str:
    if not row["n"]:
        return f"{row['candle']} | no match"
    return (
        f"{row['candle']} | {row['n']} {bare(row['mean'])} | {parts_cell(row)} | "
        f"{_p(row['p'])} {_p(row['corrected_p'])}"
    )


def _render(data: dict) -> str:
    rows, horizon, symbol = data["candles"], data["horizon"], data["symbol"]
    recent = sum(row["too_recent"] for row in rows)
    # The long histories of the owner's own files hold regular hours only.
    from_lse = data["stock_or_fund"] and not symbol.upper().endswith("_LONG")
    lines = [
        f"{symbol} daily {day(data['bars_from'])} to {day(data['bars_to'])}: candles, "
        f"{horizon} bar{'' if horizon == 1 else 's'} held from the next open, "
        f"costs {costs_words(data['commission_pct'], data['commission_from'])}; "
        f"all {data['usable']} usable bars {percent(data['usable_mean'])}.",
        *data["notes"],
        *([data["bars_note"]] if data["bars_note"] else []),
        "candle | n, mean % | earlier % n, recent % n | p, corrected p",
        *(_line(row) for row in rows),
        *(
            [
                f"{recent} {'match is' if recent == 1 else 'matches are'} too recent for this "
                "horizon and not counted."
            ]
            if recent
            else []
        ),
        f"{data['tested']} candle{' was' if data['tested'] == 1 else 's were'} tested. By luck "
        "alone about 1 in 20 has a p under 0.05. The corrected p counts all of them.",
        LUCK_CHECK,
        OUR_LIMITS,
        *([LSE_HOURS] if from_lse else []),
        f"Recent: the last third of the time. {SURVIVORS}",
    ]
    if data["run_id"]:
        said = f"Recorded as run {data['run_id']}; each candle tested counts as one try."
        lines.append(data["repeat"].counted(data["run_id"], said))
    return "\n".join(lines)


def candle_table(
    df: pd.DataFrame,
    *,
    symbol: str,
    horizon: int = 5,
    commission_pct: float | None = None,
    seed: int = 7,
) -> Reading:
    """What came after each of the 18 candles on one market, beside all its usable bars.

    `df` is the frame of `load_bars`; `horizon` is the number of bars held. For the question
    "Do candle patterns work on SPY?".
    """
    if horizon < 1:
        raise SetupLabError("horizon must be 1 or more.")
    nothing = {"symbol": symbol, "candles": []}
    if len(df) < WARMUP + horizon + 2:
        return Reading(
            f"{symbol} has {len(df)} bars, too few to read candles: {WARMUP + horizon + 2} are "
            f"needed for a horizon of {horizon}.",
            nothing,
        )
    data = read_market(df, symbol, WARMUP, commission_pct, seed)
    usable = forward_returns(df, WARMUP, horizon, data["commission_pct"])
    found = candles(df)
    rows = _rows(df["ts"].to_numpy(dtype=np.int64), found, usable, horizon, seed)
    tested = sum(row["n"] > 0 for row in rows)
    if not tested:
        # No return after a candle was looked at, so there is no try to record.
        return Reading(
            f"None of the {len(rows)} candles is on a bar of {symbol} that has {horizon} bars "
            "after it.",
            nothing,
        )
    any_candle = found.any(axis=1).to_numpy()
    bars = [int(bar) for bar in np.flatnonzero(any_candle) if bar >= WARMUP]
    seen = check_lookahead(df, lambda cut: candles(cut).any(axis=1), any_candle, bars)
    data |= {
        "horizon": horizon,
        "usable": len(usable[1]),
        "usable_mean": float(usable[1].mean()),
        "candles": rows,
        "tested": tested,
        "lookahead": seen,
        # The dividend sentence is the one place that tells a stock or a fund by its name.
        "stock_or_fund": bool(dividend_note(symbol, df)),
        "notes": [*data["notes"], *lookahead_facts(seen), *data_flags(df, ())[1]],
    }
    if sentence := contract_note(symbol, df):
        data["notes"].append(sentence)
    asked = {"horizon": horizon, "commission_pct": data["commission_pct"], "seed": seed}
    key = look_key(df, [KIND, symbol, *asked.values()])
    same = settings_key(KIND, market=symbol, **asked)
    counts = cut_counts(seen)
    record(KIND, data, tested, {"horizons": [horizon]}, key, lookahead=counts, settings_key=same)
    return Reading(_render(data), data)
