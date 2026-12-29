"""A setup traded with a stop, a target and a time limit, in R, beside random dates.

R is the profit divided by the money risked. The exit of every usable bar is worked out first, and
the matches and the random dates then only pick from it, so both are filled by the same rules. The
order of prices inside a daily bar is not known, so a bar that reaches both the stop and the target
counts as the stop. Only the open comes first for certain, so it is looked at before the range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_patterns import OHLCV
from alpha_patterns.series import atr
from alpha_terminal.chart_bars import ohlcv
from alpha_terminal.engine.clean import contract_note, dividend_note
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.setup_lab.ahead import cut_counts
from alpha_terminal.setup_lab.controls import TRADES
from alpha_terminal.setup_lab.facts import lookahead_facts, plain_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.report import render_trade
from alpha_terminal.setup_lab.study import (
    Rule,
    SetupLabResult,
    forward_returns,
    horizon_figures,
    look_key,
    read_matches,
    record,
    too_few_bars,
)

ATR_BARS = 14
ENDS = ("stop", "target", "time")
STOP, TARGET, TIME = range(3)
# Below this share of the price a risk is only the rounding of a sum that should be 0.
NO_RISK = 1e-9


def exit_settings(
    direction: str,
    stop_atr: float | None,
    stop_pct: float | None,
    target_r: float | None,
    max_bars: int,
) -> dict:
    """The exit settings as the ledger keeps them; a `stop_atr` that is not used is None."""
    if direction not in ("long", "short"):
        raise SetupLabError('direction must be "long" or "short".')
    if max_bars < 1 or max_bars != int(max_bars):
        raise SetupLabError("max_bars must be a whole number of 1 or more.")
    stop = stop_atr if stop_pct is None else stop_pct
    if stop is None or not 0 < stop < math.inf:
        raise SetupLabError("The stop (stop_atr or stop_pct) must be a number above 0.")
    if target_r is not None and not 0 < target_r < math.inf:
        raise SetupLabError("target_r must be a number above 0; leave it out for no target.")
    return {
        "direction": direction,
        "stop_atr": float(stop) if stop_pct is None else None,
        "stop_pct": None if stop_pct is None else float(stop),
        "target_r": None if target_r is None else float(target_r),
        "max_bars": int(max_bars),
    }


def risks(
    bars: OHLCV, positions: np.ndarray, exits: dict, instead: str = "Send stop_pct instead."
) -> np.ndarray:
    """The distance from the entry to the stop, known at each match bar's close and the entry.

    `instead` tells the caller's user what to do on bars where that distance is 0.
    """
    entry = bars.open[positions + 1]
    if exits["stop_pct"] is not None:
        return entry * exits["stop_pct"] / 100
    risk = exits["stop_atr"] * atr(bars, ATR_BARS)[positions]
    if np.any(risk <= entry * NO_RISK):
        raise SetupLabError(
            f"The price did not move for {ATR_BARS} bars in a row, so a stop from the average "
            f"true range has no distance there. {instead}"
        )
    return risk


def outcomes(
    bars: OHLCV, positions: np.ndarray, risk: np.ndarray, exits: dict, *, use_stop: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a trade of each position: the gain in price, how it ended, and the bars it was held.

    Without `use_stop` nothing ends at the stop, and the target keeps its distance in risks.
    """
    opened, high, low, close = bars.open, bars.high, bars.low, bars.close
    if exits["direction"] == "short":
        # A short trade is a long trade on the prices turned upside down.
        opened, high, low, close = -opened, -low, -high, -close
    entry = opened[positions + 1]
    stop = entry - (risk if use_stop else math.inf)
    target = entry + (math.inf if exits["target_r"] is None else exits["target_r"]) * risk
    left_at = close[positions + exits["max_bars"]]
    ended = np.full(len(positions), TIME)
    held = np.full(len(positions), exits["max_bars"])
    is_open = np.ones(len(positions), dtype=bool)
    for bar in range(1, exits["max_bars"] + 1):
        now = positions + bar
        reached = [
            opened[now] <= stop,
            opened[now] >= target,
            low[now] <= stop,
            high[now] >= target,
        ]
        how = np.select(reached, [STOP, TARGET, STOP, TARGET], TIME)
        fill = np.select(reached, [opened[now], opened[now], stop, target])
        done = is_open & (how != TIME)
        left_at[done], ended[done], held[done] = fill[done], how[done], bar
        is_open &= ~done
    return left_at - entry, ended, held


def tradable_bars(df: pd.DataFrame) -> OHLCV:
    try:
        return ohlcv(df)
    except DataError as error:
        raise SetupLabError(f"These bars cannot be traded: {error}. Fix them first.") from None


def _one_at_a_time(matches: list[int], held: np.ndarray, first: int) -> list[int]:
    """Leave out a match whose bar comes before the exit bar of the trade already open."""
    taken: list[int] = []
    exit_bar = -1
    for match in matches:
        if match >= exit_bar:
            taken.append(match)
            exit_bar = match + int(held[match - first])
    return taken


@dataclass(frozen=True)
class SetupTrades:
    """Every usable bar as a trade, and which matches were traded. Amounts are in price."""

    positions: np.ndarray  # the usable bars; the arrays below hold one value for each
    entry: np.ndarray
    risk: np.ndarray
    net: np.ndarray  # the gain after costs
    ended: np.ndarray
    held: np.ndarray
    complete: list[int]  # the matches with all their bars
    taken: list[int]  # those traded, one at a time

    @property
    def own(self) -> np.ndarray:
        """Where the traded matches stand in the arrays."""
        first = self.positions[0] if len(self.positions) else 0
        return np.array(self.taken, dtype=np.int64) - first


def _recent(matches: list[int], made: SetupTrades, way: str) -> list[int]:
    """The matches too near the end for a whole trade.

    As trades, a match counts only when no trade is open on its bar, and it would be open itself on
    the bars after it, so at most one counts.
    """
    recent = matches[len(made.complete) :]
    if way != TRADES:
        return recent
    free_from = made.taken[-1] + int(made.held[made.own[-1]]) if made.taken else 0
    return [match for match in recent if match >= free_from][:1]


def setup_trades(
    df: pd.DataFrame, matches: list[int], exits: dict, first: int, pct: float
) -> SetupTrades:
    """The trades of `matches`, none before bar `first`, by the exits of `exit_settings`."""
    limit = exits["max_bars"]
    positions, _ = forward_returns(df, first, limit, pct)
    bars = tradable_bars(df)
    risk = risks(bars, positions, exits)
    gain, ended, held = outcomes(bars, positions, risk, exits)
    entry = bars.open[positions + 1]
    net = gain - entry * 2 * pct / 100
    complete = [p for p in matches if p < len(df) - limit]
    taken = _one_at_a_time(complete, held, first)
    return SetupTrades(positions, entry, risk, net, ended, held, complete, taken)


def _losing_run(results: np.ndarray) -> int:
    longest = run = 0
    for result in results:
        run = run + 1 if result < 0 else 0
        longest = max(longest, run)
    return longest


def _facts(data: dict) -> list[str]:
    row = data["trades"]
    facts = plain_facts(row, data["commission_pct"])
    if row["too_recent"]:
        word = "match" if row["too_recent"] == 1 else "matches"
        facts.append(f"{row['too_recent']} {word} too recent for a full trade")
    return facts + lookahead_facts(data["lookahead"])


def trade_setup(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    warmup: int = 0,
    direction: str = "long",
    stop_atr: float | None = 2.0,
    stop_pct: float | None = None,
    target_r: float | None = None,
    max_bars: int = 10,
    commission_pct: float | None = None,
    seed: int = 7,
) -> SetupLabResult:
    """Trade the bars where `rule` is True, one trade at a time, beside random dates.

    `df`, `rule` and `warmup` are those of `setup_lab`. The stop is `stop_atr` average true ranges
    from the entry, or `stop_pct` percent of the entry price when that is given. The target is
    `target_r` times that risk. Bar 1 is the entry bar; the trade ends at the close of `max_bars`.
    """
    if warmup < 0:
        raise SetupLabError("warmup must be 0 or more.")
    exits = exit_settings(direction, stop_atr, stop_pct, target_r, max_bars)
    limit = exits["max_bars"]
    first = warmup if exits["stop_atr"] is None else max(warmup, ATR_BARS)
    if len(df) <= first:
        # No bar was looked at, so there is no try to record.
        return SetupLabResult(
            text=too_few_bars(symbol, len(df), first, limit),
            data={"symbol": symbol, "match_bars": [], "trade_list": [], "run_id": 0},
        )
    data = read_matches(df, rule, symbol, warmup, first, commission_pct, seed)
    pct = data["commission_pct"]
    made = setup_trades(df, data["match_bars"], exits, first, pct)
    entry, risk, net, ended, held = made.entry, made.risk, made.net, made.ended, made.held
    complete, taken, own = made.complete, made.taken, made.own
    recent = _recent(data["match_bars"], made, data["counted"])
    ts = df["ts"].to_numpy(dtype=np.int64)
    seed_text = f"{symbol}|{limit}|{seed}"
    results = (made.positions, net / risk)
    row = horizon_figures(
        ts, [*taken, *recent], results, limit, seed_text, data["counted"], held[own]
    )
    del row["overlap"]  # one trade at a time, so none do
    row |= {
        "mean_pct": float((net / entry)[own].mean()) if taken else None,
        "losing_run": _losing_run(net[own]),
        "ended": {name: int((ended[own] == code).sum()) for code, name in enumerate(ENDS)},
        "mean_held": float(held[own].mean()) if taken else None,
    }
    data |= {"exits": exits, "trades": row, "dropped_open": len(complete) - len(taken)}
    side = -1 if exits["direction"] == "short" else 1
    data["trade_list"] = [
        {
            "bar": p,
            "entry": float(entry[i]),
            "stop": float(entry[i] - side * risk[i]),
            "r": float(net[i] / risk[i]),
            "ended": ENDS[ended[i]],
            "held": int(held[i]),
        }
        for p, i in zip(taken, own, strict=True)
    ]
    spans = [(int(ts[p + 1]), int(ts[p + held[p - first]])) for p in taken]
    data["notes"] += [*data_flags(df, spans)[1], *_facts(data)]
    if sentence := dividend_note(symbol, df) or contract_note(symbol, df):
        data["notes"].append(sentence)
    key = look_key(df, [symbol, data["match_bars"], exits, pct, warmup, seed])
    seen = cut_counts(data["lookahead"])
    again = record("setup_trade", data, 1, exits, key, source="setup_lab", lookahead=seen)
    return SetupLabResult(text=render_trade(data, again), data=data)
