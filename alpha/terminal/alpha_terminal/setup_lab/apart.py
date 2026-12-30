"""Which parts of a rule do any work? One part removed at a time, on the same bars and costs.

A rule with five conditions looks precise, and often one of them does all the work. So every version
of the rule reads the same outcomes, worked out once for each bar, and its difference from the full
rule draws the same calendar blocks for both sides, so what both share cancels out. Every bar where
a rule is True counts, and not only separate matches: without one condition a rule can stay True for
weeks, and joining those bars would compare other entries. The program names no part to remove.

Example prompt: "Which parts of this rule do any work?"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note, dividend_note
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.marks import of_markets, rule_answers
from alpha_terminal.setup_lab.apart_report import (
    CONDITION,
    DEFAULT_RISK,
    LONGER,
    TIME_LIMIT,
    count_bars,
    render_apart,
)
from alpha_terminal.setup_lab.blocks import block_days, paired_range
from alpha_terminal.setup_lab.conditions import Conditions, evaluate
from alpha_terminal.setup_lab.confirm import suspicions
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.many import ROUNDING
from alpha_terminal.setup_lab.study import (
    SetupLabResult,
    forward_returns,
    look_key,
    part,
    read_market,
    record,
    split_parts,
)
from alpha_terminal.setup_lab.trade import (
    ATR_BARS,
    STOP,
    TARGET,
    TIME,
    exit_settings,
    outcomes,
    risks,
    tradable_bars,
)

KIND = "take_apart"
FULL = "the full rule"
ENDED_BY = {"stop": STOP, "target": TARGET, TIME_LIMIT: TIME}
DEFAULT_BARS = 10


@dataclass(frozen=True)
class _Outcomes:
    """What each bar returned, by the full rule's exits and with one exit changed."""

    positions: np.ndarray
    full: np.ndarray
    without: dict[str, np.ndarray]  # by the exit that is changed
    ended: np.ndarray | None  # how each trade of the full rule ended; None without exits
    held: np.ndarray


def _exits(
    stop_atr: float | None, target_r: float | None, max_bars: int | None
) -> tuple[dict | None, bool]:
    """The settings of `trade_setup` (None: leave after the horizon), and whether a stop is used."""
    if stop_atr is None and target_r is None:
        if max_bars is not None:
            raise SetupLabError(
                "max_bars goes with stop_atr or target_r. To leave after a fixed number of bars, "
                "send horizon."
            )
        return None, False
    risk = DEFAULT_RISK if stop_atr is None else stop_atr
    limit = DEFAULT_BARS if max_bars is None else max_bars
    return exit_settings("long", risk, None, target_r, limit), stop_atr is not None


def _hold(df: pd.DataFrame, first: int, horizon: int, pct: float) -> _Outcomes:
    positions, returns = forward_returns(df, first, horizon, pct)
    return _Outcomes(positions, returns, {}, None, np.full(len(positions), horizon))


def _trade(df: pd.DataFrame, first: int, exits: dict, use_stop: bool, pct: float) -> _Outcomes:
    longest = exits["max_bars"] * LONGER
    positions, _ = forward_returns(df, first, longest, pct)
    bars = tradable_bars(df)
    instead = "Leave out stop_atr and target_r, or start later with a larger warmup."
    risk = risks(bars, positions, exits, instead)
    entry = bars.open[positions + 1]

    def left(use_stop: bool = use_stop, **change) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gain, ended, held = outcomes(bars, positions, risk, exits | change, use_stop=use_stop)
        return gain / entry - 2 * pct / 100, ended, held

    full, ended, held = left()
    without = {}
    if use_stop:
        without["stop"] = left(use_stop=False)[0]
    if exits["target_r"] is not None:
        without["target"] = left(target_r=None)[0]
    without[TIME_LIMIT] = left(max_bars=longest)[0]
    return _Outcomes(positions, full, without, ended, held)


def _exact(value: float) -> float:
    """A difference of only rounding is 0."""
    return 0.0 if abs(value) < ROUNDING else value


def _versions(
    names: list[str], met: np.ndarray, found: _Outcomes, ts: np.ndarray, days: int, seed: int
) -> list[dict]:
    """The full rule and the rule without each part, in the order of the rule.

    `met` holds the answer of each condition on the bars of `found`.
    """
    positions, full = found.positions, found.full
    missing = (~met).sum(axis=1)
    every = missing == 0

    def figures(name: str, kind: str, values: np.ndarray, mask: np.ndarray) -> dict:
        own = values[mask]
        row = {"part": name, "kind": kind} | part(own) | split_parts(ts, positions[mask], own)
        if kind == FULL:
            return row
        limits, blocks = paired_range(
            ts[positions], full, values, every, mask, days, f"apart|{name}|{seed}"
        )
        return row | {
            "diff": _exact(float(full[every].mean() - own.mean())),
            "range": None if limits is None else (_exact(limits[0]), _exact(limits[1])),
            "blocks": blocks,
        }

    rows = [figures(FULL, FULL, full, every)]
    for column, name in enumerate(names):
        thrown = (missing == 1) & ~met[:, column]
        row = figures(name, CONDITION, full, every | thrown)
        rows.append(row | {"thrown": part(full[thrown])})
    for name, values in found.without.items():
        ended = every & (found.ended == ENDED_BY[name])
        row = figures(name, name, values, every)
        without = part(values[ended])["mean"]
        rows.append(row | {"ended": part(full[ended]) | {"mean_without": without}})
    return rows


def _bar_rows(names: list[str], met: np.ndarray, found: _Outcomes) -> list[dict]:
    """Each bar that a version uses, with the one condition it missed and what it returned."""
    missing = (~met).sum(axis=1)
    return [
        {
            "bar": int(found.positions[i]),
            "missed": names[int(np.argmin(met[i]))] if missing[i] else None,
            "outcome": float(found.full[i]),
            "without": {name: float(values[i]) for name, values in found.without.items()},
        }
        for i in np.flatnonzero(missing <= 1)
    ]


def take_apart(
    conditions: Conditions,
    df: pd.DataFrame,
    *,
    symbol: str,
    warmup: int = 0,
    horizon: int = 5,
    stop_atr: float | None = None,
    target_r: float | None = None,
    max_bars: int | None = None,
    commission_pct: float | None = None,
    seed: int = 7,
) -> SetupLabResult:
    """The rule of all `conditions` beside the same rule without each of its parts in turn.

    For the question "Which parts of this rule do any work?". `conditions`, `df` and `warmup` are
    those of `confirm_setup`. A trade leaves after `horizon` bars, or, when `stop_atr` or `target_r`
    is given, at that stop or target or after `max_bars` bars (10 unless given).
    """
    if warmup < 0 or horizon < 1:
        raise SetupLabError("warmup must be 0 or more and horizon 1 or more.")
    exits, use_stop = _exits(stop_atr, target_r, max_bars)
    names, table = list(conditions), evaluate(conditions, df)
    first = max(warmup, ATR_BARS) if exits else warmup
    longest = exits["max_bars"] * LONGER if exits else horizon
    every = np.flatnonzero(table.all(axis=1).to_numpy())
    matched = every[every >= first]
    recent = int((matched >= len(df) - longest).sum())
    if len(matched) == recent:
        # No outcome was looked at, so there is no try to record.
        text = (
            f"No bar of {symbol} from bar {first} on met the rule and has {count_bars(longest)} "
            "after it, as the longest version needs, so there is nothing to take apart."
        )
        return SetupLabResult(text=text, data={"symbol": symbol, "versions": [], "bars": []})

    data = read_market(df, symbol, warmup, commission_pct, seed)
    pct = data["commission_pct"]
    found = _trade(df, first, exits, use_stop, pct) if exits else _hold(df, first, horizon, pct)
    ts = df["ts"].to_numpy(dtype=np.int64)
    met = table.to_numpy()[found.positions]
    settings = {
        "conditions": names,
        "exits": exits
        and {
            "stop_atr": exits["stop_atr"] if use_stop else None,
            "target_r": exits["target_r"],
            "max_bars": exits["max_bars"],
        },
        "horizon": None if exits else horizon,  # with exits the horizon is not used
    }
    days = block_days(longest)
    suspected, seen = suspicions(conditions, df, table, warmup)
    data |= settings | {
        "first": first,
        "longest": longest,
        "block_days": days,
        "too_recent": recent,
        "versions": _versions(names, met, found, ts, days, seed),
        "bars": _bar_rows(names, met, found),
        "lookahead": suspected,
    }
    own = met.all(axis=1)
    entered, held = found.positions[own], found.held[own]
    spans = zip(ts[entered + 1].tolist(), ts[entered + held].tolist(), strict=True)
    data["notes"] += data_flags(df, list(spans))[1]
    if note := dividend_note(symbol, df) or contract_note(symbol, df):
        data["notes"].append(note)
    answers = [np.flatnonzero(table[name]).tolist() for name in names]
    asked = [warmup, settings["exits"], settings["horizon"], pct, seed]
    key = look_key(df, [KIND, symbol, answers, *asked])
    true = {
        name: [bar for bar in bars if bar >= first]
        for name, bars in zip(names, answers, strict=True)
    }
    said = of_markets({symbol: rule_answers(ts, true, matched)})
    record(KIND, data, len(data["versions"]), settings, key, lookahead=seen, answers=said)
    return SetupLabResult(text=render_apart(data), data=data)
