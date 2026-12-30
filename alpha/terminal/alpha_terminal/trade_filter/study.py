"""Would a model have kept the better trades of a run or a rule? Read only on trades it never saw.

The model is a random forest and runs in the lab (`alpha_terminal.lab`), so the terminal never
loads it. This side gathers the trades, reads what was known on the bar before each entry, and
turns the kept trades into figures. Twenty more filters learn from the same trades with the
outcomes dealt out at random: what they show is what this method shows when there is nothing to
learn. The trades of a run are those its stored result holds, so its script is not run again.

The assistant uses it for a question like "Could a model have filtered out my losing trades?".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import group_contracts
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import by_kind, largest_faults
from alpha_terminal.engine.held import empty_line, held_trades
from alpha_terminal.engine.marks import of_markets
from alpha_terminal.engine.recorded import Reading, RecordedError, load_run, record_look
from alpha_terminal.engine.state import call
from alpha_terminal.lab import LabError, run_lab
from alpha_terminal.setup_lab.ahead import check_lookahead, cut_counts
from alpha_terminal.setup_lab.blocks import DAY_SECONDS, block_days, paired_range
from alpha_terminal.setup_lab.facts import lookahead_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.many import CHECKED_MARKETS, markets_of
from alpha_terminal.setup_lab.scan import EMPTY, MarketRead, library_look_key, read_library
from alpha_terminal.setup_lab.study import Rule, record
from alpha_terminal.setup_lab.trade import ATR_BARS, exit_settings, setup_trades
from alpha_terminal.trade_filter.report import render, rule_line, too_few
from alpha_terminal.trade_filter.table import FEATURES, features, past_folds, uniqueness

KIND = "trade_filter"
DEALS, SEED, THREADS = 20, 7, 4
SECONDS = 540  # the assistant's run_python stops at 600
LEAST = 20  # trades to learn from: with fewer, no tree of the forest can split
ASK = (
    "Give trade_filter either the number of a run or a rule: trade_filter(12) or "
    "trade_filter(rule=rule)."
)


@dataclass(frozen=True)
class Trades:
    """One value a trade in each array: the row before its entry, its times, its result."""

    x: np.ndarray
    entry_ts: np.ndarray
    exit_ts: np.ndarray
    pct: np.ndarray  # the result in percent, after costs

    @property
    def days(self) -> tuple[np.ndarray, np.ndarray]:
        """Entry and exit as whole days since 1970, so trades of all markets share one calendar."""
        return self.entry_ts // DAY_SECONDS, self.exit_ts // DAY_SECONDS

    @property
    def whole(self) -> np.ndarray:
        """Which trades have no hole in their row; only these are learned from and read."""
        return np.isfinite(self.x).all(axis=1)


def _trades(bars: pd.DataFrame, entered: np.ndarray, left: np.ndarray, pct: np.ndarray) -> Trades:
    """The trades of one market, from the bar numbers of their entries and exits."""
    # The bar before bar 0 does not exist; `reindex` leaves its row empty.
    x = features(bars.reset_index(drop=True)).reindex(entered - 1).to_numpy(dtype=np.float64)
    ts = bars["ts"].to_numpy(dtype=np.int64)
    return Trades(x, ts[entered], ts[left], np.asarray(pct, dtype=np.float64))


def _joined(parts: Sequence[Trades]) -> tuple[Trades, int]:
    """All trades in the order of their entry, and how many had a hole in their row."""
    if not parts:
        none = np.empty(0, dtype=np.int64)
        return Trades(np.empty((0, len(FEATURES))), none, none, np.empty(0)), 0
    x, entered, left, pct, whole = (
        np.concatenate([getattr(part, name) for part in parts])
        for name in ("x", "entry_ts", "exit_ts", "pct", "whole")
    )
    order = np.flatnonzero(whole)
    order = order[np.argsort(entered[order], kind="stable")]
    return Trades(x[order], entered[order], left[order], pct[order]), int((~whole).sum())


def _group(pct: np.ndarray) -> dict:
    return {
        "n": len(pct),
        "mean": float(pct.mean()) if len(pct) else None,
        "share_gain": float((pct > 0).mean()) if len(pct) else None,
        "sum": float(pct.sum()),
    }


def _difference(pct: np.ndarray, kept: np.ndarray) -> float | None:
    """The mean of the kept trades less the mean of all; None when none was kept."""
    return float(pct[kept].mean() - pct.mean()) if kept.any() else None


def _figures(trades: Trades, answer: dict, days: int) -> dict:
    """The kept trades beside all trades that were read, in percentage points."""
    read = np.isfinite(answer["kept"])
    pct, ts = trades.pct[read], trades.entry_ts[read]
    kept = answer["kept"][read] == 1
    dealt = [_difference(pct, one[read] == 1) for one in answer["kept_dealt"]]
    limits, blocks = paired_range(
        ts, pct, pct, kept, np.ones(len(pct), dtype=bool), days, f"trade_filter|{SEED}"
    )
    halves = {}
    middle = len(pct) // 2
    for name, half in (("earlier", slice(None, middle)), ("recent", slice(middle, None))):
        halves[name] = {"all": _group(pct[half]), "kept": _group(pct[half][kept[half]])}
    return {
        "all": _group(pct),
        "kept": _group(pct[kept]),
        "diff": _difference(pct, kept),
        "range": limits,
        "blocks": blocks,
        "block_days": days,
        "dealt": [value for value in dealt if value is not None],
        **halves,
    }


def _asked(trades: Trades, left_out: int, days: int) -> dict | str:
    """Ask the lab, or say in one sentence why there is too little to learn from."""
    first, last = trades.days
    folds = past_folds(first, last)
    learn = len(folds[0][0]) if folds else 0
    if learn < LEAST:
        return too_few(len(first), learn, LEAST, left_out)
    weight = uniqueness(first, last)
    question = {
        "x": trades.x,
        "gained": (trades.pct > 0).astype(np.int64),
        "weight": weight,
        "folds": [[a.tolist(), b.tolist()] for a, b in folds],
        "deals": DEALS,
        "seed": SEED,
        "threads": THREADS,
    }
    answer = run_lab(KIND, question, SECONDS)
    return {
        "trades": len(first),
        "left_out": left_out,
        "separate": float(weight.sum()),
        "use": dict(zip(FEATURES, (float(v) for v in answer["use"]), strict=True)),
        **_figures(trades, answer, days),
    }


def _of_run(run: int) -> Reading:
    rec = load_run(run)
    held, empty = held_trades(rec.result, rec.cost_pct / 100)
    ts = rec.bars["ts"].to_numpy(dtype=np.int64)
    entered, left = (
        np.searchsorted(ts, np.array([trade[name] for trade in held], dtype=np.int64))
        for name in ("entry_ts", "exit_ts")
    )
    trades, left_out = _joined([_trades(rec.bars, entered, left, [t["pnl_pct"] for t in held])])
    first, last = trades.days
    typical = math.ceil(np.median(last - first)) if len(first) else 0
    found = _asked(trades, left_out, block_days(max(1, typical)))
    if isinstance(found, str):
        return Reading(found, {})
    data = found | {
        "headline": [rec.headline()],
        "commission_pct": rec.cost_pct,
        "notes": [empty_line(empty)] if empty else [],
    }
    data["recorded"] = record_look(rec.row, KIND, {}, variants=1)
    return Reading(render(data), data)


def _of_rule(
    rule: Rule, group: str, warmup: int, exits: dict, commission_pct: float | None, seconds: float
) -> Reading:
    if warmup < 0:
        raise SetupLabError("warmup must be 0 or more.")
    group, held = markets_of(group)
    if not held:
        return Reading(EMPTY, {})
    with call(KIND) as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    first = warmup if exits["stop_atr"] is None else max(warmup, ATR_BARS)
    parts: list[Trades] = []
    most: list[MarketRead] = []
    faults: dict[str, dict] = {}
    said = {}
    traded: list[str] = []  # the markets with a trade that the model learned from or read

    def use(read: MarketRead) -> None:
        made = setup_trades(read.df, read.matches, exits, first, pct)
        at, own = np.array(made.taken, dtype=np.int64), made.own
        result = made.net[own] / made.entry[own] * 100
        trades = _trades(read.df, at + 1, at + made.held[own], result)
        parts.append(trades)
        said[read.symbol] = read.answers
        if trades.whole.any():
            traded.append(read.symbol)
        spans = zip(trades.entry_ts[trades.whole], trades.exit_ts[trades.whole], strict=True)
        faults[read.symbol] = largest_faults(read.df, spans)
        most[:] = sorted([*most, read], key=lambda r: -len(r.matches))[:CHECKED_MARKETS]

    data = read_library(held, lambda symbol: rule, first, use, seconds)
    key = library_look_key(KIND, [group, exits, warmup, pct], data.pop("looks"))
    trades, left_out = _joined(parts)
    found = _asked(trades, left_out, block_days(exits["max_bars"]))
    if isinstance(found, str):
        # A rule that cannot run also gives too few trades, and then its error is the answer.
        why = f" First error, on {data['first_error']}" if data["first_error"] else ""
        return Reading(found + why, {})
    data |= found | {
        "symbol": "library",
        "group": group,
        "exits": exits,
        "warmup": warmup,
        "seconds": seconds,
        "seed": SEED,
        "commission_pct": pct,
        "commission_from": source,
        "faults": by_kind(faults),
        "contracts": group_contracts(group, traded),
        "notes": list(state.notes),
        "lookahead": {
            r.symbol: check_lookahead(r.df, rule, r.mask, r.matches) for r in most if r.matches
        },
    }
    data["notes"] += [
        f"{symbol}: {fact}"
        for symbol, check in data["lookahead"].items()
        for fact in lookahead_facts(check)
    ]
    data["headline"] = rule_line(data)
    seen = cut_counts(*data["lookahead"].values())
    options = {"group": group, **exits}
    record(KIND, data, 1, options, key, lookahead=seen, answers=of_markets(said))
    if data["run_id"]:
        said = f"Recorded as run {data['run_id']}; it adds 1 try on the library."
        data["recorded"] = data["repeat"].counted(data["run_id"], said)
    else:
        data["recorded"] = data["notes"].pop(0)
    return Reading(render(data), data)


def trade_filter(
    run: int | None = None,
    *,
    rule: Rule | None = None,
    group: str = "all",
    warmup: int = 0,
    direction: str = "long",
    stop_atr: float | None = 2.0,
    stop_pct: float | None = None,
    target_r: float | None = None,
    max_bars: int = 10,
    commission_pct: float | None = None,
    seconds: float = 500,
) -> Reading:
    """What a second model would have kept of the trades of a run, or of a rule on the library.

    `print(trade_filter(12))` reads the recorded backtest 12. With `rule`, the trades are those of
    `trade_setup` on each market of `group`, a group of `setup_many`; the other settings are for a
    rule only. Reading the library stops after `seconds`. It needs the lab and, for `run_python`,
    a timeout of 600.
    """
    if (run is None) == (rule is None):
        return Reading(ASK, {})
    try:
        if rule is None:
            return _of_run(run)
        exits = exit_settings(direction, stop_atr, stop_pct, target_r, max_bars)
        return _of_rule(rule, group, warmup, exits, commission_pct, seconds)
    except (RecordedError, SetupLabError, LabError) as error:
        return Reading(str(error), {})
