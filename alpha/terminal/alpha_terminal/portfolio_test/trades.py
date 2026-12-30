"""The trades one script makes on each market, and the share of the account each one gets.

The script runs once a market, by the same code as a single backtest (`ScriptRunner._execute` and
`_normalize`), so a script that works there works here and names the same bars. Its own sizes are
left out: one market's script cannot know what the other markets hold.

Every market is run once before any is checked for look-ahead, so a slow script gives up checks
before it gives up markets. What the script does on one market never ends the test: that market
stays in cash and is named.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError, Trade

from alpha_terminal.engine import lookahead
from alpha_terminal.engine.accounting import FILL_TOLERANCE, check_fills
from alpha_terminal.engine.best_price import BestPrice, count
from alpha_terminal.engine.moved_names import ScriptRunner
from alpha_terminal.engine.script_errors import FAILURES
from alpha_terminal.engine.state import call
from alpha_terminal.research.bars_store import ResearchPanel

CUTS = 40  # look-ahead cut points over all the markets, at least 2 and at most 8 on each
CHECK_SECONDS = 120.0
SCRIPT_SECONDS = 30.0
# Shares of the caller's seconds by which the first runs, and then the checks, have ended.
RUN_PART, CHECK_PART = 0.6, 0.75
RISK_BARS = 60
RISK_MIN_BARS = 20
ERROR_LETTERS = 200
COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass
class Run:
    """One market's first run: the bars it was given, the frame it left, the trades it made."""

    number: int
    symbol: str
    bars: pd.DataFrame
    fed: pd.DataFrame
    made: list[Trade]
    took: float = 0.0  # seconds


@dataclass
class Found:
    """What the script gave over all the markets."""

    trades: list[dict] = field(default_factory=list)  # in the shape the lab program reads
    errors: dict[str, str] = field(default_factory=dict)
    not_reached: tuple[str, ...] = ()  # markets the time did not reach
    fills_outside: int = 0
    own_sizes: int = 0
    checked: int = 0  # look-ahead cut points
    check_errors: int = 0  # reruns that stopped with an error, which is no evidence either way
    flagged: list[str] = field(default_factory=list)  # markets whose trades moved
    unchecked: int = 0  # markets the time for checks did not reach
    best_price: BestPrice = field(default_factory=BestPrice)  # over all the markets

    @property
    def suspected(self) -> bool:
        return bool(self.flagged or self.best_price.sentences)


def market_bars(panel: ResearchPanel, symbol: str) -> pd.DataFrame:
    """One market's own bars in the shape of the engine's `df`."""
    wide = {name: getattr(panel, name)[symbol] for name in COLUMNS}
    held = wide["close"].notna()
    frame = pd.DataFrame({name: column[held] for name, column in wide.items()})
    stamps = frame.index.as_unit("s").asi8
    frame = frame.reset_index(drop=True)
    frame.insert(0, "ts", stamps)
    return frame


def _plain(error: BaseException) -> str:
    """The error as one short sentence, without the full stop."""
    if isinstance(error, SystemExit):
        return "the script ended itself with sys.exit"
    text = " ".join(str(error).split())
    if not isinstance(error, BacktestError):
        text = f"one of its trades cannot be read ({text})"
    cut = text[:ERROR_LETTERS].rstrip(".")
    return cut + (" (cut short)" if len(text) > ERROR_LETTERS else "")


def _first_run(found: Found, script: str, params: Mapping, run: Run, seconds: float) -> Run:
    runner = ScriptRunner()
    start = time.monotonic()
    raw, _ = runner._execute(script, run.fed, dict(params), {}, seconds)
    run.took = time.monotonic() - start
    run.made = runner._normalize(raw, run.fed)
    if not {ts for t in run.made for ts in (t.entry_ts, t.exit_ts)} <= set(run.bars["ts"]):
        raise BacktestError("the script changed the times of the bars")
    # A state of its own: the sentence names no market, so only the count is kept.
    with call("portfolio_test"):
        found.fills_outside += check_fills(run.made, run.fed)
    found.best_price += count(run.made, run.fed)
    return run


def _check(found: Found, script: str, params: Mapping, runs: list[Run], until: float) -> None:
    """Look for look-ahead on each market while there is time."""
    cuts = min(lookahead.DEFAULT_CHECKS, max(2, CUTS // max(1, len(runs))))
    for run in runs:
        # The script runs of one check together stay inside the time.
        each = min(SCRIPT_SECONDS, (until - time.monotonic()) / lookahead.most_reruns(cuts))
        if run.took > each or each <= 0:
            found.unchecked += 1
            continue
        looked = lookahead.check(
            ScriptRunner(), script, run.bars, dict(params), {}, each, run.made, cuts, run.fed
        )
        found.checked += looked.checked
        found.check_errors += looked.errors
        if looked.flags:
            found.flagged.append(run.symbol)


def _inside(price: float, opened: float) -> bool:
    return bool(abs(price - opened) > FILL_TOLERANCE * abs(opened))


def _as_orders(run: Run, row_of: Mapping[int, int]) -> list[dict]:
    opened = run.fed["open"].to_numpy(dtype=float)
    return [
        {
            "market": run.number,
            "entry_day": row_of[t.entry_ts],
            "exit_day": row_of[t.exit_ts],
            "long": t.direction == "long",
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "entry_inside": _inside(t.entry_price, opened[t._entry_i]),
            "exit_inside": _inside(t.exit_price, opened[t._exit_i]),
            "bars_held": t.bars_held,
        }
        for t in run.made
    ]


def _first_markets(panel: ResearchPanel, count: int) -> ResearchPanel:
    """The panel of its first `count` markets, on the days those markets have."""
    kept = [m.symbol for m in panel.markets[:count]]
    days = panel.close[kept].notna().any(axis=1)
    frames = {name: getattr(panel, name).loc[days, kept] for name in COLUMNS}
    return replace(panel, **frames, markets=panel.markets[:count])


def find_trades(
    script: str, panel: ResearchPanel, params: Mapping, seconds: float = 540.0
) -> tuple[Found, ResearchPanel]:
    """Every market's trades, in time order and then by symbol, and the panel they belong to.

    The panel is the one that was given, less the markets the time did not reach: they are left
    out of the account and of the holding beside it alike.
    """
    found, runs, start = Found(), [], time.monotonic()
    until = start + RUN_PART * seconds
    reached = 0
    for number, market in enumerate(panel.markets):
        left = until - time.monotonic()
        if left <= 0 and number:
            break
        bars = market_bars(panel, market.symbol)
        # A copy, because the script may change the frame it is given.
        run = Run(number, market.symbol, bars, bars.copy(), [])
        limit = min(SCRIPT_SECONDS, max(left, 1.0))
        try:
            runs.append(_first_run(found, script, params, run, limit))
        except FAILURES as error:
            if number and time.monotonic() >= until:
                break  # stopped by the test's own time, so nothing is known of this market
            found.errors[market.symbol] = _plain(error)
        reached = number + 1
    if reached < len(panel.markets):
        found.not_reached = tuple(m.symbol for m in panel.markets[reached:])
        panel = _first_markets(panel, reached)
    checks_end = min(time.monotonic() + CHECK_SECONDS, start + CHECK_PART * seconds)
    _check(found, script, params, runs, checks_end)
    row_of = {int(ts): i for i, ts in enumerate(panel.close.index.as_unit("s").asi8)}
    for run in runs:
        found.own_sizes += sum(not math.isnan(t.qty) for t in run.made)
        found.trades += _as_orders(run, row_of)
    found.trades.sort(key=lambda t: (t["entry_day"], t["exit_day"], t["market"]))
    return found, panel


def days_with_both(trades: list[dict]) -> int:
    """Days when an exit and a new entry both fill inside the bar: their order is unknown."""
    exits = {t["exit_day"] for t in trades if t["exit_inside"] and t["entry_day"] < t["exit_day"]}
    return len(exits & {t["entry_day"] for t in trades if t["entry_inside"]})


def risk_shares(close: pd.DataFrame) -> pd.DataFrame:
    """Each market's share on each day when all carry the same risk; the shares add up to 1.

    Risk is the spread of the last `RISK_BARS` daily returns up to and with that day's close. A
    market that swings half as much gets twice the money.
    """
    spreads = {}
    for symbol, column in close.items():
        own = column.dropna()
        spreads[symbol] = own.pct_change().rolling(RISK_BARS, min_periods=RISK_MIN_BARS).std()
    spread = pd.DataFrame(spreads).reindex(close.index).ffill()
    calm = 1 / spread.where(spread > 0)
    return calm.div(calm.sum(axis=1), axis=0)


def add_shares(trades: list[dict], close: pd.DataFrame, size: str) -> int:
    """Put `share` on each trade; the count of trades whose risk was not known yet."""
    equal, unknown = 1 / close.shape[1], 0
    shares = risk_shares(close).to_numpy() if size == "risk" else None
    for trade in trades:
        trade["share"] = equal
        if shares is None:
            continue
        # The row before the entry day: what was known when the order was decided.
        before = trade["entry_day"] - 1
        share = shares[before, trade["market"]] if before >= 0 else math.nan
        if np.isfinite(share):
            trade["share"] = float(share)
        else:
            unknown += 1
    return unknown
