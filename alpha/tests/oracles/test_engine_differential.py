"""Our engine gives the same numbers as theirs, run side by side in one process.

This order only puts our engine in the place of theirs. Each later order changes one thing, and
this file is the proof of what stayed the same. The expected values come from their engine, not
from a copy of its arithmetic. The conditions that keep the test true along the whole chain: an
explicit `commission_pct`, no same-bar trade, fills inside the bar, no trade of exactly zero
profit, data before 2024 and no gap in time.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.runner import PythonRunner


def daily_3y() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 1096  # 2020-01-01 .. 2022-12-31, one bar per UTC day, no gaps
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    open_ = np.r_[100.0, close[:-1]]
    high, low = np.maximum(open_, close) * 1.004, np.minimum(open_, close) * 0.996
    ts = 1577836800 + np.arange(n) * 86400
    return pd.DataFrame(
        {"ts": ts, "open": open_, "high": high, "low": low, "close": close, "volume": 1000.0}
    )


DIFF_SCRIPT = """
trades = []
for k, i in enumerate(range(5, len(df) - 12, 20)):
    j = i + 10
    t = {"entry_i": i, "exit_i": j, "dir": "long" if k % 3 else "short",
         "exit": float((df.high[j] + df.low[j]) / 2)}
    if k % 4 == 0:
        t["qty"] = 300.0
    trades.append(t)
"""
DIFF_OPTIONS = {
    "commission_pct": 0.1,
    "extended_stats": True,
    "from": "2020-01-01",
    "to": "2022-12-31",
}
NO_COMMISSION = {"commission_pct": 0, "from": "2020-01-01", "to": "2022-12-31"}


def same(ours, theirs, where: str = "value") -> None:
    """Numbers within 1e-12 relative, everything else exactly equal, key by key."""
    if isinstance(theirs, dict):
        assert isinstance(ours, dict), where
        assert list(ours) == list(theirs), f"{where}: keys differ"
        for key in theirs:
            same(ours[key], theirs[key], f"{where}.{key}")
    elif isinstance(theirs, list | tuple):
        assert len(ours) == len(theirs), f"{where}: length differs"
        for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            same(a, b, f"{where}[{i}]")
    elif isinstance(theirs, float) or (isinstance(theirs, int) and not isinstance(theirs, bool)):
        assert math.isclose(ours, theirs, rel_tol=1e-12, abs_tol=1e-9), (
            f"{where}: {ours} != {theirs}"
        )
    else:
        assert ours == theirs, f"{where}: {ours!r} != {theirs!r}"


def both(options: dict):
    theirs = PythonRunner().run(DIFF_SCRIPT, daily_3y(), "T", "1d", options=options)
    ours = AlphaEngine().run(DIFF_SCRIPT, daily_3y(), "T", "1d", options=options)
    return theirs, ours


def assert_same_run(theirs, ours) -> None:
    same({k: ours.stats[k] for k in theirs.stats}, theirs.stats, "stats")
    for name in ("final_equity", "net_profit", "initial_capital"):
        same(getattr(ours, name), getattr(theirs, name), name)
    same(ours.equity_curve, theirs.equity_curve, "equity_curve")
    same(
        [dataclasses.asdict(t) for t in ours.trades],
        [dataclasses.asdict(t) for t in theirs.trades],
        "trades",
    )


def test_the_script_has_wins_and_losses_and_no_zero_trade() -> None:
    theirs, _ = both(DIFF_OPTIONS)
    assert theirs.stats["losingTrades"] >= 1
    assert all(t.pnl != 0 for t in theirs.trades)


def test_every_statistic_equals_theirs_with_commission_and_extended_stats() -> None:
    theirs, ours = both(DIFF_OPTIONS)
    assert "extended" in theirs.stats
    same({k: ours.stats[k] for k in theirs.stats}, theirs.stats, "stats")


def test_final_equity_curve_and_trades_equal_theirs() -> None:
    theirs, ours = both(DIFF_OPTIONS)
    assert_same_run(theirs, ours)


def test_a_run_without_commission_equals_theirs() -> None:
    theirs, ours = both(NO_COMMISSION)
    assert_same_run(theirs, ours)
