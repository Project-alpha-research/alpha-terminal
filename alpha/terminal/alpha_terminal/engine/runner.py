"""Our backtest engine, put in the place of their `python` engine.

This version changes no number. It runs their script runner as it is and adds plain readings to
`stats`, so the proof that nothing moved (oracles/test_engine_differential.py) stays simple and
each later order can change exactly one thing. We subclass their runner and reuse its parts,
because a copy of its accounting would drift from theirs at every upstream release.

One instance serves every request from the server's thread pool, so the engine keeps no per-run
state on `self`: per-run values are local variables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd
from lse_terminal.backtest.contract import BacktestResult
from lse_terminal.backtest.runner import PythonRunner

from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION


@dataclass
class AlphaResult(BacktestResult):
    # Richer detail for the page. Their routes call to_json(), so it reaches the page; the
    # assistant's run_backtest tool prints only `stats`, so it does not crowd that answer.
    alpha: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {**super().to_json(), "alpha": self.alpha}


def _utc_minute(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M")


class AlphaEngine(PythonRunner):
    name = "python"
    title = "Python (ALPHA honest)"
    language = "python"

    def run(
        self,
        script: str,
        candles: pd.DataFrame,
        symbol: str,
        timeframe: str,
        options: dict | None = None,
        data_files: dict | None = None,
    ) -> AlphaResult:
        theirs = super().run(script, candles, symbol, timeframe, options, data_files)
        curve = theirs.equity_curve
        readings = {
            "alphaEngine": ENGINE_NAME,
            "alphaEngineVersion": ENGINE_VERSION,
            "alphaBarsFrom": _utc_minute(curve[0][0]),
            "alphaBarsTo": _utc_minute(curve[-1][0]),
            "alphaBarCount": len(curve),
            "alphaNotes": "",
        }
        return AlphaResult(
            engine=theirs.engine,
            symbol=theirs.symbol,
            timeframe=theirs.timeframe,
            initial_capital=theirs.initial_capital,
            final_equity=theirs.final_equity,
            net_profit=theirs.net_profit,
            stats={**theirs.stats, **readings},
            trades=theirs.trades,
            equity_curve=curve,
            plots=theirs.plots,
        )
