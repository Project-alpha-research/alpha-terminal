"""Our backtest engine, put in the place of their `python` engine.

It owns the flow of `run` (a copy of their steps, because the later orders replace `_normalize`
and `_account` inside that flow and only a copy reaches them), takes the statistics from
`engine.stats` (bars per year measured from the run's own bars) and adds plain readings to
`stats`. The differential test (oracles/test_engine_differential.py) states what moved.
We still subclass their runner and reuse its parts, because a copy of its accounting would drift
from theirs at every upstream release.

One instance serves every request from the server's thread pool, so the engine keeps no per-run
state on `self`: per-call values live in `engine.state`, a context variable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd
from lse_terminal.backtest.contract import BacktestError, BacktestResult
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT, PythonRunner

from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION
from alpha_terminal.engine.split import split_reading
from alpha_terminal.engine.state import CallState, call, current, note
from alpha_terminal.engine.stats import bars_readings, honest_stats


@dataclass
class AlphaResult(BacktestResult):
    # Richer detail for the page. Their routes call to_json(), so it reaches the page; the
    # assistant's run_backtest tool prints only `stats`, so it does not crowd that answer.
    alpha: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {**super().to_json(), "alpha": self.alpha}


def _utc_minute(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M")


def _readings(state: CallState) -> dict:
    return {
        "alphaEngine": ENGINE_NAME,
        "alphaEngineVersion": ENGINE_VERSION,
        "alphaBarsFrom": _utc_minute(state.bars_from) if state.bars_from is not None else "",
        "alphaBarsTo": _utc_minute(state.bars_to) if state.bars_to is not None else "",
        "alphaBarCount": state.bar_count,
        "alphaNotes": "; ".join(state.notes),
        **state.split,
    }


class AlphaEngine(PythonRunner):
    name = "python"
    title = "Python (ALPHA honest)"
    language = "python"

    def _window(self, candles: pd.DataFrame, options: dict) -> pd.DataFrame:
        df = PythonRunner._window(candles, options)
        state = current()
        if len(df) and state.bar_count == 0:
            state.bars_from, state.bars_to = int(df["ts"].iloc[0]), int(df["ts"].iloc[-1])
            state.bar_count = len(df)
        return df

    def run(
        self,
        script: str,
        candles: pd.DataFrame,
        symbol: str,
        timeframe: str,
        options: dict | None = None,
        data_files: dict | None = None,
    ) -> AlphaResult:
        options = options or {}
        with call("run") as state:
            if candles is None or len(candles) == 0:
                raise BacktestError("no candles to backtest on")
            df = self._window(candles, options)
            if len(df) == 0:
                raise BacktestError("the from/to window leaves no candles")

            capital = float(options.get("capital", options.get("initial_capital", 100_000)))
            commission_pct = float(options.get("commission_pct", 0) or 0)
            # Per-run deadline: walk-forward bounds each fold, not the whole sweep.
            timeout = float(options.get("timeout") or _DEFAULT_TIMEOUT)
            raw, plots = self._execute(
                script, df, options.get("params") or {}, self._load_datasets(data_files), timeout
            )
            trades = self._normalize(raw, df)
            equity_curve, final_equity, in_market = self._account(
                trades, df, capital, commission_pct / 100.0
            )
            stats = honest_stats(
                trades,
                equity_curve,
                capital,
                final_equity,
                in_market,
                bool(options.get("extended_stats")),
            )
            # A walk-forward's folds are already a train window then a test window.
            if state.kind != "walkforward" and not state.split:
                state.split, sentences = split_reading(equity_curve, trades)
                for sentence in sentences:
                    note(sentence)
            return AlphaResult(
                engine=self.name,
                symbol=symbol,
                timeframe=timeframe,
                initial_capital=capital,
                final_equity=final_equity,
                net_profit=final_equity - capital,
                stats={**stats, **bars_readings(equity_curve), **_readings(state)},
                trades=trades,
                equity_curve=equity_curve,
                plots=plots,
            )

    def montecarlo(self, script: str, candles: pd.DataFrame, *args, **kwargs) -> dict:
        with call("montecarlo") as state:
            result = super().montecarlo(script, candles, *args, **kwargs)
            return {**result, **_readings(state)}

    def walkforward(self, script: str, candles: pd.DataFrame, *args, **kwargs) -> dict:
        with call("walkforward") as state:
            result = super().walkforward(script, candles, *args, **kwargs)
            return {**result, **_readings(state)}
