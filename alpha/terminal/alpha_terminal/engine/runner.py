"""Our backtest engine, put in the place of their `python` engine.

It owns the flow of `run` (a copy of their steps, because our accounting replaces their
`_account` inside that flow and only a copy reaches it), takes the accounting from
`engine.accounting` (same-bar trades booked, leverage and fills reported, a flat cost by default),
the statistics from `engine.stats` (bars per year measured from the run's own bars) and adds plain
readings to `stats`, with holding the market and random dates from `engine.benchmarks`. The
differential test (oracles/test_engine_differential.py) states what moved.
The walk-forward is ours too (`engine.walkforward`): each variant runs once over the whole window.
So is the Monte Carlo (`engine.montecarlo`): it resamples percent returns in blocks and adds a
permutation test. We still subclass their runner and reuse its other parts (script execution and
trade reading), because a copy of them would drift from theirs at every upstream release.

Every outside call (`run`, `montecarlo`, `walkforward`) appends one row to the run ledger, with
the hash of each data frame it fed to the script. The outside call alone writes the row: the inner
runs of a walk-forward or Monte Carlo share its state and never write. A ledger that cannot be
written never withholds a result; the result says loudly that it was not recorded.

One instance serves every request from the server's thread pool, so the engine keeps no per-run
state on `self`: per-call values live in `engine.state`, a context variable.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError, BacktestResult, Trade
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT, PythonRunner

from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION, lookahead
from alpha_terminal.engine.accounting import Account, account, account_readings, check_fills
from alpha_terminal.engine.benchmarks import compare
from alpha_terminal.engine.best_price import BestPrice
from alpha_terminal.engine.clean import DROPS, prepare
from alpha_terminal.engine.costs import cost_note, cost_pct, cost_readings, detail_line
from alpha_terminal.engine.datastore import RecordedDatasets
from alpha_terminal.engine.montecarlo import monte_carlo, permutations_asked
from alpha_terminal.engine.moved_names import ScriptRunner
from alpha_terminal.engine.recording import record
from alpha_terminal.engine.run_lines import run_lines
from alpha_terminal.engine.run_store import result_payload
from alpha_terminal.engine.runs_table import refresh_in_background
from alpha_terminal.engine.settings_read import recording, settings_seen
from alpha_terminal.engine.split import split_reading
from alpha_terminal.engine.state import CallState, call, current, note
from alpha_terminal.engine.stats import bars_readings, honest_stats, measured_bars_per_year
from alpha_terminal.engine.stops import note_stops
from alpha_terminal.engine.walkforward import sweep
from alpha_terminal.text import minute


@dataclass
class AlphaResult(BacktestResult):
    # Richer detail for the page. Their routes call to_json(), so it reaches the page; the
    # assistant's run_backtest tool prints only `stats`, so it does not crowd that answer.
    alpha: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {**super().to_json(), "alpha": self.alpha}


def _readings(state: CallState) -> dict:
    bars_from = minute(state.bars_from) if state.bars_from is not None else ""
    bars_to = minute(state.bars_to) if state.bars_to is not None else ""
    readings = {
        "alphaEngine": ENGINE_NAME,
        "alphaEngineVersion": ENGINE_VERSION,
        "alphaBarsFrom": bars_from,
        "alphaBarsTo": bars_to,
        "alphaBarCount": state.bar_count,
        "alphaNotes": "; ".join(state.notes),
        **{f"alphaBarsDropped{suffix}": state.dropped.get(key, 0) for key, suffix, _ in DROPS},
        **state.split,
        **state.cost,
        **state.beside,
    }
    if state.data_source:
        readings["alphaDataSource"] = state.data_source
    if state.cost:
        readings["alphaDetail"] = detail_line(
            ENGINE_VERSION,
            bars_from,
            bars_to,
            state.bar_count,
            state.cost["alphaCostPct"],
            state.cost["alphaCostFrom"],
        )
    return readings


class AlphaEngine(ScriptRunner):
    name = "python"
    title = "Python (ALPHA honest)"
    language = "python"

    def _window(self, candles: pd.DataFrame, options: dict) -> pd.DataFrame:
        df = PythonRunner._window(candles, options)
        state = current()
        if len(df) and state.bar_count == 0:
            state.bars_from, state.bars_to = int(df["ts"].iloc[0]), int(df["ts"].iloc[-1])
            state.bar_count = len(df)
        if len(df) and state.fed_candles is None:
            # A copy: the script gets `df` itself and may change it, and the row must hash what
            # it was given.
            state.fed_candles = df.copy()
        return df

    def _normalize(self, raw: list, df: pd.DataFrame) -> list[Trade]:
        trades = super()._normalize(raw, df)
        note_stops(raw, trades, df)
        # `run` reads the count right after this call, in the same call state (never on `self`).
        current().fills_outside = check_fills(trades, df)
        return trades

    def _load_datasets(self, data_files: dict | None) -> RecordedDatasets:
        return RecordedDatasets(PythonRunner._load_datasets(data_files))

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

        def work(state: CallState) -> AlphaResult:
            result = self._run(state, script, candles, symbol, timeframe, options, data_files)
            if state.depth == 0:
                _single_variant(state)
            return result

        result = _outside("run", script, symbol, timeframe, options, work)
        # Only the outside run has its number, and only after its row was written or was not.
        if "alphaRunId" in result.stats:
            result.alpha["alphaRunLines"] = run_lines(result.stats)
        return result

    def _run(
        self,
        state: CallState,
        script: str,
        candles: pd.DataFrame,
        symbol: str,
        timeframe: str,
        options: dict,
        data_files: dict | None,
    ) -> AlphaResult:
        if state.depth == 0:
            candles = prepare(candles, symbol, script)
        if candles is None or len(candles) == 0:
            raise BacktestError("no candles to backtest on")
        df = self._window(candles, options)
        if len(df) == 0:
            raise BacktestError("the from/to window leaves no candles")

        capital = float(options.get("capital", options.get("initial_capital", 100_000)))
        pct, source = cost_pct(options)
        note(cost_note(pct, source))
        # Per-run deadline: walk-forward bounds each variant, not the whole sweep.
        timeout = float(options.get("timeout") or _DEFAULT_TIMEOUT)
        params, datasets = options.get("params") or {}, self._load_datasets(data_files)
        started = time.monotonic()
        raw, plots = self._execute(script, df, params, datasets, timeout)
        took = state.script_seconds = time.monotonic() - started
        trades = self._normalize(raw, df)
        state.fills_flagged = state.fills_flagged or state.fills_outside > 0
        # Before `account`: it overwrites qty, pnl and pnl_pct on these same Trade objects.
        looked = lookahead.read(self, state, (script, df, params, datasets, timeout), trades, took)
        acct = account(trades, df, capital, pct / 100.0)
        equity_curve, final_equity = acct.equity_curve, acct.final_equity
        stats = honest_stats(
            trades,
            equity_curve,
            capital,
            final_equity,
            acct.bars_in_market,
            bool(options.get("extended_stats")),
        )
        stats.update(account_readings(acct, state.fills_outside))
        readings = cost_readings(pct, source, acct.cost_total)
        # Monte Carlo and walk-forward report the cost of their first run at their top level; the
        # total of a walk-forward is then set from its best variant (`walkforward.sweep`).
        state.cost = state.cost or readings
        # A walk-forward's folds are already a train window then a test window.
        if state.kind != "walkforward" and not state.split:
            state.split, sentences = split_reading(equity_curve, trades, capital)
            for sentence in sentences:
                note(sentence)
        seed_text = f"{script}\0{symbol}|{timeframe}\0{df['ts'].iloc[0]}-{df['ts'].iloc[-1]}"
        _beside(state, trades, df, acct, capital, pct / 100.0, seed_text)
        if state.stored_result is None:
            stamps = [t for t, _ in equity_curve]
            state.stored_result = result_payload(
                stamps,
                [e for _, e in equity_curve],
                trades,
                capital,
                measured_bars_per_year(np.array(stamps, dtype="float64")),
            )
        return AlphaResult(
            engine=self.name,
            symbol=symbol,
            timeframe=timeframe,
            initial_capital=capital,
            final_equity=final_equity,
            net_profit=final_equity - capital,
            stats={
                **stats,
                **bars_readings(equity_curve),
                **_readings(state),
                **readings,
                **looked,
            },
            trades=trades,
            equity_curve=equity_curve,
            plots=plots,
        )

    def montecarlo(
        self,
        script: str,
        candles: pd.DataFrame,
        runs: int = 1000,
        seed: int = 42,
        options: dict | None = None,
        data_files: dict | None = None,
    ) -> dict:
        def work(state: CallState) -> dict:
            started = time.monotonic()
            cleaned = prepare(candles, symbol, script)
            state.runs_after = permutations_asked(options or {})
            state.check_inner = True
            try:
                base = self.run(script, cleaned, symbol, timeframe, options, data_files)
            finally:
                state.check_inner = False
            _single_variant(state)
            state.seconds_used = time.monotonic() - started
            answer = monte_carlo(self, script, base, runs, seed, options or {}, data_files)
            return {**answer, **lookahead.found_in(base.stats), **_readings(state)}

        symbol, timeframe = _carried_market(options)
        row_options = {**(options or {}), "runs": runs, "seed": seed}
        return _outside("montecarlo", script, symbol, timeframe, row_options, work)

    def walkforward(
        self,
        script: str,
        candles: pd.DataFrame,
        params: dict[str, str],
        folds: int = 4,
        train: float = 0.7,
        metric: str = "netProfit",
        options: dict | None = None,
        data_files: dict | None = None,
    ) -> dict:
        def work(state: CallState) -> dict:
            started = time.monotonic()
            cleaned = prepare(candles, symbol, script)
            if cleaned is None or len(cleaned) == 0:
                raise BacktestError("no candles to backtest on")
            df = self._window(cleaned, options or {})
            if len(df) == 0:
                raise BacktestError("the from/to window leaves no candles")
            # The window is cut once, here; folds are built inside it.
            inner = {k: v for k, v in (options or {}).items() if k not in ("from", "to")}

            # The seconds of each run, and its fills at the best price of their bar, in grid order.
            spent: list[float] = []
            fills: list[BestPrice | None] = []

            def one(combo: dict, text: str = script) -> AlphaResult:
                began = time.monotonic()
                try:
                    # A copy each time: a script may change the frame it is given.
                    return self.run(
                        text,
                        df.copy(),
                        symbol="",
                        timeframe="",
                        options={**inner, "params": combo},
                        data_files=data_files,
                    )
                finally:
                    spent.append(time.monotonic() - began)
                    fills.append(state.best_price)

            def settings_of(combo: dict) -> dict | None:
                with settings_seen() as seen:
                    try:
                        one(combo, recording(script))
                    except BacktestError:
                        return None
                return seen

            result = sweep(one, settings_of, df, params, folds, train, metric)
            state.seconds_used = time.monotonic() - started
            looked = lookahead.read_best(state, one, result, spent, fills)
            return {**result, **looked, **_readings(state)}

        symbol, timeframe = _carried_market(options)
        row_options = {
            **(options or {}),
            "params": params,
            "folds": folds,
            "train": train,
            "metric": metric,
        }
        return _outside("walkforward", script, symbol, timeframe, row_options, work)


def _beside(
    state: CallState,
    trades: list[Trade],
    df: pd.DataFrame,
    acct: Account,
    capital: float,
    side_rate: float,
    seed_text: str,
) -> None:
    """Holding and random dates for an outside run and for the base run of a Monte Carlo, which is
    the plain backtest of its script; an inner run of a walk-forward has neither."""
    if state.depth and state.kind != "montecarlo":
        return
    state.beside, sentences = compare(trades, df, acct, capital, side_rate, seed_text)
    for sentence in sentences:
        note(sentence)


_SOURCE_CHARS = 200


def _carried_market(options: Mapping | None) -> tuple[str, str]:
    """The market the launcher put in `options`: their contract gives a sweep no symbol."""
    found = options or {}
    symbol, timeframe = found.get("alpha_symbol"), found.get("alpha_timeframe")
    return (
        symbol if isinstance(symbol, str) else "",
        timeframe if isinstance(timeframe, str) else "",
    )


def _single_variant(state: CallState) -> None:
    state.variants = 1
    shown = state.per_bar_sharpe
    state.variant_sharpes = [] if shown is None else [shown]


def _outside[T](
    kind: str,
    script: str,
    symbol: str,
    timeframe: str,
    options: Mapping,
    work: Callable[[CallState], T],
) -> T:
    """Run `work` in the call's state; the outside call alone writes the ledger row."""
    with call(kind) as state:
        if state.depth:
            return work(state)
        source = options.get("alpha_data_source")
        if isinstance(source, str) and source:
            state.data_source = source[:_SOURCE_CHARS]
            note(f"Data: {state.data_source}.")
        try:
            answer = work(state)
        except BacktestError as error:
            record(
                state,
                kind=kind,
                script=script,
                symbol=symbol,
                timeframe=timeframe,
                options=options,
                answer=None,
                error=error,
            )
            refresh_in_background()
            raise
        record(
            state,
            kind=kind,
            script=script,
            symbol=symbol,
            timeframe=timeframe,
            options=options,
            answer=answer,
            error=None,
        )
        refresh_in_background()
        return answer
