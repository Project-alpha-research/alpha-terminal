"""Monte Carlo that resamples percent returns in blocks and asks whether the script has an edge.

Their Monte Carlo redraws the closed trades' dollar results with replacement. A compounding account
does not mix in dollars (a trade made with twice the equity counts twice), and a reshuffle of the
same trades cannot say whether there is an edge at all: every path has the same mean.

Here the per-bar percent returns of the base run's equity are redrawn with the stationary
bootstrap (blocks of random length, so streaks and volatility clusters survive) and compounded from
the starting capital. The permutation test reruns the script on copies of the bars whose order is
shuffled (each bar's gap and shape are kept) and ranks the real Sharpe among them. Its null
hypothesis: the order of the bars carries nothing the script can use. A low p-value says the real
order mattered to this script; it does not say the edge survives costs, other markets or the future.

Paths are drawn and compounded in chunks, because their route accepts up to 100,000 runs and a
thousand runs of 50,000 hourly returns would need several gigabytes in one array. Everything here
is a reading: a rerun that fails scores 0.0 and is counted, a seed of any sign is taken, and an
input that cannot be read is skipped with a plain sentence.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from lse_terminal.backtest import research
from lse_terminal.backtest.contract import BacktestError, BacktestResult
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT, PythonRunner

from alpha_core import DataError
from alpha_terminal.engine.accounting import account
from alpha_terminal.engine.state import current, note
from alpha_terminal.engine.walkforward import returns_of, sharpe
from alpha_validation.bar_permutation import OHLC
from alpha_validation.bootstrap import stationary_bootstrap_indices
from alpha_validation.mcpt import permutation_test

DEFAULT_PERMUTATIONS = 100
MAX_PERMUTATIONS = 1000
RUIN_DRAWDOWN = 0.5
CHUNK_CELLS = 2_000_000  # paths × bars held in memory at once
RESAMPLED = "per-bar percent returns, stationary blocks"
NOT_COMPUTED = "not computed: fewer than three bars of equity"
NOT_COMPUTED_NOTE = (
    "Monte Carlo paths not computed: the run has fewer than three bars of equity to resample."
)


def stream_seed(seed: int) -> int:
    """Their engine takes any integer as a seed; numpy's generators take only non-negative ones."""
    return int(seed) & 0xFFFFFFFFFFFFFFFF


def mean_block(n: int) -> float:
    """The textbook growth rate of the block length; at least one bar."""
    return max(1.0, n ** (1 / 3))


def _paths_summary(finals: np.ndarray, drawdowns: np.ndarray, capital: float) -> dict:
    return {
        "finalEquity": research.percentiles(finals.tolist()),
        "maxDrawdownPct": research.percentiles((drawdowns * 100.0).tolist()),
        "probLoss": float(np.mean(finals < capital)),
        "riskOfRuin": float(np.mean(drawdowns >= RUIN_DRAWDOWN)),
    }


def _chunk(returns: np.ndarray, capital: float, size: int, rng: np.random.Generator) -> tuple:
    idx = stationary_bootstrap_indices(
        len(returns), mean_block=mean_block(len(returns)), n_resamples=size, rng=rng
    )
    paths = capital * np.cumprod(1 + returns[idx], axis=1)
    peak = np.maximum(np.maximum.accumulate(paths, axis=1), capital)  # the start counts
    return paths[:, -1], ((peak - paths) / peak).max(axis=1)


def bootstrap_paths(returns: np.ndarray, capital: float, runs: int, seed: int) -> dict:
    """Final equity, drawdown and loss shares of `runs` paths of block-resampled returns."""
    runs, n = int(runs), len(returns)
    if runs < 1:
        raise BacktestError("montecarlo: runs must be >= 1")
    readings = {
        "alphaResampled": RESAMPLED,
        "alphaMeanBlock": mean_block(n),
        "alphaBarsPerPath": n,
        "alphaRuinDrawdownPct": RUIN_DRAWDOWN * 100.0,
    }
    if n < 2:
        flat = np.full(runs, float(capital))
        return {
            **_paths_summary(flat, np.zeros(runs), capital),
            **readings,
            "alphaResampled": NOT_COMPUTED,
        }
    rng = np.random.default_rng(stream_seed(seed))
    size = max(1, CHUNK_CELLS // n)
    finals, drawdowns = [], []
    try:
        for start in range(0, runs, size):
            final, drawdown = _chunk(returns, capital, min(size, runs - start), rng)
            finals.append(final)
            drawdowns.append(drawdown)
    except DataError as error:
        raise BacktestError(f"montecarlo: {error}") from None
    return {
        **_paths_summary(np.concatenate(finals), np.concatenate(drawdowns), capital),
        **readings,
    }


def permutations_asked(options: Mapping) -> int:
    """The `permutations` option in 0 to 1000; a value that is not a whole number is not refused."""
    value = options.get("permutations")
    if value is None:
        return DEFAULT_PERMUTATIONS
    try:
        whole = None if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        whole = None
    if whole is None or not math.isfinite(whole) or not whole.is_integer():
        note(
            f"The option permutations was {value!r}, not a whole number, "
            f"so the default {DEFAULT_PERMUTATIONS} was used."
        )
        return DEFAULT_PERMUTATIONS
    asked = int(whole)
    clamped = min(max(asked, 0), MAX_PERMUTATIONS)
    if clamped != asked:
        note(
            f"The option permutations was {asked}, outside 0 to {MAX_PERMUTATIONS}, "
            f"so {clamped} was used."
        )
    return clamped


def permutation_p(
    runner: PythonRunner,
    script: str,
    df: pd.DataFrame,
    params: dict,
    data_files: dict | None,
    timeout: float,
    n_perms: int,
    seed: int,
    *,
    capital: float = 100_000.0,
) -> tuple[float, float, int, int]:
    """`(p_value, observed Sharpe, permutations run, reruns that failed)`.

    The cost rate is the base run's, read from the call state; `capital` only matters to a script
    that sizes its own trades. Each rerun reads the side datasets afresh: their map hands out one
    cached frame, so a script that edits it in place would pass its edit to every later rerun.
    """
    base_sharpe = sharpe(current().returns)
    if n_perms == 0:
        return 1.0, base_sharpe, 0, 0
    rate = float(current().cost.get("alphaCostPct", 0.0)) / 100.0
    errors = 0

    def score(bars: OHLC) -> float:
        nonlocal errors
        frame = df.copy()
        for name in ("open", "high", "low", "close"):
            frame[name] = getattr(bars, name)
        try:
            datasets = PythonRunner._load_datasets(data_files)
            raw, _ = runner._execute(script, frame, params, datasets, timeout)
            trades = PythonRunner._normalize(runner, raw, frame)
            curve = account(trades, frame, capital, rate).equity_curve
        # The same list as the look-ahead check: their reader of trades raises ValueError,
        # TypeError, KeyError and OverflowError on a bar or price it cannot read (a script that
        # finds no entry on shuffled bars), and `sys.exit()` raises SystemExit, which their
        # runner does not catch.
        except (BacktestError, ValueError, TypeError, KeyError, OverflowError, SystemExit):
            errors += 1
            return 0.0
        return sharpe(returns_of(np.array([e for _, e in curve], dtype="float64")))

    try:
        bars = OHLC(
            *(df[name].to_numpy(dtype="float64") for name in ("open", "high", "low", "close"))
        )
        found = permutation_test(bars, score, n_perms=n_perms, seed=stream_seed(seed))
    except DataError as error:
        note(f"The permutation test was skipped: {error}.")
        return 1.0, base_sharpe, 0, 0
    return found.p_value, found.observed, found.n_paths, errors


def monte_carlo(
    runner: PythonRunner,
    script: str,
    base: BacktestResult,
    runs: int,
    seed: int,
    options: Mapping,
    data_files: dict | None,
) -> dict:
    """Their answer's keys from block-resampled returns, plus the permutation reading."""
    paths = bootstrap_paths(current().returns, base.initial_capital, runs, seed)
    if paths["alphaResampled"] == NOT_COMPUTED:
        note(NOT_COMPUTED_NOTE)
    n_perms = permutations_asked(options)
    df = current().fed_candles
    p, observed, n_paths, errors = permutation_p(
        runner,
        script,
        df,
        options.get("params") or {},
        data_files,
        float(options.get("timeout") or _DEFAULT_TIMEOUT),
        n_perms,
        int(seed),
        capital=float(base.initial_capital),
    )
    return {
        "type": "monte_carlo",
        "runs": int(runs),
        "seed": int(seed),
        "tradesPerPath": len(base.trades),
        "baseNetProfit": research.jnum(base.net_profit),
        **paths,
        "alphaPermutations": n_paths,
        "alphaPermutationP": float(p),
        "alphaPermutationSharpe": float(observed),
        "alphaPermutationErrors": errors,
    }
