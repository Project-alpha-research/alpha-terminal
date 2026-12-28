"""Walk-forward that runs each variant once and chooses by risk, not by money.

Their walk-forward runs every variant again on each fold's train window, keeps only the best one
and forgets the rest, so it cannot say how much the search flattered the winner; each window starts
cold (a 200-bar average has no history at the start of a short window), so the trades differ from
what the same script trades in one run; and it ranks by profit, so the variant that took ten times
the risk wins.

Here each variant runs once over the whole window. A script that reads only the past gives each bar
the same result in one long run as in any window that ends on that bar, so every fold's train and
test slice is a slice of one continuous series with all earlier bars as warm-up. The folds keep
their geometry, the variant with the best Sharpe on the train slice is chosen, and the kept test
slices make one out-of-sample series. Because every variant's whole-window returns are kept, the
trial count, the deflated Sharpe and the overfitting probability can be read.

Everything here is a reading: nothing refuses or withholds a result. An input their engine would
refuse is read as a default, with a note saying so.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lse_terminal.backtest import research
from lse_terminal.backtest.contract import BacktestError, BacktestResult, Trade

from alpha_core import DataError
from alpha_terminal.engine import accounting
from alpha_terminal.engine.run_store import result_payload
from alpha_terminal.engine.state import current, note
from alpha_terminal.engine.stats import measured_bars_per_year
from alpha_terminal.engine.walkforward_inputs import Inputs, read_inputs
from alpha_validation.overfitting import probability_of_backtest_overfitting

# Measured on 2026-12-08 on 2,500 bars × 500 variants: 8 blocks (70 splits) took 1.7 s; 16 blocks
# (12,870 splits) took 311 s.
PBO_BLOCKS = 8
PBO_MAX_VARIANTS = 500

Fold = tuple[int, int, int, int]  # train_start, train_end, test_start, test_end (bar indexes)
_NO_BARS = np.array([])


@dataclass
class Variant:
    params: dict[str, float]
    equity: np.ndarray
    returns: np.ndarray  # returns[i] is the return INTO bar i + 1
    trades: list[Trade]
    per_bar_sharpe: float
    error: str
    # Above PBO_MAX_VARIANTS the arrays of a variant that is the best of no fold are let go.
    dropped: bool = field(default=False)
    # The window bar each trade entered on. A script that shortens its frame numbers its trades on
    # the shorter one, so the bar on the trade is not always the window's; None reads it as is.
    entry_bars: list[int] | None = None
    cost_total: float = 0.0

    @property
    def entries(self) -> list[int]:
        if self.entry_bars is not None:
            return self.entry_bars
        return [accounting._bars(t)[0] for t in self.trades]

    @property
    def usable(self) -> bool:
        return not self.error and not self.dropped


def sharpe(r: np.ndarray) -> float:
    """Mean over sample deviation; 0.0 when it is not defined (the carried selection convention)."""
    if len(r) < 2:
        return 0.0
    spread = float(np.std(r, ddof=1))
    return float(np.mean(r)) / spread if spread > 0.0 else 0.0


def folds(n: int, folds: int, train: float) -> list[Fold]:
    """Their fold geometry; one fold fewer at a time while the bars do not fit; `[]` if none do."""
    # From the most bars could hold: a huge ask must not be counted down one at a time.
    for count in range(min(max(int(folds), 0), max(n, 0)), 0, -1):
        oos_len = math.floor(n * (1.0 - train) / count)
        if oos_len < 1:
            continue
        train_len = math.floor(oos_len * train / (1.0 - train) + 0.5)
        first_test_start = n - count * oos_len
        if train_len < 1 or first_test_start < train_len:
            continue
        starts = [first_test_start + k * oos_len for k in range(count)]
        return [(s - train_len, s - 1, s, s + oos_len - 1) for s in starts]
    return []


def returns_of(equity: np.ndarray) -> np.ndarray:
    """Returns into bars 1 and on; none after equity reaches zero, where they are not defined."""
    if len(equity) < 2:
        return _NO_BARS
    gone = np.flatnonzero(equity <= 0)
    end = int(gone[0]) if len(gone) else len(equity) - 1
    out = np.zeros(len(equity) - 1)
    out[:end] = np.diff(equity[: end + 1]) / equity[:end]
    return out


def _train_returns(v: Variant, fold: Fold) -> np.ndarray:
    return v.returns[max(fold[0] - 1, 0) : fold[1]]


def _test_returns(v: Variant, fold: Fold) -> np.ndarray:
    return v.returns[fold[2] - 1 : fold[3]]


def _choose(variants: list[Variant], fold: Fold) -> Variant:
    """The variant with the best Sharpe on the train slice; a tie goes to the first in the grid."""
    best, best_sharpe = None, -math.inf
    for v in variants:
        if v.usable and (shown := sharpe(_train_returns(v, fold))) > best_sharpe:
            best, best_sharpe = v, shown
    if best is None:
        raise BacktestError("Every variant failed: there is none to choose from.")
    return best


def _efficiency(oos_net: float, oos_len: int, train_net: float, train_len: int) -> float:
    return (oos_net / oos_len) / (train_net / train_len) if train_net > 0.0 else math.nan


def _fresh_net(equity: np.ndarray, capital: float, start: int, end: int) -> float:
    """The profit of bars `start` to `end` in money, as if the slice began with the capital.

    The one long run has grown or shrunk before the slice, and its own money would weigh each fold
    by what came before it. With no money left before the slice there is nothing to earn on.
    """
    before = capital if start == 0 else float(equity[start - 1])
    return capital * (float(equity[end]) / before - 1.0) if before > 0.0 else 0.0


def _fold_row(
    k: int, fold: Fold, v: Variant, per_year: float, capital: float
) -> tuple[dict, float]:
    train_start, train_end, test_start, test_end = fold
    train_net = _fresh_net(v.equity, capital, train_start, train_end)
    oos_net = _fresh_net(v.equity, capital, test_start, test_end)
    entered = sum(test_start <= bar <= test_end for bar in v.entries)
    eff = _efficiency(oos_net, test_end - test_start + 1, train_net, train_end - train_start + 1)
    row = {
        "fold": k,
        "trainStart": train_start,
        "trainEnd": train_end,
        "testStart": test_start,
        "testEnd": test_end,
        "bestParams": dict(v.params),
        "trainMetric": research.jnum(sharpe(_train_returns(v, fold)) * math.sqrt(per_year)),
        "trainNetProfit": train_net,
        "oosNetProfit": oos_net,
        "oosTrades": int(entered),
        "efficiency": research.jnum(eff),
    }
    return row, eff


def walk_forward(
    variants: list[Variant], geometry: list[Fold], bars_per_year: float, capital: float = 100_000.0
) -> dict:
    """Their answer, from variants that each ran once over the whole window.

    `oosReturns` holds the joined test returns for the caller, who takes them out of the answer.
    """
    rows, efficiencies, tests = [], [], []
    for k, fold in enumerate(geometry):
        chosen = _choose(variants, fold)
        row, eff = _fold_row(k, fold, chosen, bars_per_year, capital)
        rows.append(row)
        efficiencies.append(eff)
        tests.append(_test_returns(chosen, fold))
    joined = np.concatenate(tests) if tests else _NO_BARS
    finite = [e for e in efficiencies if math.isfinite(e)]
    return {
        "type": "walkforward",
        "metric": "sharpe",
        "combosPerFold": len(variants),
        "folds": rows,
        "totalOosNetProfit": sum(r["oosNetProfit"] for r in rows),
        "totalOosTrades": sum(r["oosTrades"] for r in rows),
        "meanEfficiency": research.jnum(sum(finite) / len(finite) if finite else math.nan),
        "alphaOosSharpe": sharpe(joined) * math.sqrt(bars_per_year),
        "alphaOosBars": len(joined),
        "oosReturns": joined,
    }


class _Keeper:
    """Above the cap, lets go of the arrays of every variant that is the best of no fold."""

    def __init__(self, geometry: list[Fold]) -> None:
        self.geometry = geometry
        self.best: dict[int, tuple[float, Variant]] = {}  # slot -> (sharpe, variant)

    def add(self, v: Variant) -> None:
        slots = [(k, sharpe(_train_returns(v, fold))) for k, fold in enumerate(self.geometry)]
        slots.append((-1, v.per_bar_sharpe))  # -1: the best of the whole window
        displaced = []
        for slot, shown in slots:
            held = self.best.get(slot)
            if held is None or shown > held[0]:
                self.best[slot] = (shown, v)
                displaced.append(held[1] if held else None)
        kept = {id(variant) for _, variant in self.best.values()}
        for gone in [v, *displaced]:
            if gone is not None and id(gone) not in kept:
                gone.dropped, gone.equity, gone.returns = True, _NO_BARS, _NO_BARS
                gone.trades, gone.entry_bars = [], []


def on_bars(times: np.ndarray, values: np.ndarray, window: np.ndarray, before: float) -> np.ndarray:
    """A curve placed on the bars at the times `window`, matched by time.

    A bar the curve does not have carries its last value, and `before` until its first one.
    Matching by position would put the values on the wrong bars.
    """
    last = np.searchsorted(times, window, side="right") - 1
    held = values[np.maximum(last, 0)] if len(values) else np.zeros(len(window))
    return np.where(last >= 0, held, before)


def _on_window(result: BacktestResult, window: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The equity and the trade entries on the window's bars.

    A script may shorten its frame (`dropna`), and then its curve has fewer bars than the window,
    by an amount that depends on its parameters. Folds are cut on the window, so a bar the script
    dropped carries the last equity (the capital before its first bar), and a trade's entry is the
    window bar with the same time.
    """
    stamps = np.array([t for t, _ in result.equity_curve], dtype="int64")
    values = np.array([e for _, e in result.equity_curve], dtype="float64")
    if len(stamps) == len(window) and np.array_equal(stamps, window):
        return values, [accounting._bars(t)[0] for t in result.trades]
    equity = on_bars(stamps, values, window, float(result.initial_capital))
    entries = [int(np.searchsorted(window, stamps[accounting._bars(t)[0]])) for t in result.trades]
    return equity, entries


def _variant(
    combo: dict[str, float], result: BacktestResult | None, error: str, window: np.ndarray
) -> Variant:
    if result is None:
        return Variant(combo, _NO_BARS, _NO_BARS, [], 0.0, error)
    curve, entries = _on_window(result, window)
    r = returns_of(curve)
    return Variant(
        combo,
        curve,
        r,
        list(result.trades),
        sharpe(r),
        "",
        entry_bars=entries,
        cost_total=float(result.stats["alphaCostTotal"]),
    )


def _detail(v: Variant, result: BacktestResult | None, per_year: float) -> dict:
    return {
        "params": dict(v.params),
        "sharpe": v.per_bar_sharpe * math.sqrt(per_year),
        "perBarSharpe": v.per_bar_sharpe,
        "netProfit": 0.0 if result is None else float(result.net_profit),
        "totalTrades": 0 if result is None else len(result.trades),
        "error": v.error,
    }


def _run_all(
    run: Callable[[dict], BacktestResult],
    plan: Inputs,
    geometry: list[Fold],
    window: np.ndarray,
    per_year: float,
) -> tuple[list[Variant], list[dict], float]:
    keeper = _Keeper(geometry) if len(plan.combos) > PBO_MAX_VARIANTS else None
    variants, details, capital = [], [], 100_000.0
    for combo in plan.combos:
        result = None
        try:
            result = run(combo)
            error = ""
            capital = float(result.initial_capital)
        except BacktestError as failure:
            error = str(failure)
        v = _variant(combo, result, error, window)
        details.append(_detail(v, result, per_year))
        variants.append(v)
        if keeper is not None and v.usable:
            keeper.add(v)
    return variants, details, capital


def _best(variants: list[Variant]) -> Variant:
    best = None
    for v in variants:
        if v.usable and (best is None or v.per_bar_sharpe > best.per_bar_sharpe):
            best = v
    assert best is not None  # the caller has checked that one variant ran
    return best


def _overfit(variants: list[Variant]) -> tuple[float | None, int]:
    """The probability of backtest overfitting and its splits; None and 0 when it cannot be read."""
    ran = [v for v in variants if not v.error]
    reason = ""
    if len(variants) > PBO_MAX_VARIANTS:
        reason = f"more than {PBO_MAX_VARIANTS} variants"
    elif len(ran) < 2:
        reason = "fewer than two variants"
    elif len(ran[0].returns) < PBO_BLOCKS:
        reason = f"fewer than {PBO_BLOCKS} returns"
    if not reason:
        try:
            found = probability_of_backtest_overfitting(
                np.column_stack([v.returns for v in ran]), n_blocks=PBO_BLOCKS
            )
            return found.pbo, found.n_splits
        except DataError as error:
            reason = str(error)
    note(f"Overfitting probability not computed: {reason}; it is shown as not defined.")
    return None, 0


def _name(params: dict[str, float]) -> str:
    return ", ".join(f"{k}={params[k]:g}" for k in sorted(params))


def sweep(
    run: Callable[[dict], BacktestResult],
    df: pd.DataFrame,
    params: dict | None,
    folds_asked: object,
    train_asked: object,
    metric: object,
) -> dict:
    """Run every variant once, choose by Sharpe in each fold and add the readings of the search.

    `run` is one inner run of the script with the combination as its parameters. This sets the
    call's variants, their Sharpes, the best variant's returns and cost total, and the joined test
    returns, which the ledger row, the deflated Sharpe and the Sharpe range read; it never opens
    the call or writes the row.
    """
    plan = read_inputs(params, folds_asked, train_asked, metric)
    if len(plan.combos) > PBO_MAX_VARIANTS:
        note(f"{len(plan.combos)} variants were run.")
    n = len(df)
    geometry = folds(n, plan.folds, plan.train)
    if not geometry:
        note(
            f"Walk-forward folds not computed: {n} bars are too few for one train and one test "
            "window."
        )
    elif len(geometry) < plan.folds:
        note(f"Only {len(geometry)} of {plan.folds} folds fit in {n} bars.")
    window = df["ts"].to_numpy(dtype="int64")
    per_year = measured_bars_per_year(window) or 0.0
    variants, details, capital = _run_all(run, plan, geometry, window, per_year)
    failed = [v for v in variants if v.error]
    if len(failed) == len(variants):
        raise BacktestError(f"Every variant failed. The last error: {failed[-1].error}")
    answer = walk_forward(variants, geometry, per_year, capital)
    best = _best(variants)
    state = current()
    state.variants = len(variants)
    state.variant_sharpes = [v.per_bar_sharpe for v in variants if not v.error]
    state.returns = best.returns
    state.oos_returns = answer.pop("oosReturns")
    state.cost = {**state.cost, "alphaCostTotal": best.cost_total}
    # The keeper never lets go of the best of the whole window, so its arrays are here also above
    # the cap and the script need not run again.
    state.stored_result = result_payload(
        window, best.equity, best.trades, capital, per_year or None
    )
    probability, splits = _overfit(variants)
    return {
        **answer,
        "alphaVariants": len(variants),
        "alphaVariantsFailed": len(failed),
        "alphaRankedBy": "sharpe",
        "alphaBestParams": _name(best.params),
        "alphaProbOverfit": probability,
        "alphaPboSplits": splits,
        "alpha": {"variants": details},
    }
