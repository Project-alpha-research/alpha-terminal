"""The run's statistics, with bars per year measured from the run's own bars.

Their engine annualises with calendar time (one year over the median bar spacing), so a daily
stock that trades about 252 bars a year is read as 365.25 and its Sharpe comes out about 1.2 times
too high. Here the figure is `(bars - 1)` over the time from the first bar to the last, in years:
on data with no gaps it equals theirs exactly, and with weekends, holidays or sessions it is lower.

The keys and their order are theirs (`PythonRunner._stats`), because the page reads them. The
differences are the bars per year, the readings that stop at the first bar with equity at or below
zero, a worst fall that counts from the starting money (theirs starts at the first bar's closing
equity, so it leaves out a loss on that bar), a trade of exactly zero profit (flat: neither a win
nor a loss), a profit factor of 999 where theirs is an infinity marker that breaks the page, and a
plain note instead of a silent 0, an exception or a non-finite value. A note is a flag on the
result; nothing here refuses or withholds a number.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.state import current, note
from alpha_terminal.text import day

YEAR_SECONDS = 365.25 * 86400  # their year, so the two engines agree on data with no gaps
DUST = 1e-12  # equal returns leave rounding dust, not a spread: a Sharpe on it would be nonsense

PROFIT_FACTOR_CAP = 999.0
NO_LOSS = "No losing trade: the profit factor has no finite value; it is shown as 999."
NEEDS_TWO_BARS = (
    "Sharpe and annual figures need at least two bars with time between them; they are shown as 0."
)
SHARPE_FLAT = "Sharpe is not defined: the per-bar returns do not vary. It is shown as 0."
SORTINO_FLAT = (
    "Sortino is not defined: no losing bar, or losing bars that do not vary. It is shown as 0."
)


def measured_bars_per_year(ts: np.ndarray) -> float | None:
    if len(ts) < 2 or not ts[-1] > ts[0]:
        return None
    return float((len(ts) - 1) * YEAR_SECONDS / (ts[-1] - ts[0]))


def _times(equity_curve: list[list[float]]) -> np.ndarray:
    return np.array([t for t, _ in equity_curve], dtype="float64")


def bars_readings(equity_curve: list[list[float]]) -> dict:
    """The two flat readings that say what the annual figures were measured on."""
    ts = _times(equity_curve)
    per_year = measured_bars_per_year(ts)
    if per_year is None:
        return {"alphaBarsPerYear": 0.0, "alphaSharpeBasis": ""}
    days = (ts[-1] - ts[0]) / 86400
    return {
        "alphaBarsPerYear": per_year,
        "alphaSharpeBasis": f"measured: {len(ts) - 1} bar steps over {days:.1f} days",
    }


def until_gone(eq: np.ndarray) -> np.ndarray:
    """The equity up to and with the first bar at or below zero; no later return is defined."""
    gone = np.flatnonzero(eq <= 0)
    return eq[: gone[0] + 1] if len(gone) else eq


def _returns(eq: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Per-bar returns, stopping at the first bar whose equity is at or below zero."""
    eq = until_gone(eq)
    if len(eq) and eq[-1] <= 0:
        note(
            f"Equity reached zero or below on {day(ts[len(eq) - 1])}. "
            "Returns after that bar are not defined, so the readings stop there."
        )
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
    return rets[np.isfinite(rets)]


def _drawdown(capital: float, eq: np.ndarray) -> tuple[float, float]:
    """The worst fall in money and in percent; the starting money is the first peak."""
    eq = np.r_[capital, eq]
    peak = np.maximum.accumulate(eq)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(peak > 0, (peak - eq) / peak, 0.0)
    return float((peak - eq).max()), float(pct.max() * 100.0)


def _profit_factor(gross_profit: float, gross_loss: float) -> tuple[float, int]:
    """The factor, and 1 when it is the cap: their infinity marker breaks the page's `toFixed`."""
    if gross_loss < 0:
        return gross_profit / abs(gross_loss), 0
    if gross_profit > 0:
        note(NO_LOSS)
        return PROFIT_FACTOR_CAP, 1
    return 0.0, 0


def profit_stats(pnls: Sequence[float]) -> dict:
    """The figures that need only the profits of the trades. `answers/trades.py` works them out
    again from the stored trades. The profit factor is not here: it writes a note on the run."""
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    flat = [p for p in pnls if p == 0.0]  # a trade of zero is neither a win nor a loss
    gross_profit, gross_loss = float(sum(wins)), float(sum(losses))
    most_wins = most_losses = run_w = run_l = 0
    for p in pnls:
        run_w = run_w + 1 if p > 0 else 0
        run_l = run_l + 1 if p < 0 else 0
        most_wins, most_losses = max(most_wins, run_w), max(most_losses, run_l)
    return {
        "grossProfit": gross_profit,
        "grossLoss": gross_loss,
        "totalTrades": len(pnls),
        "winningTrades": len(wins),
        "losingTrades": len(losses),
        "winRate": (len(wins) / len(pnls) * 100.0) if pnls else 0.0,
        "avgTrade": (sum(pnls) / len(pnls)) if pnls else 0.0,
        "avgWin": (gross_profit / len(wins)) if wins else 0.0,
        "avgLoss": (gross_loss / len(losses)) if losses else 0.0,
        "largestWin": max(wins) if wins else 0.0,
        "largestLoss": min(losses) if losses else 0.0,
        "maxConsecWins": most_wins,
        "maxConsecLosses": most_losses,
        "alphaFlatTrades": len(flat),
    }


def _trade_stats(trades: list[Trade], dd_abs: float, dd_pct: float, sharpe: float) -> dict:
    figures = profit_stats([t.pnl for t in trades])
    profit_factor, capped = _profit_factor(figures["grossProfit"], figures["grossLoss"])
    names = list(figures)
    place = names.index("winRate") + 1  # their page's order: these four stand after the win rate
    return {
        **{name: figures[name] for name in names[:place]},
        "profitFactor": profit_factor,
        "maxDrawdown": dd_abs,
        "maxDrawdownPct": dd_pct,
        "sharpeRatio": sharpe,
        **{name: figures[name] for name in names[place:]},
        "alphaProfitFactorCapped": capped,
    }


def sharpe_per_bar(returns: np.ndarray | pd.Series) -> float | None:
    """Mean over sample deviation; None with fewer than two returns or when they do not vary."""
    if len(returns) < 2:
        return None
    spread = float(np.std(returns, ddof=1))
    return float(np.mean(returns)) / spread if spread > DUST else None


def sharpe_of_rows(rows: np.ndarray) -> np.ndarray:
    """`sharpe_per_bar` of each row at once, for thousands of them; nan where it is not defined."""
    spread = rows.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(spread > DUST, rows.mean(axis=-1) / spread, np.nan)


def _sharpe(rets: np.ndarray, per_year: float | None, per_bar: float | None) -> float:
    if per_year is None or len(rets) < 2:
        return 0.0
    if per_bar is not None:
        return per_bar * math.sqrt(per_year)
    note(SHARPE_FLAT)
    return 0.0


def _sortino(rets: np.ndarray, per_year: float | None) -> float:
    if per_year is None or len(rets) < 2:
        return 0.0
    down = rets[rets < 0]
    if len(down) > 1 and down.std(ddof=1) > 0:
        return float(rets.mean() / down.std(ddof=1) * math.sqrt(per_year))
    note(SORTINO_FLAT)
    return 0.0


def _annual_return(capital: float, final_equity: float, n: int, per_year: float | None) -> float:
    if per_year is None or capital <= 0:
        return 0.0
    if final_equity <= 0:
        return -100.0
    return ((final_equity / capital) ** (per_year / n) - 1) * 100.0


def _extended(
    trades: list[Trade],
    eq: np.ndarray,
    rets: np.ndarray,
    per_year: float | None,
    dd_pct: float,
    ann_return: float,
    bars_in_market: int,
) -> dict:
    def tail(q: float) -> tuple[float, float]:
        if not len(rets):
            return 0.0, 0.0
        cut = np.percentile(rets, q)
        return float(-cut), float(-rets[rets <= cut].mean())

    vol = rets.std(ddof=1) * math.sqrt(per_year) * 100.0 if per_year and len(rets) > 1 else 0.0
    return {
        "var95": tail(5)[0],
        "var99": tail(1)[0],
        "cvar95": tail(5)[1],
        "cvar99": tail(1)[1],
        "sortino": _sortino(rets, per_year),
        "calmar": (ann_return / dd_pct) if dd_pct > 0 else 0.0,
        "annualizedReturn": ann_return,
        "annualizedVol": float(vol),
        "exposurePct": round(bars_in_market / len(eq) * 100) if len(eq) else 0,
        "avgBarsHeld": (sum(t.bars_held for t in trades) / len(trades)) if trades else 0.0,
    }


def _finite(values: dict) -> dict:
    """Replace any nan or infinity by 0 and say which figure it was."""
    out = {}
    for key, value in values.items():
        if isinstance(value, dict):
            out[key] = _finite(value)
        elif isinstance(value, float | np.floating) and not math.isfinite(value):
            note(f"{key} is not defined for this run; it is shown as 0.")
            out[key] = 0.0
        else:
            out[key] = value
    return out


def honest_stats(
    trades: list[Trade],
    equity_curve: list[list[float]],
    capital: float,
    final_equity: float,
    bars_in_market: int,
    extended: bool,
) -> dict:
    eq = np.array([e for _, e in equity_curve], dtype="float64")
    per_year = measured_bars_per_year(_times(equity_curve))
    if per_year is None:
        note(NEEDS_TWO_BARS)
    rets = _returns(eq, _times(equity_curve))
    dd_abs, dd_pct = _drawdown(capital, eq)
    # The ledger records this per-bar figure for the trial count, so it is kept beside the Sharpe.
    per_bar = sharpe_per_bar(rets)
    current().per_bar_sharpe = per_bar
    current().returns = rets
    stats = _trade_stats(trades, dd_abs, dd_pct, _sharpe(rets, per_year, per_bar))
    if extended:
        ann = _annual_return(capital, final_equity, len(eq), per_year)
        stats["extended"] = _extended(trades, eq, rets, per_year, dd_pct, ann, bars_in_market)
    return _finite(stats)


def curve_figures(
    equity_curve: list[list[float]], capital: float, final_equity: float
) -> tuple[float, float, float]:
    """Return a year (%), Sharpe and worst fall (%) of a curve that is not the run's own.

    The functions are those of `honest_stats`, but nothing goes into the call state: the ledger
    records the strategy's returns there, and a second curve must not replace them.
    """
    ts = _times(equity_curve)
    eq = np.array([e for _, e in equity_curve], dtype="float64")
    per_year = measured_bars_per_year(ts)
    rets = _returns(eq, ts)
    per_bar = sharpe_per_bar(rets)
    sharpe = 0.0 if per_bar is None or per_year is None else per_bar * math.sqrt(per_year)
    return (
        annual_return(capital, final_equity, len(eq), per_year),
        sharpe,
        _drawdown(capital, eq)[1],
    )


def annual_return(capital: float, final_equity: float, n: int, per_year: float | None) -> float:
    """`_annual_return` for a figure worked out beside the run: a huge gain over a very short
    window is infinity here, which the caller reports, and never an OverflowError."""
    with np.errstate(over="ignore"):
        return float(_annual_return(capital, np.float64(final_equity), n, per_year))
