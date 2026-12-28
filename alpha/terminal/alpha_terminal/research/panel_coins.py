"""What the coins that left change in a ranking test, and what the traded value of a coin changes.

Why it is built this way: a list of today's coins holds only those that lived, so a test on it can
look better than life was. The same factor values, days and costs are therefore read three ways:
with all coins, with those that still trade, and with every coin that left worth nothing at its
end. The first is the main reading. The other two are checks and no tries. The thirds by traded
value are tries, because a person can choose between them. Nothing here decides anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT as COMMISSION_PCT
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research import panel_stats
from alpha_terminal.research.crypto_wide import LEFT, TRADING, WidePanel
from alpha_terminal.research.crypto_wide import wide_panel as wide_panel  # loaded from here
from alpha_terminal.text import table

VALUE_DAYS, VALUE_MIN_DAYS = 30, 20
VALUE_THIRDS = ("Least", "Middle", "Most")
VARIANTS = 1 + len(VALUE_THIRDS)  # the whole and each third by traded value
_HEAD = ("", "rank corr", "top", "middle", "bottom", "top/year", "top-all/year", "periods")
_FIGURES = {
    "Periods": "periods",
    "IcMean": "ic_mean",
    "TopMeanPct": "top",
    "MidMeanPct": "mid",
    "BottomMeanPct": "bottom",
    "TopReturnPerYearPct": "top_year",
    "TopMinusAllPerYearPct": "spread_year",
}


@dataclass(frozen=True)
class CoinReadings:
    readings: dict
    sharpes: list[float]  # of the thirds by traded value, where defined
    lines: list[str]
    notes: list[str]


def _columns(panel: WidePanel, state: str) -> list[str]:
    return [name for name in panel.close.columns if panel.coins[name].state == state]


def count_left(panel: WidePanel) -> int:
    return len(_columns(panel, LEFT))


def with_total_loss(fwd: pd.DataFrame, panel: WidePanel, horizon: int) -> pd.DataFrame:
    """The returns when a coin that left is worth nothing after its last bar; merged is no loss."""
    days = fwd.index.to_series()
    exit_day = days.shift(-(1 + horizon))  # empty for the last rows, and so never after a last bar
    entered = panel.open.shift(-1) > 0
    lost = fwd.copy()
    for name in _columns(panel, LEFT):
        lost.loc[entered[name] & (exit_day > panel.coins[name].last), name] = -1.0
    return lost


def traded_value_thirds(values: pd.DataFrame, panel: WidePanel) -> dict[str, pd.DataFrame]:
    """The factor values of each third by traded value, chosen anew at the close of each day."""
    traded = (panel.close * panel.volume).rolling(VALUE_DAYS, min_periods=VALUE_MIN_DAYS).mean()
    place = traded.where(values.notna()).rank(axis=1, method="first")
    count = place.count(axis=1)
    third = count // 3
    least, most = place.le(third, axis=0), place.gt(count - third, axis=0)
    middle = place.notna() & ~least & ~most
    return {
        name: values.where(held)
        for name, held in zip(VALUE_THIRDS, (least, middle, most), strict=True)
    }


def _read(values: pd.DataFrame, fwd: pd.DataFrame, rows: list[int], per_year: float) -> dict:
    periods, _ = panel_stats.period_table(values, fwd, rows)
    found = panel_stats.summarise(panel_stats.with_costs(periods, COMMISSION_PCT), per_year)
    first = f"{periods.index[0]:%Y-%m-%d}" if len(periods) else ""
    sizes = (int(periods["n"].min()), int(periods["n"].max())) if len(periods) else (0, 0)
    return {**found, "first": first, "sizes": sizes}


def _cells(name: str, found: dict) -> tuple[str, ...]:
    if not found["periods"]:
        return (name, "too few coins", *[""] * (len(_HEAD) - 1))
    a_year = (found["top_year"], found["spread_year"])
    return (
        name,
        f"{found['ic_mean']:.3f}",
        *(f"{found[key]:+.2f}%" for key in ("top", "mid", "bottom")),
        *(NOT_DEFINED if value is None else f"{value:+.1f}%" for value in a_year),
        str(found["periods"]),
        found["first"],
    )


def _points(some: dict, every: dict, key: str) -> float | None:
    """How far one line is above another in points a year, or `None` when either has no figure."""
    if not (some["periods"] and every["periods"]) or None in (some[key], every[key]):
        return None
    return some[key] - every[key]


def _said(points: float | None) -> str:
    return NOT_DEFINED if points is None else f"{points:+.1f} points a year"


def read_coins(
    panel: WidePanel,
    values: pd.DataFrame,
    fwd: pd.DataFrame,
    rows: list[int],
    horizon: int,
    per_year: float,
) -> CoinReadings:
    """The checks and the thirds by traded value, on the factor values and days of the main one."""
    trading = _columns(panel, TRADING)
    every = _read(values, fwd, rows, per_year)
    checks = {
        "Trading": _read(values[trading], fwd[trading], rows, per_year),
        "TotalLoss": _read(values, with_total_loss(fwd, panel, horizon), rows, per_year),
    }
    thirds = {
        name: _read(held, fwd, rows, per_year)
        for name, held in traded_value_thirds(values, panel).items()
    }
    top = _points(checks["Trading"], every, "top_year")
    spread = _points(checks["Trading"], every, "spread_year")
    readings = {
        "alphaPanelCoinsLeft": count_left(panel),
        "alphaPanelFewestCoins": every["sizes"][0],
        "alphaPanelMostCoins": every["sizes"][1],
        "alphaPanelTradingLessAllTopPoints": top,
        "alphaPanelTradingLessAllSpreadPoints": spread,
    }
    for name, found in (checks | thirds).items():
        readings |= {f"alphaPanel{name}{key}": found[of] for key, of in _FIGURES.items()}
        readings[f"alphaPanel{name}FirstDay"] = found["first"]
    lines = [
        "The same days and costs, with and without the coins that left, then by traded value "
        "(thirds before costs, a year after costs):",
        table(
            [
                (*_HEAD, "first day"),
                _cells("All coins", every),
                _cells("Still trade", checks["Trading"]),
                _cells("Total loss", checks["TotalLoss"]),
                *(_cells(f"{name} traded", found) for name, found in thirds.items()),
            ]
        ),
        "Still trade: what a list of today's coins would give. Less all coins: "
        f"top third {_said(top)}, top minus all {_said(spread)}.",
    ]
    notes = [
        "Total loss: a coin that left is worth nothing after its last bar. Harsher than life: some "
        "of these coins still trade on other exchanges.",
        "In the other lines a coin with no open on the exit day is sold at its last close before.",
        f"Traded value: mean of close times volume over {VALUE_DAYS} days, split each day. "
        f"A third needs {panel_stats.MIN_MARKETS} coins; each is one more try.",
    ]
    if every["periods"]:
        fewest, most = every["sizes"]
        notes.insert(0, f"A period of all coins holds {fewest} to {most} coins.")
    sharpes = [f["spread_sharpe"] for f in thirds.values() if f["spread_sharpe"] is not None]
    return CoinReadings(readings, sharpes, lines, notes)
