"""The strategy beside holding the market and beside random dates, for the compact view.

Why it is built this way: the three sit in one table so the owner compares them at a glance. It
states the figures the engine stored and no verdict, and it is apart from `words` only to keep
that file short. Random dates have a return a year and no Sharpe or worst fall of their own.
"""

from __future__ import annotations

from collections.abc import Mapping

from alpha_terminal.engine.benchmarks import PRICES_ONLY
from alpha_terminal.reports.words import NOT_DEFINED, text_table


def _readings(row: Mapping) -> Mapping:
    return row.get("readings") or {}


def comparison_table(row: Mapping) -> str | None:
    """None for a row without the comparison: an older run, a sweep or an error."""
    readings = _readings(row)
    if readings.get("alphaHoldReturnPerYearPct") is None:
        return None

    def cell(key: str, fmt: str, unit: str = "") -> str:
        value = readings.get(key)
        return NOT_DEFINED if value is None else format(value, fmt) + unit

    lines = [
        ["Beside", "Strategy", "Holding", "Random dates (middle)"],
        [
            "Return a year",
            cell("alphaReturnPerYearPct", ".1f", "%"),
            cell("alphaHoldReturnPerYearPct", ".1f", "%"),
            cell("alphaRandomReturnPerYearPct", ".1f", "%"),
        ],
    ]
    # A Monte Carlo row does not hold these two; "not defined" would say they cannot be worked out.
    if "sharpeRatio" in readings:
        lines.append(["Sharpe", cell("sharpeRatio", ".2f"), cell("alphaHoldSharpe", ".2f"), ""])
    if "maxDrawdownPct" in readings:
        own, held = (cell(k, ".1f", "%") for k in ("maxDrawdownPct", "alphaHoldMaxDrawdownPct"))
        lines.append(["Worst fall", own, held, ""])
    return text_table(lines)


def random_line(row: Mapping) -> str | None:
    readings = _readings(row)
    keys = ("alphaRandomLowPct", "alphaRandomHighPct", "alphaRandomBeatPct")
    low, high, beat = (readings.get(key) for key in keys)
    if low is None or high is None or beat is None:
        return None
    income = "alphaDividends" in readings or "alphaCashInterest" in readings
    return (
        f"Random dates ran from {low:.1f}% to {high:.1f}% a year; "
        f"the strategy beat {beat:.0f}% of them." + (f" {PRICES_ONLY}" if income else "")
    )
