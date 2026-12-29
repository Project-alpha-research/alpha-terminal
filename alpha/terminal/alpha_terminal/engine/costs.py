"""The flat cost every run pays, and the one detail line on every result.

It is their own knob (`commission_pct`, a percentage of the traded value on each side) with one
change: a caller who sends none pays the default instead of nothing, because their page and their
assistant send none and every number on screen would otherwise be before costs. A value the caller
sends is used as given, also 0; a 0 is the caller's choice and the result says its numbers are not
after costs. No cost table, no slippage, no financing: this is swing trading, not high frequency.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from alpha_terminal.engine.state import note

# The owner chose a simple flat cost on 2026-12-08 (swing trading, not high frequency); a working
# assumption, not a verified quote.
DEFAULT_COMMISSION_PCT = 0.10
SHORT_COST = "The cost of borrowing the shares for a short trade is not counted."


def _rate(options: Mapping) -> tuple[float, str]:
    """The percentage per side and where it came from, without a word about a value not used."""
    value = options.get("commission_pct")
    try:
        pct = math.nan if value is None else float(value)
    except (TypeError, ValueError):
        pct = math.nan
    if math.isfinite(pct) and pct >= 0:
        return pct, "caller"
    return DEFAULT_COMMISSION_PCT, "default"


def cost_pct(options: Mapping) -> tuple[float, str]:
    """The percentage per side and where it came from ("default" or "caller").

    A value that is not a finite number at or above 0 is not refused: the default is used and a
    note says so (it needs the call state, so it is for use inside an engine call).
    """
    pct, source = _rate(options)
    value = options.get("commission_pct")
    if source == "default" and value is not None:
        note(
            f"The option commission_pct was {value!r}, not a percentage of 0 or more, "
            f"so the default {DEFAULT_COMMISSION_PCT:.2f}% a side was used."
        )
    return pct, source


def row_pct(row: Mapping) -> float | None:
    """The percentage per side of a ledger row; None when nothing on record tells it.

    A run of our engine that ended with an error has paid nothing yet, so its row holds no rate.
    What was sent is on the row all the same, and the engine reads one rate from that.
    """
    pct = (row.get("costs") or {}).get("pct")
    if pct is None and row.get("source") == "engine":
        return _rate(row.get("options") or {})[0]
    return pct


def cost_note(pct: float, source: str) -> str:
    if source == "default":
        return (
            f"Costs: {pct:.2f}% of traded value a side, the default (a simple flat cost, "
            "a working assumption). Ask for another cost to change it."
        )
    if pct > 0:
        return f"Costs: {pct:g}% of traded value a side, as sent."
    return "Costs are off for this run (commission_pct 0): its numbers are not after costs."


def cost_readings(pct: float, source: str, total: float) -> dict:
    return {
        "alphaCostPct": pct,
        "alphaCostFrom": source,
        "alphaCostTotal": float(total),
        "alphaCostsOn": 1 if pct > 0 else 0,
    }


def detail_line(
    engine_version: int, bars_from: str, bars_to: str, bar_count: int, pct: float, source: str
) -> str:
    costs = (
        f"{pct:.2f}% a side, the default" if source == "default" else f"{pct:g}% a side, as sent"
    )
    return (
        f"ALPHA's engine, version {engine_version}; bars {bars_from} to {bars_to} ({bar_count}); "
        f"costs {costs}"
    )
