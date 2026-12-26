"""The text of a Setup Lab result, short enough for the assistant to quote whole.

Every horizon gets its row, also an empty one, so a poor horizon cannot be left out by shortening.
It only formats: every figure is worked out before it gets here. The page of a saved Setup Lab idea
uses the same sentences (`alpha_terminal.reports.setup_page`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime

from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS, RANDOM_DRAWS


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def percent(value: float | None) -> str:
    return "none" if value is None else f"{value * 100:+.2f}%"


def _row_lines(horizon: int, row: dict) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    low, high = row["range"]
    earlier, recent = row["earlier"], row["recent"]
    return [
        f"h={horizon} n={row['n']} mean {percent(row['mean'])} median {percent(row['median'])} "
        f"random {percent(row['random_mean'])} diff {percent(row['diff'])} "
        f"({percent(low)} to {percent(high)}) gains {row['share_gain']:.0%}",
        f"  earlier {percent(earlier['mean'])} (n={earlier['n']}) | "
        f"recent {percent(recent['mean'])} (n={recent['n']})",
    ]


def market_line(facts: Mapping) -> str:
    """`facts` is a result's data or its ledger row: both name the market and the bars alike."""
    return (
        f"Setup Lab: {facts['symbol']} daily bars {_day(facts['bars_from'])} to "
        f"{_day(facts['bars_to'])} ({facts['bar_count']} bars). "
        "UTC days; stock lists hold survivors only."
    )


def matches_line(match_days: int, matches: int) -> str:
    return (
        f"Matches: {match_days} bars met the rule; {matches} separate "
        f"matches (a bar within {CLUSTER_GAP_BARS} bars of the previous one joins it)."
    )


def costs_line(pct: float, came_from: str) -> str:
    source = "default" if came_from == "default" else "as sent"
    costs = f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")
    return f"Entry: next bar's open. Costs: {costs}."


def random_dates_line(seed: int) -> str:
    return (
        f"Random dates: same market, same count, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {seed}."
    )


def render(data: dict) -> str:
    lines = [market_line(data)]
    if data["bars_note"]:
        lines.append(data["bars_note"])
    lines.append(
        f"{matches_line(data['match_days'], len(data['match_bars']))} "
        f"{costs_line(data['commission_pct'], data['commission_from'])}"
    )
    for horizon, row in data["horizons"].items():
        lines += _row_lines(horizon, row)
    lines += data["notes"]
    recorded = (
        f"Each horizon counted as one try (run {data['run_id']})."
        if data["run_id"]
        else "Not recorded; not in the try count."
    )
    lines.append(f"{recorded} {random_dates_line(data['seed'])}")
    return "\n".join(lines)
