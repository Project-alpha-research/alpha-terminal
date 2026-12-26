"""The text of a Setup Lab result, short enough for the assistant to quote whole.

Every horizon gets its row, also an empty one, so a poor horizon cannot be left out by shortening.
It only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from datetime import UTC, datetime

from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS, RANDOM_DRAWS


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def _pct(value: float | None) -> str:
    return "none" if value is None else f"{value * 100:+.2f}%"


def _row_lines(horizon: int, row: dict) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    low, high = row["range"]
    earlier, recent = row["earlier"], row["recent"]
    return [
        f"h={horizon} n={row['n']} mean {_pct(row['mean'])} median {_pct(row['median'])} "
        f"random {_pct(row['random_mean'])} diff {_pct(row['diff'])} "
        f"({_pct(low)} to {_pct(high)}) gains {row['share_gain']:.0%}",
        f"  earlier {_pct(earlier['mean'])} (n={earlier['n']}) | "
        f"recent {_pct(recent['mean'])} (n={recent['n']})",
    ]


def render(data: dict) -> str:
    pct = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    costs = f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")
    lines = [
        f"Setup Lab: {data['symbol']} daily bars {_day(data['bars_from'])} to "
        f"{_day(data['bars_to'])} ({data['bar_count']} bars). "
        "UTC days; stock lists hold survivors only.",
    ]
    if data["bars_note"]:
        lines.append(data["bars_note"])
    lines.append(
        f"Matches: {data['match_days']} bars met the rule; {len(data['match_bars'])} separate "
        f"matches (a bar within {CLUSTER_GAP_BARS} bars of the previous one joins it). "
        f"Entry: next bar's open. Costs: {costs}."
    )
    for horizon, row in data["horizons"].items():
        lines += _row_lines(horizon, row)
    lines += data["notes"]
    recorded = (
        f"Each horizon counted as one try (run {data['run_id']})."
        if data["run_id"]
        else "Not recorded; not in the try count."
    )
    lines.append(
        f"{recorded} Random dates: same market, same count, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {data['seed']}."
    )
    return "\n".join(lines)
