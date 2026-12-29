"""The text of a forecast, short enough for the assistant to quote whole.

The record of earlier ranges stands beside the forecast in the same text, so one is never quoted
without the other being there. It counts and formats; the ranges are worked out before it gets here.
"""

from __future__ import annotations

import numpy as np

from alpha_terminal.engine.clean import contract_note, file_source
from alpha_terminal.research.reading import pct, price
from alpha_terminal.text import day

SHOWN_DAYS = 10


def _steps(days: int) -> list[int]:
    """Every day when there are few; else ten spread over them, with the first and the last."""
    return sorted(set(np.linspace(0, days - 1, min(days, SHOWN_DAYS)).round().astype(int).tolist()))


def _share(rows: list[dict], key: str) -> str:
    flat = [inside for row in rows for inside in row[key]]
    return f"{sum(flat)} of {len(flat)} days ({sum(flat) / len(flat):.0%})"


def _record_lines(data: dict) -> list[str]:
    rows, days = data["record"], data["days"]
    if not rows:
        return [
            "Earlier ranges: none could be checked, so nothing says how wide this one is."
            + _not_done(data)
        ]
    ends = sum(row["inside"][-1] for row in rows)
    word = "day" if len(rows) == 1 else "days"
    lines = [
        f"Earlier ranges: {len(rows)} earlier {word}, {days} bars apart, {day(rows[0]['ts'])} to "
        f"{day(rows[-1]['ts'])}, each with only the bars up to it. Inside the 80% range: "
        f"{_share(rows, 'inside')}; on the last day {ends} of {len(rows)}.",
        f"A plain range from the same bars, no model: {_share(rows, 'plain_inside')}. Average "
        f"width on the last day: {_width(rows, 'width')} against {_width(rows, 'plain_width')} "
        "for the plain one.",
        "An honest 80% range holds near 80% of the days.",
    ]
    cut = len(rows) * 2 // 3
    if cut:
        lines.append(
            f"Earlier part {_share(rows[:cut], 'inside')} | "
            f"recent part {_share(rows[cut:], 'inside')}."
        )
    if len(rows) < data["asked"]:
        lines.append(_not_done(data).strip())
    seen = sum(row["ts"] <= data["trained_until"] for row in rows)
    if seen:
        lines.append(
            f"{seen} of the {len(rows)} earlier days are before 2025-08-02, when the model may "
            "have been trained on these same prices, so its record there can look too good."
        )
    return lines


def _not_done(data: dict) -> str:
    """Why earlier days are missing, each reason with its own count."""
    missing = data["asked"] - len(data["record"])
    if not missing:
        return ""
    late = missing - data["skipped"]
    why = [f"{data['skipped']} gave a price of zero or less"] if data["skipped"] else []
    why += [f"the time ran out before the other {late}"] if late else []
    return (
        f" {data['asked']} earlier days were asked and {len(data['record'])} done; "
        f"{' and '.join(why)}."
    )


def _width(rows: list[dict], key: str) -> str:
    return f"{np.mean([row[key] for row in rows]):.1%}"


def render(data: dict) -> str:
    last, found = data["last_close"], data["range"]
    lines = [
        f"Forecast: {data['symbol']}, the next {data['days']} daily bars after "
        f"{day(data['bars_to'])} (close {price(last)}). {data['paths']} paths sampled by "
        f"{data['model']} from the last {data['context']} bars. UTC days with extended "
        "hours; stock lists hold survivors only.",
    ]
    if data["bars_note"]:
        lines.append(data["bars_note"])
    lines += data["bars_faults"]
    lines.append("Day: middle (80% range), then the same as a change from the last close.")
    for step in _steps(data["days"]):
        low, middle, high = (found[k][step] for k in ("low", "middle", "high"))
        lines.append(
            f"{step + 1} {day(data['dates'][step])}: {price(middle)} ({price(low)} to "
            f"{price(high)}); {pct(middle / last - 1, 1)} ({pct(low / last - 1, 1)} to "
            f"{pct(high / last - 1, 1)})"
        )
    lines += _record_lines(data)
    lines.append(
        "A range is not a trade: no entry, no exit, and no commission in these figures. Dates skip "
        "weekends for stocks but not holidays."
    )
    if contracts := contract_note(data["symbol"], None, file_source(data["bars_note"])):
        lines.append(contracts)
    lines.append(f"{data['recorded']} Seed {data['seed']}, {data['seconds']:.0f} s.")
    return "\n".join(lines)
