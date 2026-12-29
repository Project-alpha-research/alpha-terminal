"""What is behind the trend number of one market: its six speeds, and how many signals they are.

The owner asks "What is behind the trend number of SPY?" and the assistant prints
`signal_parts("SPY")`.

Why it is built this way: Home shows one number, and six speeds that agree look like six reasons
although they read one price. The figures are those of `home.trend_parts`; this module loads the
bars and says the figures in words. Nothing is tested and nothing is picked, so no run is recorded.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.engine.clean import contract_note
from alpha_terminal.home.trend import FORECAST_CAP, WARMUP_BARS
from alpha_terminal.home.trend_parts import Parts, parts
from alpha_terminal.setup_lab.load import SetupLabError, call_text, load_bars
from alpha_terminal.setup_lab.report import DAYS_AND_SURVIVORS
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import Reading

# `parts` measures no correlation on fewer days with all six speeds: it counts them as one signal.
MIN_CORRELATION_DAYS = 3
COLUMNS = (
    f"speed | gap in usual daily moves | x scale | forecast | cut at {FORECAST_CAP:.0f} on | "
    "weight | adds"
)


def _figures(symbol: str, found: Parts, days: int) -> dict:
    """The figures behind the text; `days` is how many days have all six speeds."""
    speeds = [
        {"speed": name, **row, "capped_days": float(found.capped_days[name])}
        for name, row in found.table.to_dict("index").items()
    ]
    measured = days >= MIN_CORRELATION_DAYS
    return {
        "symbol": symbol,
        "day": found.day.strftime("%Y-%m-%d"),
        "forecast": found.forecast,
        "speeds": speeds,
        "multiplier": found.multiplier,
        "estimated": found.estimated if measured else None,
        "separate": found.separate if measured else None,
        "correlation_days": days,
        "against": [s["speed"] for s in speeds if s["forecast"] * found.forecast < 0],
    }


def _speed_line(speed: dict) -> str:
    # The "z" in a format shows a tiny negative number as +0.0 and not as -0.0.
    return " | ".join(
        [
            speed["speed"],
            f"{speed['gap']:+z.2f}",
            f"{speed['scale']:g}",
            f"{speed['forecast']:+z.1f}",
            f"{speed['capped_days']:.0%} of days",
            f"1/{round(1 / speed['weight'])}",
            f"{speed['adds']:+z.2f}",
        ]
    )


def _signal_lines(data: dict) -> list[str]:
    used = f"Home multiplies the average by {data['multiplier']:.1f}."
    if data["separate"] is None:
        lines = [f"Too few days to say how many separate signals these six speeds are. {used}"]
    else:
        lines = [
            f"These six speeds behave like about {data['separate']:.1f} separate signals: they all "
            f"read one price (correlations over {data['correlation_days']:,} days).",
            f"{used} The correlations up to this day would give {data['estimated']:.2f}. "
            "Home does not use it.",
        ]
    if len(against := data["against"]) >= 2:
        named = f"{', '.join(against[:-1])} and {against[-1]}"
        lines.append(f"Speeds {named} point {'down' if data['forecast'] > 0 else 'up'}.")
    return lines


def _text(data: dict, note: str, contracts: str) -> str:
    total = f"{data['forecast']:+z.2f}"
    cap = f"{FORECAST_CAP:.0f}"
    lines = [
        f"{data['symbol']}, {data['day']}: trend forecast {total}, on a scale from -{cap} (strong "
        f"fall) to +{cap} (strong rise); each speed is scaled so that its usual size is about 10.",
        COLUMNS,
        *(_speed_line(speed) for speed in data["speeds"]),
        f"Sum of the last column, the forecast: {total}",
        *_signal_lines(data),
        "This is a reading of one day, not a test. No cost is in it.",
        "Our version of the trend rule in Carver's Systematic Trading, with its fixed scales.",
        " ".join(s for s in (DAYS_AND_SURVIVORS, note, contracts) if s),
    ]
    return "\n".join(lines)


def signal_parts(symbol: str, *, my_data: bool = False) -> Reading:
    """The trend number Home shows for `symbol`, one line a speed; print the answer.

    With `my_data=True` the bars are those of the owner's file of that name in My Data.
    """
    try:
        call = call_text(signal_parts, symbol, my_data=True)
        bars = load_bars(symbol, my_data=my_data, call=call)
    except (TerminalApiError, SetupLabError) as error:
        return Reading(str(error), {})
    close = pd.Series(bars["close"].to_numpy(), pd.to_datetime(bars["ts"], unit="s"))
    found = parts(close)
    if found is None:
        need = f"the slowest speed needs {WARMUP_BARS}."
        note = bars.attrs["note"]
        return Reading(f"{symbol} has {len(close)} daily bars; {need} {note}".rstrip(), {})
    data = _figures(symbol, found, len(close) - WARMUP_BARS + 1)
    return Reading(_text(data, bars.attrs["note"], contract_note(symbol, bars)), data)
