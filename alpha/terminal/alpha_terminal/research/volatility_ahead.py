"""How much will a market move in the next days? The size of moves, never their direction.

Example prompt: "How much will SPY move in the next ten days?"

Why it is built this way: the size of moves can be forecast far better than their direction, and a
stop or a position size needs it. The four forecasts and their score are in `vol_ahead`; this module
reads the bars, writes the sentences and records the look. All four are shown, and the one with the
lowest loss on earlier days leads, with a sentence on what picking it does. No rule is tested, so
the ledger row holds no try.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note, file_source
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.research.correlations import read_closes
from alpha_terminal.research.vol_ahead import (
    WAYS,
    came,
    garch_ahead,
    long_ahead,
    month_ahead,
    score,
    weighted_ahead,
)
from alpha_terminal.setup_lab.load import call_text, line_of, offer
from alpha_terminal.setup_lab.study import SetupLabResult, look_key, record
from alpha_terminal.sizing.position import _price
from alpha_terminal.text import cut, day, table

KIND = "market_study"
MOST_DAYS = 21
LEAST_MOVES = 1000
FOR_A_RANGE = 30
ACCOUNT = 5000
NAME, REASON = 16, 200  # characters in the text
WORDS = {
    "long": "average of all days so far",
    "month": "last month goes on",
    "weighted": "newer days count more",
    "garch": "GARCH",
}
PICKED = (
    "The lowest loss was picked after looking at four, so its lead looks a little better than it "
    "is."
)
LAST_LINE = (
    "No direction is forecast. Days are UTC days, stocks with their extended hours; prices leave "
    "out dividends."
)


def _sentence(text: str) -> SetupLabResult:
    return SetupLabResult(text=text, data={})


def _larger(moves: np.ndarray, ahead: np.ndarray, rows: np.ndarray, days: int) -> float | None:
    """How often the market went further, up or down, than this forecast had said."""
    if not len(rows):
        return None
    went = [abs(moves[i + 1 : i + 1 + days].sum()) > math.sqrt(ahead[i]) for i in rows]
    return float(np.mean(went))


def _figures(symbol: str, bars: pd.DataFrame, days: int) -> dict:
    close, ts = bars["close"].to_numpy(dtype=float), bars["ts"].to_numpy(dtype=np.int64)
    moves = np.diff(np.log(close))
    garch, unsettled = garch_ahead(moves, days)
    ahead = {
        "long": long_ahead(moves, days),
        "month": month_ahead(moves, days),
        "weighted": weighted_ahead(moves, days),
        "garch": garch,
    }
    scored = score(ahead, came(moves, days), days, f"volatility-ahead:{symbol}:{days}")
    # GARCH has no forecast when no yearly fit settled; the other three stand without it.
    now = {way: 100 * math.sqrt(line[-1]) for way, line in ahead.items() if np.isfinite(line[-1])}
    ways, rows = scored["ways"], scored["rows"]
    best = min(ways, key=lambda way: ways[way]["loss"]) if ways else "long"
    return {
        "symbol": symbol,
        "days": days,
        "bars_from": int(ts[0]),
        "bars_to": int(ts[-1]),
        "bar_count": len(bars),
        "commission_pct": 0.0,
        "commission_from": "not used",
        "warmup": 0,
        "seed": 0,
        "notes": [],
        "close": float(close[-1]),
        "now": now,
        "best": best,
        "ways": ways,
        "count": scored["count"],
        # Move i ends at bar i + 1.
        "scored": [int(ts[rows[0] + 1]), int(ts[rows[-1] + 1])] if len(rows) else None,
        "unsettled": unsettled,
        "larger": {way: _larger(moves, line, rows, days) for way, line in ahead.items()},
    }


# --- the text -------------------------------------------------------------------------------------


def _next(days: int) -> str:
    return "next day" if days == 1 else f"next {days} days"


def _trading_days(days: int) -> str:
    return f"{days} trading {'day' if days == 1 else 'days'}"


def _way_rows(data: Mapping) -> list[list[str]]:
    rows = []
    for way in WAYS:
        now = data["now"].get(way)
        shown = [WORDS[way], "none" if now is None else f"{now:.1f}%"]
        if way in data["ways"]:
            one = data["ways"][way]
            gap = "-" if way == "long" else f"{one['gap']:+z.3f}"
            if way != "long" and one["range"] is not None:
                gap += f" ({one['range'][0]:+z.3f} to {one['range'][1]:+z.3f})"
            shown += [f"{one['loss']:.3f}", f"{100 * one['miss']:.0f}%", gap]
        rows.append(shown)
    return rows


def _score_lines(data: Mapping) -> list[str]:
    head = ["Way", f"{_next(data['days'])}"]
    if not data["ways"]:
        return [
            table([head, *_way_rows(data)]),
            "No earlier day has all four forecasts, so they cannot be scored.",
        ]
    head += ["mean loss", "middle miss", "nearer than the average of all days by (95% range)"]
    first, last = data["scored"]
    lines = [
        table([head, *_way_rows(data)]),
        f"Scored on {data['count']:,} earlier forecasts, {_trading_days(data['days'])} apart, "
        f"{day(first)} to {day(last)}.",
        "Lower loss is nearer. A range that holds 0 cannot be told apart from the plain average.",
    ]
    if data["count"] < FOR_A_RANGE:
        lines.append(f"Fewer than {FOR_A_RANGE} scored forecasts: no range.")
    return lines


def _larger_line(data: Mapping) -> str:
    best = data["best"]
    share, plain = data["larger"][best], data["larger"]["long"]
    if share is None:
        return ""
    said = (
        f"In {data['count']:,} earlier periods the move was larger than its forecast in "
        f"{100 * share:.0f}% (for moves like a bell curve it would be 32%)"
    )
    if best != "long":
        said += f"; larger than that of the average of all days in {100 * plain:.0f}%"
    return f"{said}. A period is {_trading_days(data['days'])}."


def _forecast_lines(data: Mapping) -> list[str]:
    best, now = data["best"], data["now"]
    move = now[best]
    low, high = min(now.values()), max(now.values())
    return [
        f"The {_next(data['days'])}: a usual move of {move:.1f}% either way ({WORDS[best]}). "
        f"The {'four' if len(now) == len(WAYS) else len(now)} say between {low:.1f}% and "
        f"{high:.1f}%.",
        _larger_line(data),
    ]


def _position_lines(data: Mapping) -> list[str]:
    """A line to run, with the move as it is printed, so that a reader can check the stop."""
    entry = _price(data["close"]).replace(",", "")
    move = round(data["now"][data["best"]], 1)
    stop = _price(float(entry) * (1 - move / 100)).replace(",", "")
    return [
        "For a position, run: from alpha_terminal.sizing.position import position_size; "
        f"print(position_size({ACCOUNT}, entry={entry}, stop={stop}, risk_pct=1))",
        f"This puts the stop one usual {data['days']}-day move away. It is an example, not advice; "
        f"the account of {ACCOUNT:,} is made up.",
    ]


def _fits_line(data: Mapping) -> str:
    fits = data["unsettled"]
    said = f"{fits} yearly {'fit' if fits == 1 else 'fits'} of GARCH did not settle"
    if not fits:
        return f"{said}."
    if "garch" not in data["now"]:
        return f"{said}, so GARCH has no forecast."
    return f"{said}; the last numbers that did went on."


def _text(data: Mapping) -> str:
    lines = [
        f"{cut(data['symbol'], NAME)}: {data['bar_count']:,} days, {day(data['bars_from'])} to "
        f"{day(data['bars_to'])}.",
        *_forecast_lines(data),
        *_score_lines(data),
        _fits_line(data),
        *_position_lines(data),
        PICKED if data["ways"] else "",
        LAST_LINE,
        *data["notes"],
        data["repeat"].before(
            f"Recorded as run {data['run_id']}; no rule is tested, so it is not a try."
        )
        if data["run_id"]
        else "",
    ]
    return "\n".join(line for line in lines if line)


def volatility_ahead(symbol: str, days: int = 10, *, my_data: bool = False) -> SetupLabResult:
    """The usual size of the move of `symbol` over the next 1 to 21 trading days.

    With `my_data=True` the bars are those of the owner's file of that name in My Data.

    `from alpha_terminal.research.volatility_ahead import volatility_ahead;
    print(volatility_ahead("SPY", 10))`
    """
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= MOST_DAYS:
        return _sentence(f"Ask for 1 to {MOST_DAYS} trading days ahead; {days} is not one of them.")
    closes, unread, said = read_closes([symbol], my_data)
    if symbol in unread:
        call = call_text(volatility_ahead, symbol, days=days, my_data=True)
        hint = offer(unread, my_data, lambda _: call)
        why = f"{cut(symbol, NAME)} cannot be read: {cut(unread[symbol], REASON)}"
        return _sentence(f"{why.rstrip('.')}. {hint}" if hint else why)
    source = line_of([symbol], my_data)
    close = closes[symbol]
    bars = pd.DataFrame({"ts": close.index.as_unit("s").asi8, "close": close.to_numpy()})
    if len(bars) <= LEAST_MOVES:
        return _sentence(
            f"{cut(symbol, NAME)} has {len(bars)} daily bars; this needs more than {LEAST_MOVES}, "
            f"because GARCH learns on the years before each year. {source}".rstrip()
        )
    data = _figures(symbol, bars, days)
    data["notes"] += [
        *data_flags(bars, ())[1],
        *said,
        *filter(None, [source, contract_note(symbol, None, file_source(source))]),
    ]
    data["bars_note"] = source
    key = look_key(bars, ["volatility_ahead", symbol, days])
    same = settings_key("volatility_ahead", market=symbol, days=days)
    record(KIND, data, 0, {"symbols": [symbol], "horizon": days}, key, settings_key=same)
    return SetupLabResult(text=_text(data), data=data)
