"""What a market did inside its New York days: the text and the tables behind it.

Example prompt: "How wide is SPY's first half hour compared with its whole day?"

    from alpha_terminal.intraday.report import day_sessions
    print(day_sessions("SPY", "30m"))

Why it is built this way: a daily bar here is a UTC day and holds trades before and after the
session, so "where did it open today" needs the hours of the exchange. This call only describes the
sessions that are over. It tests nothing, so it writes no ledger row and adds no try. The session
that is still running is told and counts nowhere: half a day would make every day look small.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from alpha_terminal.engine.clean import contract_note, file_source
from alpha_terminal.intraday.hours import NEW_YORK, OPEN, close_of, is_session
from alpha_terminal.intraday.load import COLUMNS, IntradayError, load_intraday
from alpha_terminal.intraday.sessions import day_table, session_faults, sessions
from alpha_terminal.setup_lab.load import call_text, from_file, line_of, with_hint
from alpha_terminal.sizing.position import _price
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading

MOST_LINES = 10  # keeps the text below 3,000 characters
CLOCK = "Times are New York time; the clock change is taken in."
NEW_YORK_HOURS = "The hours of the New York stock exchange, on its trading days."
FULL_HOURS = (
    "One-hour bars begin on the full hour, so the bar of 09:00 is left out and "
    "a session begins at 10:00 here. Use 30m for the exact open."
)


def hours_lines(symbol: str, timeframe: str) -> list[str]:
    """What must be said of the hours: for a market with its own hours, and for one-hour bars."""
    elsewhere = "/" in symbol or symbol.upper().endswith((".F", ".UK"))
    return [NEW_YORK_HOURS] * elsewhere + [FULL_HOURS] * (timeframe == "1h")


def running_session(now: datetime) -> date | None:
    """The New York day whose session is open at `now`."""
    local = pd.Timestamp(now).tz_convert(NEW_YORK)
    day = local.date()
    return day if is_session(day) and OPEN <= local.time() < close_of(day) else None


def _table(marked: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """`day_table` with what stood at the session's end: VWAP, opening range, and the night."""
    table = day_table(marked, timeframe)
    ends = marked[marked["last"]].set_index("day")[["vwap", "range_high", "range_low"]]
    incomplete = table.attrs["incomplete"]
    table = table.join(ends)
    table["night_pct"] = 100 * (table["open"] / table["prior_close"] - 1)
    table.attrs["incomplete"] = incomplete
    return table


def _figures(table: pd.DataFrame) -> dict:
    """Means and counts over all whole sessions; None where no session has the value."""
    ranged = table.dropna(subset=["range_high"])
    traded = table.dropna(subset=["vwap"])
    edge = ranged["high"].le(ranged["range_high"]) | ranged["low"].ge(ranged["range_low"])
    size = 100 * (ranged["range_high"] - ranged["range_low"]) / ranged["open"]
    whole = 100 * (ranged["high"] - ranged["low"]) / ranged["open"]
    return {
        "sessions": len(table),
        "incomplete": table.attrs["incomplete"],
        "ranged": len(ranged),
        "range_pct": float(size.mean()) if len(ranged) else None,
        "day_pct": float(whole.mean()) if len(ranged) else None,
        "edge_inside": int(edge.sum()) if len(ranged) else None,
        "traded": len(traded),
        "above_vwap": int(traded["close"].gt(traded["vwap"]).sum()) if len(traded) else None,
    }


def _day_line(day: date, row: pd.Series) -> str:
    parts = [f"{name} {_price(row[name])}" for name in ("open", "high", "low", "close")]
    if pd.notna(row["vwap"]):
        parts.append(f"VWAP {_price(row['vwap'])}")
    if pd.notna(row["range_high"]):
        parts.append(f"opening range {_price(row['range_low'])} to {_price(row['range_high'])}")
    night = "unknown" if pd.isna(row["night_pct"]) else f"{row['night_pct']:+.2f}%"
    return f"{day}: {', '.join(parts)}, night {night}."


def _all_lines(figures: dict, opening: int) -> list[str]:
    if not figures["ranged"]:
        lines = [f"No session is long enough for an opening range of {opening} minutes."]
    else:
        lines = [
            f"Mean size over {figures['ranged']:,} sessions, in percent of the open: opening range "
            f"{figures['range_pct']:.2f}%, whole day {figures['day_pct']:.2f}%.",
            "The day's high or its low lay inside the opening range on "
            f"{figures['edge_inside']:,} of {figures['ranged']:,} sessions.",
        ]
    if figures["traded"]:
        lines.append(
            "Sessions that closed above their VWAP: "
            f"{figures['above_vwap']:,} of {figures['traded']:,}."
        )
    else:
        lines.append("The bars hold no volume, so there is no VWAP.")
    return lines


def _day_lines(table: pd.DataFrame, days: int, opening: int, timeframe: str) -> list[str]:
    shown = table.tail(max(0, min(int(days), MOST_LINES, len(table))))
    if shown.empty:
        return []
    begin = "10:00" if timeframe == "1h" else "09:30"
    lines = [
        f"The newest {len(shown)}. Opening range: the first {opening} minutes from {begin}. "
        f"Night: from the close before to the price at {begin}."
    ]
    lines += [_day_line(day, row) for day, row in shown.iterrows()]
    if min(days, len(table)) > len(shown):
        lines.append(f"Only the newest {len(shown)} are shown; all are in .data['days'].")
    return lines


def day_sessions(
    symbol: str,
    timeframe: str = "30m",
    opening: int = 30,
    days: int = 5,
    *,
    my_data: bool = False,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> Reading:
    """The New York sessions of `symbol`: open, opening range, VWAP and night, and their averages.

    `opening` is the length of the opening range in minutes and `days` the number of sessions with
    a line of their own. `data["bars"]` holds the marked bars and `data["days"]` one row a session.
    Bars can be 5m, 15m, 30m or 1h long; the first read of a market takes up to 20 seconds.
    With `my_data=True` they are those of the owner's file of that name in My Data.
    """
    now = now or datetime.now(UTC)
    try:
        # A length that does not fit is told before ten years of bars are read for it.
        sessions(pd.DataFrame([[0, 1.0, 1.0, 1.0, 1.0, 0.0]], columns=COLUMNS), timeframe, opening)
    except IntradayError as error:
        return Reading(str(error), {})
    try:
        bars = load_intraday(symbol, timeframe, my_data=my_data, api=api, now=now)
    except (IntradayError, TerminalApiError) as error:
        asked = {"timeframe": timeframe, "opening": opening, "days": days}
        own_call = call_text(day_sessions, symbol, **asked, my_data=True)
        return Reading(with_hint(error, symbol, my_data, own_call), {})
    marked = sessions(bars, timeframe, opening)
    running = running_session(now)
    if from_file(symbol, my_data) and running not in set(marked["day"]):
        running = None  # a file can end long ago, and then no session of it is running
    over = marked[marked["day"] != running]
    table = _table(over, timeframe)
    figures = _figures(table)
    lines = [f"{symbol}: {bars.attrs['note']}", *hours_lines(symbol, timeframe)]
    if contracts := contract_note(symbol, None, file_source(line_of([symbol], my_data))):
        lines.append(contracts)
    counted = f"{figures['sessions']:,} whole sessions, {figures['incomplete']:,} incomplete"
    lines.append(f"{counted} (without their first or last bar, left out).")
    if running:
        lines.append(f"The session of {running} is still running, so it is not counted.")
    if table.empty:
        lines.append("No whole session lies in these bars, so there is nothing to average.")
    else:
        lines += [*_day_lines(table, days, opening, timeframe), *_all_lines(figures, opening)]
    lines += [CLOCK, *session_faults(over)]
    return Reading("\n".join(lines), {**figures, "bars": marked, "days": table})
