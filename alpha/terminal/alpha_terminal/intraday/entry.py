"""Three entries for the same signals of a recorded run, with the signals that were missed.

Example prompt: "Would a 1-hour pullback entry have been better for run 12?"

    from alpha_terminal.intraday.entry import entry_timing
    print(entry_timing(12))
    print(entry_timing(12, "1h", wait=6))

Why it is built this way: a daily backtest enters at the first price of a UTC day, which for a stock
is a trade in the night. So the run's own entry stands beside the first price of the session that
follows, and beside a pullback inside it (`timing.pullback`). A pullback always looks better when
the signals that never came back are forgotten, so all three rows hold the same signals and a missed
one counts 0. The exit stays the run's own, so only the entry differs.

The two other entry prices are settings that the owner may keep, so each look adds two tries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import row_source
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    raw_trades,
    record_look,
)
from alpha_terminal.intraday.load import MINUTES, IntradayError, load_intraday
from alpha_terminal.intraday.sessions import sessions
from alpha_terminal.intraday.timing import Signal, compare, result_pct
from alpha_terminal.setup_lab.blocks import DAY_SECONDS, mean_range
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day

SAME_PRICE = 1e-9
# A daily bar and the shorter bars of its day may differ a little; after a split they do a lot.
FITS = 0.02
RULE = (
    "Pullback rule: after the first price, wait for the first completed bar that closes lower than "
    "the bar before it (higher for a short), then enter at the open of the next bar. The exit "
    "stays the run's own."
)
SPREAD = (
    "The first price and the pullback are the opens of bars; the difference between bid and ask is "
    "not counted."
)


def _all_day(symbol: str) -> bool:
    """A coin, a currency or a future has no New York session; London keeps other hours."""
    return "/" in symbol or symbol.upper().endswith((".F", ".UK"))


def _default_wait(symbol: str, timeframe: str) -> int:
    """One day of bars: the session's 6.5 hours, or 24 hours."""
    return (1440 if _all_day(symbol) else 390) // MINUTES[timeframe]


def _moment(price: float, opened: float, closed: float, start: int) -> int | None:
    """When the run traded at `price`: the bar's start, its end, or None for a price inside it."""
    if math.isclose(price, opened, rel_tol=SAME_PRICE):
        return start
    return start + DAY_SECONDS if math.isclose(price, closed, rel_tol=SAME_PRICE) else None


def _signals(rec: Recorded) -> tuple[list[tuple[Signal, int, int]], int]:
    """Each trade with an exact time and the days of its two bars, and how many have none."""
    trades, bars = raw_trades(rec)
    ts, opens, closes = (bars[c].to_numpy() for c in ("ts", "open", "close"))
    found, inside = [], 0
    for t in trades:
        i, j = t._entry_i, t._exit_i  # type: ignore[attr-defined]
        entered = _moment(t.entry_price, opens[i], closes[i], int(ts[i]))
        left = _moment(t.exit_price, opens[j], closes[j], int(ts[j]))
        if entered is None or left is None:
            inside += 1
            continue
        side = 1 if t.direction == "long" else -1
        signal = Signal(entered, left, float(t.entry_price), float(t.exit_price), side)
        found.append((signal, int(ts[i]), int(ts[j])))
    return found, inside


def _fitting(found: Sequence[tuple[Signal, int, int]], bars: pd.DataFrame) -> list[Signal]:
    """The signals whose two prices lie in the range of the shorter bars of the same UTC days.

    The run keeps the prices of the day it was made, and these bars are of today: after a split the
    two are on different levels, and their difference would be read as a gain.
    """
    by_day = bars.groupby(bars["ts"] // DAY_SECONDS)
    low, high = (1 - FITS) * by_day["low"].min(), (1 + FITS) * by_day["high"].max()

    def fits(price: float, start: int) -> bool:
        at = start // DAY_SECONDS
        return at in low.index and low[at] <= price <= high[at]

    return [s for s, i, j in found if fits(s.entry, i) and fits(s.exit, j)]


def _at_first_price(signals: list[Signal], kept: pd.DataFrame) -> list[tuple[Signal, Signal]]:
    """Each signal with its copy that enters at the first kept bar; without those over before it."""
    ts, opens = kept["ts"].to_numpy(), kept["open"].to_numpy()
    pairs = []
    for s in signals:
        i = int(np.searchsorted(ts, s.entry_ts, side="left"))
        if i < len(ts) and ts[i] < s.exit_ts:
            pairs.append((s, Signal(int(ts[i]), s.exit_ts, float(opens[i]), s.exit, s.side)))
    return pairs


def _entry(count: int, filled: int, per_signal: float, per_filled: float | None) -> dict:
    return {
        "signals": count,
        "filled": filled,
        "missed": count - filled,
        "per_signal": per_signal,
        "per_filled": per_filled,
    }


def _figures(pairs: list[tuple[Signal, Signal]], kept: pd.DataFrame, wait: int, pct: float) -> dict:
    """All three entries for the same signals, and the difference per signal."""
    count = len(pairs)
    own = float(np.mean([result_pct(s, s.entry, pct) for s, _ in pairs]))
    found = compare([first for _, first in pairs], kept, wait, pct)
    first, filled = found["first_all"], found["filled"]
    entered = np.array([s.entry_ts for s, _ in pairs])
    held = np.median([(s.exit_ts - s.entry_ts) / DAY_SECONDS for s, _ in pairs])
    days = 7 * max(1, math.ceil(held / 7))
    difference = np.array(found["differences"])
    seed = f"entry-timing|{wait}|{count}"
    limits, blocks = mean_range(entered, difference, days, seed)
    recent = entered >= entered.min() + (entered.max() - entered.min()) * 2 / 3
    parts = {
        name: {"n": int(mask.sum()), "mean": float(difference[mask].mean()) if mask.any() else None}
        for name, mask in (("earlier", ~recent), ("recent", recent))
    }
    return {
        "own": _entry(count, count, own, own),
        "first": _entry(count, count, first, first),
        "pullback": _entry(count, filled, found["pullback_all"], found["pullback_of_filled"]),
        "first_of_missed": found["first_of_missed"],
        "first_of_filled": found["first_of_filled"],
        "hours_waited": found["hours_waited"],
        "difference": {
            "mean": float(difference.mean()),
            "range": limits,
            "blocks": blocks,
            "block_days": days,
            **parts,
        },
    }


def _percent(value: float | None) -> str:
    # Rounded first, so that -0.0 is not shown as a loss.
    return "none" if value is None else f"{round(value, 2) + 0.0:+.2f}%"


def _counted(number: int) -> str:
    return "1 signal" if number == 1 else f"{number} signals"


def _entry_line(name: str, row: dict) -> str:
    return (
        f"{name}: {_counted(row['signals'])}, {row['filled']} filled, {row['missed']} missed; "
        f"mean {_percent(row['per_signal'])} per signal, {_percent(row['per_filled'])} per filled "
        "trade."
    )


def _missed_line(data: dict) -> str:
    row = data["pullback"]
    if not row["missed"]:
        return f"None was missed: {row['filled']} of {_counted(row['signals'])} came back."
    line = (
        f"{row['missed']} of {row['signals']} signals never came back. At the first price they "
        f"gave {_percent(data['first_of_missed'])} on average"
    )
    others = data["first_of_filled"]
    return f"{line}." if others is None else f"{line}, the others {_percent(others)}."


def _difference_lines(row: dict) -> list[str]:
    weeks = row["block_days"] // 7
    blocks = (
        f"{row['blocks']} {'block' if row['blocks'] == 1 else 'blocks'} of "
        f"{weeks} {'week' if weeks == 1 else 'weeks'}"
    )
    if row["range"] is None:
        spread = f"all entries lie in {blocks}, so there is no range"
    else:
        low, high = row["range"]
        spread = (
            f"95% range {_percent(low)} to {_percent(high)}, from {blocks}; "
            "with few blocks the true range is wider"
        )
    earlier, recent = row["earlier"], row["recent"]
    return [
        f"Pullback less first price, per signal: {_percent(row['mean'])} ({spread}).",
        f"Earlier two thirds of the time: {_percent(earlier['mean'])} ({_counted(earlier['n'])}); "
        f"last third: {_percent(recent['mean'])} "
        f"({_counted(recent['n'])}).",
    ]


def _table_lines(data: dict, symbol: str, timeframe: str) -> list[str]:
    if _all_day(symbol):
        first = f"First {timeframe} price after it"
    else:
        first = f"First price of the session ({'10:00' if timeframe == '1h' else '09:30'})"
    own = "The run's own entry"
    if not _all_day(symbol):
        own += " (at the start of a UTC day this is a trade outside the session)"
    lines = [
        _entry_line(own, data["own"]),
        _entry_line(first, data["first"]),
        _entry_line("Pullback", data["pullback"]),
        "A missed signal counts as 0 in the mean per signal. Results are in percent of the entry "
        "price.",
        _missed_line(data),
    ]
    if data["hours_waited"] is not None:
        lines.append(f"The median wait of the filled ones, in hours: {data['hours_waited']:g}.")
    return [*lines, *_difference_lines(data["difference"])]


def _left_out(data: dict, timeframe: str) -> list[str]:
    """One counted line for each kind of trade that is not in the three rows."""

    def trades(n: int, one: str, more: str) -> str:
        return f"{n} trade {one}" if n == 1 else f"{n} trades {more}"

    lines = []
    if n := data["inside_bar"]:
        text = trades(n, "enters or leaves", "enter or leave")
        lines.append(f"{text} at a price inside its bar, so the time is not known: left out.")
    if n := data["not_fitting"]:
        text = trades(n, "does not fit", "do not fit")
        lines.append(
            f"{text} the prices of the {timeframe} bars of its days, as after a split: left out. "
            "Run the test again to have both on today's prices."
        )
    if n := data["over_before"]:
        text = trades(n, "was over", "were over")
        lines.append(f"{text} before the session began: left out of all three.")
    return lines


def _look(
    rec: Recorded, timeframe: str, wait: int, api: TerminalApi | None, now: datetime
) -> tuple[list[str], dict]:
    symbol, _ = rec.market
    found, inside = _signals(rec)
    if not found and not inside:
        raise RecordedError(f"Run {rec.run} has no trades, so there is no entry to look at.")
    bars = load_intraday(symbol, timeframe, api=api, now=now)
    kept = bars
    if not _all_day(symbol):
        kept = bars[sessions(bars, timeframe, 60)["regular"].to_numpy()].reset_index(drop=True)
    if kept.empty:
        raise IntradayError(f"The {timeframe} bars of {symbol} hold no New York session.")
    begun, ended = int(kept["ts"].iloc[0]), int(kept["ts"].iloc[-1]) + DAY_SECONDS
    covered = [f for f in found if begun <= f[0].entry_ts and f[0].exit_ts <= ended]
    fitting = _fitting(covered, bars)
    pairs = _at_first_price(fitting, kept)
    data = {
        "timeframe": timeframe,
        "wait": wait,
        "trades": len(found) + inside,
        "covered": len(covered),
        "inside_bar": inside,
        "not_fitting": len(covered) - len(fitting),
        "over_before": len(fitting) - len(pairs),
    }
    lines = [
        f"{len(covered)} of {len(found)} signals lie inside the {timeframe} bars, "
        f"which begin on {day(begun)}.",
        *_left_out(data, timeframe),
    ]
    if pairs:
        data |= _figures(pairs, kept, wait, rec.cost_pct)
        data["signals"] = [
            {
                "entry_ts": s.entry_ts,
                "exit_ts": s.exit_ts,
                "side": s.side,
                "first_ts": first.entry_ts,
                "first_price": first.entry,
            }
            for s, first in pairs
        ]
        lines += [RULE, f"It waits at most {wait} bars.", *_table_lines(data, symbol, timeframe)]
        lines.append(SPREAD)
    return lines, data


def entry_timing(
    run: int,
    timeframe: str = "30m",
    wait: int | None = None,
    *,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> Reading:
    """The run's own entry, the first price of the session and a pullback, for the same signals.

    `run` is the number of a recorded backtest on daily bars, `timeframe` the bars of the pullback
    (5m, 15m, 30m or 1h) and `wait` the bars it is waited for (one day when it is left out). A look
    with figures writes one ledger row and adds two tries.
    """
    try:
        rec = load_run(run)
        symbol, frame = rec.market
        if frame.lower() != "1d":
            raise RecordedError(
                f"Run {run} uses {frame} bars. This look needs a run on daily bars."
            )
        if timeframe not in MINUTES:
            raise IntradayError(f"Bars can be {', '.join(MINUTES)} long, not {timeframe}.")
        wait = _default_wait(symbol, timeframe) if wait is None else wait
        if isinstance(wait, bool) or not isinstance(wait, int) or wait < 2:
            raise IntradayError("wait= must be a whole number of 2 or more bars.")
        lines, data = _look(rec, timeframe, wait, api, now or datetime.now(UTC))
        if row_source(rec.row).startswith("My Data file"):
            lines.append(f"The run is on a My Data file, and the {timeframe} bars are LSE's.")
    except (RecordedError, IntradayError, TerminalApiError) as error:
        return Reading(str(error), {})
    if "own" in data:
        settings = {"timeframe": timeframe, "wait": wait}
        lines.append(record_look(rec.row, "entry_timing", settings, variants=2))
        lines.append("Another timeframe or another wait is a new look and adds its own tries.")
    return Reading("\n".join([rec.headline(), *lines, SURVIVORS]), data)
