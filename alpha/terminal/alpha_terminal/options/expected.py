"""The move that people pay for now, beside the stock's own past moves of the same length.

Example prompt: "Is this move already priced in for NVDA?"

    from alpha_terminal.options.expected import expected_move
    print(expected_move("NVDA"))
    print(expected_move("NVDA", expiry="2027-01-15"))

Why it is built this way: a call and a put at the same strike, bought together, gain when the stock
moves far enough either way, so their price is the price of a move. It is set beside the mean size
of past moves because in the model it is close to the mean size of the expected move, 0.80 of one
standard deviation (Brenner and Subrahmanyam 1988, Financial Analysts Journal 44). It is a price and
not a chance, and the text says so. Past windows overlap, so their range comes from whole blocks of
days. Reading prices tests no rule: there is no ledger row and no try.

"What must market makers buy or sell because of these options?" (dealer gamma) is not worked out
here: LSE's data does not say who holds which side.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.kept import KeptError
from alpha_terminal.kept.read import _read
from alpha_terminal.options.chain import Chain, OptionsError, straddle
from alpha_terminal.options.source import (
    Reports,
    load_chain,
    read_expiry,
    report_before,
    reports_on_disk,
    today,
)
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.setup_lab import SetupLabError, load_bars
from alpha_terminal.setup_lab.blocks import DAY_SECONDS, block_days, mean_range
from alpha_terminal.setup_lab.report import DAYS_AND_SURVIVORS
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading

WEEK = 7
YEAR_BARS = 252
LATE_BARS = 5  # days after which the library's copy is not new enough to count from
IV = "opt_atm_iv"
A_PRICE = (
    "This is what people pay for the move. It is not the chance of it, and it does not say up "
    "or down."
)
NOT_IN_IT = (
    "An option also has to earn back its price, the difference between bid and ask, and your fees; "
    "none of these is in the past moves."
)


def trading_days(
    newest: pd.Timestamp, expiry: str, is_session: Callable[[date], bool] | None = None
) -> int:
    """The weekdays after the bar of `newest` up to `expiry`, less the exchange's holidays."""
    if is_session is None:
        try:
            from alpha_terminal.intraday.hours import is_session
        except ImportError:  # a copy without the exchange's hours counts every weekday

            def is_session(day: date) -> bool:
                return True

    days = pd.bdate_range(newest.date() + timedelta(days=1), expiry)
    return sum(1 for day in days if is_session(day.date()))


def past_moves(bars: pd.DataFrame, h: int) -> pd.DataFrame:
    """Every move over `h` bars, in percent and without its sign: one row for each window.

    `begin` and `ts` are the first second of the window's first and last bar. The move goes from the
    close of the first to the close of the last, so a window never reads a later bar.
    """
    ts, close = bars["ts"].to_numpy(), bars["close"].to_numpy(dtype="float64")
    size = 100 * np.abs(close[h:] / close[: max(len(close) - h, 0)] - 1)
    return pd.DataFrame({"begin": ts[: len(size)], "ts": ts[h:], "size": size})


def holds_report(
    moves: pd.DataFrame, taken: Sequence[tuple[pd.Timestamp, pd.Timestamp]]
) -> tuple[np.ndarray, np.ndarray]:
    """For each window: did the SEC take a report after its first close and up to its last?

    The second answer is True where nobody can say, because a report whose time was not read may
    lie on either side of a close.
    """
    first, last = (moves[c].to_numpy()[:, None] + DAY_SECONDS for c in ("begin", "ts"))
    early, late = np.array([[t.timestamp() for t in span] for span in taken]).T
    holds = ((early > first) & (late <= last)).any(axis=1)
    may = ((late > first) & (early <= last)).any(axis=1)
    return holds, may & ~holds


def _by_report(moves: pd.DataFrame, reports: Reports) -> dict:
    """The windows with and without a report.

    `unknown` counts those outside the days that the list covers, and those at whose edge a report
    lies whose time was not read.
    """

    def part(rows: pd.DataFrame) -> dict:
        mean = float(rows["size"].mean()) if len(rows) else None
        return {"windows": len(rows), "mean": mean}

    begin, end = (moves[c].to_numpy() + DAY_SECONDS for c in ("begin", "ts"))
    holds, unsure = holds_report(moves, reports.taken)
    told = begin >= reports.known_from.timestamp()
    told &= (end <= reports.known_until.timestamp()) & ~unsure
    return {
        "with": part(moves[told & holds]),
        "without": part(moves[told & ~holds]),
        "unknown": int((~told).sum()),
    }


def _bars(symbol: str, api: TerminalApi, now: datetime) -> pd.DataFrame:
    """The daily bars from the library, or from LSE when the library has none that are new."""
    try:
        held = stored_bars(symbol)
    except BarsStoreError:
        return load_bars(symbol, api=api, now=now)
    if now.timestamp() - (held["ts"].iloc[-1] + DAY_SECONDS) <= LATE_BARS * DAY_SECONDS:
        return held
    try:
        return load_bars(symbol, api=api, now=now)
    except (SetupLabError, TerminalApiError):
        return held


def _past(symbol: str, bars: pd.DataFrame, expiry: str, priced: float | None) -> dict:
    newest = pd.Timestamp(int(bars["ts"].iloc[-1]), unit="s")
    h = trading_days(newest, expiry)
    if h == 0:
        raise SetupLabError(f"no trading day lies between its newest bar and {expiry}.")
    moves = past_moves(bars, h)
    if len(moves) < 2:
        raise SetupLabError(f"its bars hold fewer than 2 windows of {h} trading days.")
    size = moves["size"].to_numpy()
    seed = f"expected-move|{symbol}|{h}"
    days = block_days(h)
    limits, blocks = mean_range(moves["ts"].to_numpy(), size, days, seed)
    year = past_moves(bars.tail(YEAR_BARS), h)["size"]
    reports = reports_on_disk(symbol)
    return {
        "h": h,
        "from": f"{pd.Timestamp(int(bars['ts'].iloc[0]), unit='s'):%Y-%m-%d}",
        "to": f"{newest:%Y-%m-%d}",
        "windows": len(moves),
        "separate": (len(bars) - 1) // h,
        "mean": float(size.mean()),
        "median": float(np.median(size)),
        "one_in_ten": float(np.percentile(size, 90)),
        "range": limits,
        "blocks": blocks,
        "block_days": days,
        "larger": None if priced is None else int((size > priced).sum()),
        "last_year": float(year.mean()) if len(year) else None,
        "last_year_windows": len(year),
        "reports": None if reports is None else _by_report(moves, reports),
        "moves": moves,
        "bars_faults": data_flags(bars, ())[1],
    }


def _expiry(chain: Chain, now: datetime) -> str:
    """The first expiry at least a week away with a usable pair, else the first one listed."""
    first = f"{today(now) + timedelta(days=WEEK)}"
    listed = sorted(e for e in chain.table["expiry"].unique() if e >= first)
    if not listed:
        raise OptionsError(f"LSE lists no option of {chain.symbol} that expires after {first}.")
    for expiry in listed:
        try:
            straddle(chain, expiry)
        except OptionsError:
            continue
        return expiry
    return listed[0]


def _priced(chain: Chain, expiry: str) -> dict:
    strike, both = straddle(chain, expiry)
    rows = chain.table[chain.table["expiry"].eq(expiry)]
    closest = min(rows["strike"], key=lambda k: (abs(k - chain.spot), k))
    pair = rows[rows["strike"].eq(strike) & rows["why_not"].eq("")].groupby("kind").last()
    return {
        "expiry": expiry,
        "strike": strike,
        "closest": float(closest),
        "both": both,
        "stock": chain.spot,
        "pct": 100 * both / chain.spot,
        "below": strike - both,
        "above": strike + both,
        "call_at": pair.loc["call", "traded"],
        "put_at": pair.loc["put", "traded"],
    }


def _priced_lines(symbol: str, row: dict) -> list[str]:
    call_at, put_at = row["call_at"], row["put_at"]
    lines = [
        f"{symbol} at {row['stock']:,.2f}: a call and a put at {row['strike']:g} cost "
        f"{row['both']:,.2f} a share together.",
        f"The options cost {row['pct']:.2f}% of the stock price, so a buyer of both gets his money "
        f"back when {symbol} ends below {row['below']:,.2f} or above {row['above']:,.2f} on "
        f"{row['expiry']}.",
        A_PRICE,
        f"These are last trades, not quotes: the call {call_at:%Y-%m-%d %H:%M} UTC, the put "
        f"{put_at:%Y-%m-%d %H:%M} UTC.",
    ]
    if abs(call_at - put_at) > pd.Timedelta(hours=1):
        lines.append("They lie more than one hour apart, so the two prices are not of one moment.")
    if row["closest"] != row["strike"]:
        lines.insert(
            1,
            f"The nearest strike, {row['closest']:g}, has no usable price for both, so "
            f"{row['strike']:g} is used.",
        )
    return lines


def _past_lines(row: dict, expiry: str, priced: float | None) -> list[str]:
    days = f"{row['h']} trading {'day' if row['h'] == 1 else 'days'}"
    if row["range"] is None:
        spread = "one block of days gives no range"
    else:
        low, high = row["range"]
        weeks = "1 week" if row["block_days"] == 7 else f"{row['block_days'] // 7} weeks"
        spread = (
            f"95% range of the mean {low:.2f}% to {high:.2f}%, "
            f"from {row['blocks']} blocks of {weeks}"
        )
    lines = [
        f"The stock's own past, close to close over the {days} to {expiry}, up or down, from "
        f"{row['from']} to {row['to']}:",
        f"Mean size {row['mean']:.2f}% ({spread}). Median {row['median']:.2f}%. One of ten was "
        f"above {row['one_in_ten']:.2f}%.",
    ]
    if row["last_year"] is not None:
        lines.append(
            f"Mean size in the last {YEAR_BARS} bars: {row['last_year']:.2f}% "
            f"({row['last_year_windows']:,} windows)."
        )
    counted = f"{row['windows']:,} past windows of {days}"
    if priced is None:
        lines.append(f"These are {counted}; {row['separate']:,} of them do not overlap.")
        return lines
    lines.append(
        f"In {row['larger']:,} of {counted} the move was larger than {priced:.2f}%. "
        f"{row['separate']:,} of them do not overlap."
    )
    return lines


def _report_lines(symbol: str, expiry: str, row: dict | None) -> list[str]:
    if row is None:
        return [f"Reports are not told apart here. Ask filings('{symbol}') first."]

    def mean(part: dict) -> str:
        size = "none" if part["mean"] is None else f"{part['mean']:.2f}%"
        return f"{size} ({part['windows']:,} windows)"

    line = (
        f"Mean size with an earnings report inside the window: {mean(row['with'])}; "
        f"without one: {mean(row['without'])}."
    )
    if row["unknown"]:
        line += f" For {row['unknown']:,} more windows the filings on this Mac do not say."
    lines = [line]
    if told := report_before(symbol, expiry):
        if row["with"]["windows"]:
            told += " The mean of the windows with a report is then the one to read."
        lines.append(told)
    return lines


def _kept_line(symbol: str) -> list[str]:
    """The volatility of the options today beside the days that the daily scan has kept.

    The screener gives it in percent (45.7), the chain as a fraction (0.457).
    """
    try:
        rows = _read(symbol, IV).rows.dropna(subset=[IV])
    except KeptError:
        return []
    values = pd.to_numeric(rows[IV], errors="coerce").dropna()
    if values.empty:
        return []
    days = rows.loc[values.index, "received_at"].dt.strftime("%Y-%m-%d")
    return [
        "The yearly volatility in its option prices, as the daily scan kept it: "
        f"{values.iloc[-1]:.1f}% on {days.iloc[-1]}; since {days.iloc[0]} the lowest is "
        f"{values.min():.1f}% and the highest {values.max():.1f}%."
    ]


def expected_move(
    symbol: str,
    expiry: str | None = None,
    *,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> Reading:
    """What a call and a put cost together, in percent of the stock, beside the past moves.

    `expiry` is a day such as "2027-01-15"; left out, it is the first one at least a week away. For
    dealer gamma: LSE's data does not say who holds which side of an option, so what market makers
    must buy or sell is not worked out here.
    """
    symbol, api, now = symbol.strip().upper(), api or TerminalApi(), now or datetime.now(UTC)
    lines, data, priced = [], {}, None
    try:
        if expiry is not None:
            expiry, _ = read_expiry(expiry, now)
    except OptionsError as error:
        return Reading(str(error), {})
    try:
        chain = load_chain(symbol, api, now, expiry or "")
        expiry = expiry or _expiry(chain, now)
        data["priced"] = _priced(chain, expiry)
        priced = data["priced"]["pct"]
        lines += _priced_lines(symbol, data["priced"])
    except (OptionsError, TerminalApiError) as error:
        lines.append(str(error))
    expiry = expiry or f"{today(now) + timedelta(days=WEEK)}"
    try:
        data["past"] = _past(symbol, _bars(symbol, api, now), expiry, priced)
        lines += _past_lines(data["past"], expiry, priced)
        lines += data["past"]["bars_faults"]
        lines += _report_lines(symbol, expiry, data["past"]["reports"])
        if priced is not None:
            lines.append(f"Priced {priced:.2f}%, past mean {data['past']['mean']:.2f}%.")
            lines.append(NOT_IN_IT)
        lines += [*_kept_line(symbol), DAYS_AND_SURVIVORS]
    except (SetupLabError, TerminalApiError) as error:
        if str(error) not in lines:
            lines.append(f"The stock's own past is not shown: {error}")
    return Reading("\n".join(lines), data)
