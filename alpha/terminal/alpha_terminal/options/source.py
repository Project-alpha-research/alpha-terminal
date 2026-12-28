"""What the option calls ask for: a chain from the terminal, and a company's reports from the disk.

Why it is built this way: every option call needs the same few answers, so they are asked for in one
place, with one sentence for each thing that is not there. The reports come only from filings that
an earlier question has put on the disk; this module never asks the SEC. The time of a report may
not be read yet: then it is known only to lie between two moments (`filings.taken_between`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from alpha_terminal.company.filings import (
    NEW_YORK,
    Filings,
    filings_on_disk,
    is_earnings,
    taken_between,
)
from alpha_terminal.options.chain import Chain, OptionsError, read_chain
from alpha_terminal.terminal_api import TerminalApi

CHAIN = "/api/options/chain"
UNDERLYINGS = "/api/options/underlyings"
MOST_ROWS = 5000
SHARES = 100  # of one contract
# Companies report about every 91 days, some a week earlier.
REPORT_DAYS = 84


@dataclass(frozen=True)
class Reports:
    """The earnings reports of one company, and the span in which none can be missing."""

    # The first and last moment at which the SEC can have taken each one, oldest first. They are the
    # same when the time of the report was read.
    taken: list[tuple[pd.Timestamp, pd.Timestamp]]
    known_from: pd.Timestamp
    known_until: pd.Timestamp


def today(now: datetime) -> date:
    """The day in New York, where the options trade."""
    return pd.Timestamp(now).tz_convert(NEW_YORK).date()


def read_expiry(expiry: str, now: datetime) -> tuple[str, int]:
    """The day as LSE writes it, and the calendar days until then; 0 on the day itself."""
    try:
        end = date.fromisoformat(str(expiry))
    except ValueError:
        raise OptionsError("Give the expiry as a day, for example 2027-01-15.") from None
    left = (end - today(now)).days
    if left < 0:
        raise OptionsError(f"The expiry {end} is in the past.")
    return end.isoformat(), left


def nearest[T](values: Sequence[T], distance) -> list[T]:
    """The three values with the smallest distance, in their own order."""
    return sorted(sorted(values, key=lambda v: (distance(v), v))[:3])


def load_chain(symbol: str, api: TerminalApi, now: datetime, expiry: str = "") -> Chain:
    """The cleaned chain of `symbol`, all of it or one expiry."""
    asked = {"underlying": symbol, "limit": MOST_ROWS}
    rows = api.get(CHAIN, {**asked, "expiry": expiry} if expiry else asked)
    if rows:
        return read_chain(symbol, rows, now)
    whole = api.get(CHAIN, asked) if expiry else []
    held = sorted({str(r.get("expiry"))[:10] for r in whole})
    held = [d for d in held if d >= f"{today(now)}"]
    if held:
        wanted = date.fromisoformat(expiry)
        near = nearest(held, lambda d: abs((date.fromisoformat(d) - wanted).days))
        raise OptionsError(
            f"{symbol} has no options of {expiry}. The nearest expiries: {', '.join(near)}."
        )
    names = {r.get("symbol") if isinstance(r, dict) else r for r in api.get(UNDERLYINGS)}
    if symbol in names:
        raise OptionsError(f"LSE has no option prices for {symbol} now.")
    raise OptionsError(f"LSE has no options for {symbol}.")


def _reports(symbol: str) -> tuple[Filings, pd.DataFrame] | None:
    """The filings of `symbol` on the disk and its earnings reports, however old the copy is."""
    found = filings_on_disk(symbol, timedelta.max)
    if found is None:
        return None
    reports = found.table[is_earnings(found.table)]
    return None if reports.empty else (found, reports)


def reports_on_disk(symbol: str) -> Reports | None:
    """The earnings reports of `symbol`; None when they are not known here."""
    held = _reports(symbol)
    if held is None:
        return None
    found, reports = held
    return Reports(
        list(zip(*taken_between(reports), strict=True)),
        pd.Timestamp(found.covered_from, tz="UTC"),
        pd.Timestamp(found.read_at),
    )


def report_before(symbol: str, expiry: str) -> str:
    """A sentence when a report may fall before `expiry`; empty when not, or when not known."""
    held = _reports(symbol)
    if held is None:
        return ""
    newest = held[1].iloc[-1]
    # Without the time of the report its filing day is used: the same day, or the next one.
    last = date.fromisoformat(newest["filing_date"])
    if pd.notna(newest["accepted_at"]):
        last = newest["accepted_at"].tz_convert(NEW_YORK).date()
    if (date.fromisoformat(expiry) - last).days < REPORT_DAYS:
        return ""
    return f"It reported on {last}, so the next report may fall before the expiry of {expiry}."
