"""The filings or the numbers of many companies in one call, from the copies on disk first.

Why it is built this way: the SEC gives one company at a time and allows few requests a second, so
a first reading of 300 companies takes some minutes. What is on disk is answered at once and never
waits for the rest; the reading stops when its time is used, and the next call goes on from there.
A company that cannot be read is counted and never stops the others. A server that refuses ends
the reading, because the next request would end the same way.

The time of a filing needs one more request each (`accepted.py`). `timed_filings_of` spends the
seconds that the lists leave on those, company by company, and names the companies that wait.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from time import monotonic

import pandas as pd

from alpha_terminal.company.facts import facts_on_disk, load_facts
from alpha_terminal.company.filings import Filings, filings_on_disk, load_filings, read_times
from alpha_terminal.company.sec import CompanyError, SecClient, SecUnavailable
from alpha_terminal.owner_settings import SEC_CONTACT_MISSING, has_sec_contact

YOUNG = timedelta(days=7)
# The numbers of one company are 2 to 6 MB, and new ones come four times a year.
YOUNG_FACTS = timedelta(days=30)


class Left(int):
    """How many companies were not reached, and in `why` the sentence that ended the reading."""

    why: str = ""

    @classmethod
    def of(cls, count: int, why: str = "") -> Left:
        left = cls(count)
        left.why = why
        return left


def filings_of(
    symbols: Sequence[str], seconds: float, client: SecClient | None = None
) -> tuple[dict[str, Filings], list[str], Left]:
    """The filings by symbol, the symbols the SEC does not know, and how many are left to read.

    `seconds` limits the asking alone: a copy younger than 7 days is always answered.
    """
    return _read(symbols, seconds, client, filings_on_disk, load_filings, YOUNG)


def facts_of(
    symbols: Sequence[str], seconds: float, client: SecClient | None = None
) -> tuple[dict[str, pd.DataFrame], list[str], Left]:
    """The same for the numbers of the reports (`load_facts`), whose copies count for 30 days."""
    return _read(symbols, seconds, client, facts_on_disk, load_facts, YOUNG_FACTS)


def _read[Found](
    symbols: Sequence[str],
    seconds: float,
    client: SecClient | None,
    on_disk: Callable[[str, timedelta, datetime], Found | None],
    load: Callable[[str, SecClient, datetime, timedelta], Found],
    young: timedelta,
) -> tuple[dict[str, Found], list[str], Left]:
    """What `on_disk` holds, then what `load` gets from the SEC until the time is used."""
    started, now = monotonic(), datetime.now(UTC)
    held = {symbol: on_disk(symbol, young, now) for symbol in dict.fromkeys(symbols)}
    found = {symbol: copy for symbol, copy in held.items() if copy is not None}
    waiting = [symbol for symbol in held if symbol not in found]
    unknown: list[str] = []
    if waiting and not has_sec_contact():
        return found, unknown, Left.of(len(waiting), SEC_CONTACT_MISSING)
    client = client or SecClient()
    for done, symbol in enumerate(waiting):
        if monotonic() - started >= seconds:
            return found, unknown, Left.of(len(waiting) - done)
        try:
            found[symbol] = load(symbol, client, now, young)
        except SecUnavailable as error:
            return found, unknown, Left.of(len(waiting) - done, str(error))
        except CompanyError:
            unknown.append(symbol)
    return found, unknown, Left.of(0)


@dataclass(frozen=True)
class Times:
    """How far the times of many companies were read."""

    waiting: dict[str, int]  # the filings still to be opened, by company
    missing: int  # filings whose page gave no time
    why: str = ""  # the sentence that ended the reading early


def timed_filings_of(
    symbols: Sequence[str],
    pick: Callable[[Filings], pd.Series],
    seconds: float,
    client: SecClient | None = None,
) -> tuple[dict[str, Filings], list[str], Left, Times]:
    """`filings_of`, and then the time of each filing that `pick` chooses.

    `pick` gets the filings of one company and gives True for each row to open. What is on disk is
    always answered. 300 companies have about 12,000 earnings reports, so a first reading takes
    many calls; each goes on where the last one stopped.
    """
    started, client = monotonic(), client or SecClient()
    found, unknown, left = filings_of(symbols, seconds, client)
    timed: dict[str, Filings] = {}
    waiting: dict[str, int] = {}
    missing, why = 0, ""
    for symbol, filings in found.items():
        # After a refusal the next request would end the same way.
        asks = None if left.why or why else client
        rest = seconds - (monotonic() - started)
        timed[symbol], read = read_times(filings, pick(filings), asks, rest, monotonic)
        missing += read.missing
        why = why or read.why
        if read.left:
            waiting[symbol] = read.left
    return timed, unknown, left, Times(waiting, missing, why)


def reading_lines(found: Mapping[str, Filings], unknown: Sequence[str], left: Left) -> list[str]:
    """How much of the list was read, and how old the oldest copy is."""
    total = len(found) + len(unknown) + left
    said = f"{len(found)} of {total} companies read"
    if unknown:
        said += f", {len(unknown)} unknown to the SEC or not readable"
    lines = [f"{said}, {left} left. Ask again for the rest." if left else f"{said}."]
    if left and left.why:
        lines.append(left.why)
    if found:
        oldest = min(filings.read_at for filings in found.values())
        lines.append(f"The oldest copy of a list is from {oldest:%Y-%m-%d}.")
    return lines
