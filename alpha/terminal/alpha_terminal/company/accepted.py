"""When the SEC took a filing, read from the filing's own header and kept on disk.

Why it is built this way: the SEC's list of filings has a time for each filing, but its clock cannot
be trusted. The makers of edgartools compared it with the SEC's own pages (their issue 1501): in one
list the times are in UTC, in another in New York time marked as UTC, in a third late by New York's
distance from UTC, and a list can change when the SEC builds it again. A guess of the clock can make
a filing look known hours too early. The header of a filing holds `ACCEPTANCE-DATETIME` in New York
time and never changes, so it is asked for once: one small page for each filing that is used.

Each time is saved as soon as it is read, so a reading that is stopped goes on where it was. A page
without a clear time is noted with its day and asked for again on a later day; until then the filing
keeps its safe moment (see `filings.py`).
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd

from alpha_terminal.company.sec import (
    FOLDER,
    SECONDS_APART,
    CompanyError,
    SecClient,
    SecUnavailable,
)
from alpha_terminal.files import write_whole
from alpha_terminal.owner_settings import SEC_CONTACT_MISSING, has_sec_contact
from alpha_terminal.paths import state_dir

FILE = "accepted.json"
NEW_YORK = ZoneInfo("America/New_York")
# So many pages in a row without a time mean that something is wrong with all of them.
IN_A_ROW = 3
# The page holds the header twice: plain in a comment, and as text with &lt; and &gt;.
_STAMP = re.compile(rb"(?:<|&lt;)ACCEPTANCE-DATETIME(?:>|&gt;)\s*(\d+)")
_DIGITS = re.compile(r"\d{14}")
SAFE = (
    "Without its time, a Form 4 counts as known only after the end of its filing day in New York, "
    "any other filing only from 06:00 on the business day after it: never too early, but up to one "
    "trading day late."
)


@dataclass(frozen=True)
class Read:
    """How far a reading of times came."""

    left: int  # filings that were not opened yet
    missing: int  # filings whose page gave no time
    why: str = ""  # the sentence that ended the reading early


def moment_of(stamp: str) -> pd.Timestamp:
    """The UTC moment of a New York time like 20240125160512.

    An hour that comes twice, or that a clock change skips, has two readings; the later one is
    taken, because a filing must never look known too early.
    """
    local = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=NEW_YORK)
    return pd.Timestamp(max(local.replace(fold=fold).astimezone(UTC) for fold in (0, 1)))


def _is_stamp(text: object) -> bool:
    if not isinstance(text, str) or not _DIGITS.fullmatch(text):
        return False
    try:
        moment_of(text)
    except (ValueError, OverflowError):  # a day that does not exist, or the end of the year 9999
        return False
    return True


def stamp_in(page: bytes, accession: str) -> str:
    """The one time in the header page of this filing, or `CompanyError`."""
    stamps = {found.decode() for found in _STAMP.findall(page)}
    if accession.encode() not in page or len(stamps) != 1 or not _is_stamp(min(stamps)):
        raise CompanyError("The header of a filing holds no clear time.")
    return stamps.pop()


def _held(cik: str) -> dict[str, str]:
    """By accession number: 14 digits, or the day on which the SEC gave no time."""
    try:
        kept = json.loads((state_dir() / FOLDER / cik / FILE).read_bytes())
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def _keep(cik: str, accession: str, value: str) -> None:
    folder = state_dir() / FOLDER / cik
    # Read again before each write, so that a second reading of the company loses little.
    held = _held(cik) | {accession: value}
    write_whole(folder / FILE, json.dumps(held).encode())


def moments_on_disk(cik: str) -> dict[str, pd.Timestamp]:
    """The UTC moments that were read so far, by accession number."""
    return {name: moment_of(stamp) for name, stamp in _held(cik).items() if _is_stamp(stamp)}


def read_stamps(
    cik: str,
    accessions: Iterable[str],
    client: SecClient | None,
    seconds: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> Read:
    """Open the filings that have no time on disk, in this order, until `seconds` are used.

    Without a client nothing is asked.
    """
    accessions = list(accessions)
    held, today = _held(cik), datetime.now(UTC).date().isoformat()
    waiting = [a for a in accessions if not _is_stamp(held.get(a)) and held.get(a) != today]
    why = ""
    if client is not None and waiting:
        why = _ask(cik, waiting, today, client, seconds, clock)
        held = _held(cik)
    untimed = [a for a in accessions if not _is_stamp(held.get(a))]
    left = sum(a not in held for a in untimed)
    return Read(left, len(untimed) - left, why)


def _ask(
    cik: str,
    waiting: list[str],
    today: str,
    client: SecClient,
    seconds: float,
    clock: Callable[[], float],
) -> str:
    """Read and keep each time; the sentence that ended it early, or nothing."""
    if not has_sec_contact():
        return SEC_CONTACT_MISSING
    started, misses = clock(), 0
    for accession in waiting:
        if clock() - started >= seconds:
            break
        if misses == IN_A_ROW:
            return f"The SEC gave no time for {IN_A_ROW} filings in a row, so the reading stopped."
        try:
            _keep(cik, accession, stamp_in(client.header(cik, accession), accession))
            misses = 0
        except SecUnavailable as error:
            return str(error)
        except CompanyError:
            _keep(cik, accession, today)
            misses += 1
    return ""


def _count(number: int, word: str) -> str:
    return f"{number:,} {word}{'' if number == 1 else 's'}"


def waiting_line(left: int, word: str = "filing") -> str:
    """How many filings must still be opened, and how long that takes at least."""
    seconds = math.ceil(left * SECONDS_APART)
    took = _count(seconds, "second") if seconds < 60 else _count(math.ceil(seconds / 60), "minute")
    return (
        f"{_count(left, word)} must still be opened to see when the SEC took "
        f"{'it' if left == 1 else 'them'}, at most {1 / SECONDS_APART:.0f} a second, so at least "
        f"{took}. Ask again to go on."
    )


def time_lines(read: Read, word: str = "filing") -> list[str]:
    """What the owner must know when some times are not there; nothing when all are."""
    if not read.left and not read.missing:
        return []
    lines = [waiting_line(read.left, word)] if read.left else []
    if read.why:
        lines.append(read.why)
    if read.missing:
        lines.append(f"The SEC gave no time for {_count(read.missing, word)}.")
    return [*lines, SAFE]
