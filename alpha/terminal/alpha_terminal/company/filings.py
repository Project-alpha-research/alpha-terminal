"""The list of filings of one company, each with the moment from which it could be known.

Why it is built this way: a test may use a filing only after the SEC showed it to everyone. Most
forms that arrive after 17:30 New York time get the next business day as their filing day and are
shown on that day from 06:00 on; Form 4 is shown the same evening and keeps its day. So a filing is
known from its acceptance or from 06:00 on its filing day, whichever is later ("Determine the
Status of My Filing", sec.gov). The filing day alone is not enough: the SEC can set it back later
(rule 13(b) of Regulation S-T), and the filing was shown no sooner for that. So any other form than
Form 4 that was taken after 17:30 waits for the next business day, whatever its filing day says.
`accepted_at` keeps the acceptance itself: the news may have been out by then in a press release,
so a study of the price move starts before that moment.

The list's own `acceptanceDateTime` has no clock that can be trusted, so the acceptance comes from
the filing itself (`accepted.py`), one small request for each filing. `load_filings` reads the list
alone; `read_times` then opens the filings that a question uses. A filing that was not opened has
no `accepted_at`, and its `known_from` is a moment that is never too early: the end of its filing
day in New York, or the list's time and 5 hours when that is later, and for any other form than
Form 4 from there the next 06:00 on a business day.

A filing on disk is never replaced: a later answer only adds filings. An answer without any filing
is not kept, so the next question asks again.
"""

from __future__ import annotations

import io
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from alpha_terminal.company.accepted import Read, moments_on_disk, read_stamps
from alpha_terminal.company.sec import FOLDER, CompanyError, SecClient, SecEmpty, cik_of, unknown
from alpha_terminal.files import write_whole
from alpha_terminal.paths import state_dir

SUBMISSIONS = "https://data.sec.gov/submissions/"
SINCE = date(2016, 1, 1)
MAX_PAGES = 40
FRESH = timedelta(hours=20)
# Other forms (a bank files thousands of price sheets a year) are dropped.
KEPT_FORMS = frozenset(
    f + a for f in ("4", "8-K", "10-K", "10-Q", "20-F", "40-F", "6-K") for a in ("", "/A")
)
_FIELDS = {
    "accession": "accessionNumber",
    "form": "form",
    "filing_date": "filingDate",
    "report_date": "reportDate",
    "accepted": "acceptanceDateTime",
    "items": "items",
    "document": "primaryDocument",
}
COLUMNS = [*_FIELDS]
LISTED = "%Y-%m-%dT%H:%M:%S"  # the start of a time in the list
NEW_YORK = "America/New_York"
# In each reported form of the list its times are at most 5 hours early and at most 5 hours late.
LIST_OFF = pd.Timedelta(hours=5)
SHOWN_FROM = pd.Timedelta(hours=6)  # 06:00 New York time
SHOWN_UNTIL = pd.Timedelta(hours=17, minutes=30)
EVENING_FORMS = ("4", "4/A")  # shown until 22:00 on the day they are taken
NEXT_DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Filings:
    symbol: str
    cik: str
    name: str
    # COLUMNS as text, then two UTC times: `accepted_at`, empty until it is read, and `known_from`.
    table: pd.DataFrame
    covered_from: date  # no filing before this day was looked for
    read_at: datetime


def rows_of(arrays: dict) -> pd.DataFrame:
    """The SEC's parallel arrays as one text table, without rows that name no real day or time."""
    try:
        columns = {name: list(arrays[field]) for name, field in _FIELDS.items()}
    except (KeyError, TypeError):
        # A changed form is told; only an answer with nothing in it leaves the copy on disk in use.
        kind = CompanyError if arrays else SecEmpty
        raise kind("The SEC's list of filings has a form that ALPHA cannot read.") from None
    if len({len(values) for values in columns.values()}) != 1:
        raise CompanyError("The SEC's list of filings has a form that ALPHA cannot read.")
    table = pd.DataFrame(columns, columns=COLUMNS).fillna("").astype(str)
    listed = pd.to_datetime(table["accepted"].str.slice(0, 19), format=LISTED, errors="coerce")
    day = pd.to_datetime(table["filing_date"], format="%Y-%m-%d", errors="coerce")
    usable = listed.notna() & day.notna() & table["accession"].ne("")
    return table[usable].reset_index(drop=True)


def listed_times(accepted: pd.Series) -> pd.Series:
    """The times of the list as if they were UTC. They can be `LIST_OFF` away from the truth."""
    return pd.to_datetime(accepted.str.slice(0, 19), format=LISTED, utc=True)


def _in_new_york(filing_date: pd.Series, after: pd.Timedelta) -> pd.Series:
    """The UTC moment that lies `after` the start of each filing day on New York's clocks."""
    day = pd.to_datetime(filing_date, format="%Y-%m-%d")
    return (day + after).dt.tz_localize(NEW_YORK).dt.tz_convert("UTC")


def _later(one: pd.Series, other: pd.Series) -> pd.Series:
    return one.where(~(other > one), other)


@cache
def _holidays() -> np.ndarray:
    return USFederalHolidayCalendar().holidays().to_numpy(dtype="datetime64[D]")


def _new_york_day(moment: pd.Series) -> tuple[pd.Series, pd.Series]:
    """The New York day of each moment, and whether the SEC's hours for most forms are over."""
    local = moment.dt.tz_convert(NEW_YORK).dt.tz_localize(None)
    day = local.dt.normalize()
    return day, local >= day + SHOWN_UNTIL


def next_business_day(days: np.ndarray) -> np.ndarray:
    """Each day itself when the US government works on it, else the next day on which it does."""
    return np.busday_offset(days, 0, roll="forward", holidays=_holidays())


def _next_showing(moment: pd.Series) -> pd.Series:
    """The first moment from `moment` on at which the SEC shows other forms than Form 4."""
    day, over = _new_york_day(moment)
    days = day.where(~over, day + NEXT_DAY).to_numpy(dtype="datetime64[D]")
    business = pd.Series(next_business_day(days), index=moment.index)
    return _later(moment, _in_new_york(business, SHOWN_FROM))


def known_from(taken: pd.Series, filing_date: pd.Series, form: pd.Series) -> pd.Series:
    """The UTC moment from which everyone could read each filing: taken, and shown by the SEC."""
    waits = taken.notna() & _new_york_day(taken)[1] & ~form.isin(EVENING_FORMS)
    shown = taken.where(~waits, _next_showing(taken))
    return _later(shown, _in_new_york(filing_date, SHOWN_FROM))


def never_too_early(accepted: pd.Series, filing_date: pd.Series, form: pd.Series) -> pd.Series:
    """A moment at which each filing was known for certain, without its own time.

    The filing day ends after the SEC's last hour (22:00). The SEC can set a filing day back, so
    the list's time counts too, read in the latest way it can be meant.
    """
    taken = _later(listed_times(accepted) + LIST_OFF, _in_new_york(filing_date, NEXT_DAY))
    return taken.where(form.isin(EVENING_FORMS), _next_showing(taken))


def taken_between(table: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The first and last UTC moment at which the SEC can have taken each filing.

    Both are `accepted_at` when it is there. Else the list's time in the earliest way it can be
    meant, and the moment at which the filing was known for certain.
    """
    taken = table["accepted_at"]
    first = taken.where(taken.notna(), listed_times(table["accepted"]) - LIST_OFF)
    return first, taken.where(taken.notna(), table["known_from"])


def is_earnings(table: pd.DataFrame) -> pd.Series:
    """An 8-K with item 2.02, results of operations. A correction (8-K/A) is not a new report."""
    listed = table["items"].str.split(",").map(lambda items: "2.02" in [i.strip() for i in items])
    return table["form"].eq("8-K") & listed.astype(bool)


def match_bars(bar_ts: np.ndarray, moments: Sequence[pd.Timestamp] | pd.Series) -> np.ndarray:
    """For each moment the last bar that began before it, or -1.

    The next bar is then the first that opens at or after the moment: the first open at which a
    person who read the filing could buy. A moment past the end of the last daily bar gives -1.
    """
    seconds = np.array([m.timestamp() for m in moments], dtype="float64")
    starts = np.asarray(bar_ts, dtype="int64")
    found = np.searchsorted(starts, seconds, side="left") - 1
    return np.where(seconds >= starts[-1] + 86_400, -1, found) if len(starts) else found


def _folder(cik: str):
    return state_dir() / FOLDER / cik


def _held(cik: str) -> tuple[pd.DataFrame, dict] | None:
    folder = _folder(cik)
    try:
        table = pd.read_parquet(folder / "filings.parquet")
        about = json.loads((folder / "filings.json").read_bytes())
        date.fromisoformat(about["covered_from"]), datetime.fromisoformat(about["read_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (table, about) if list(table.columns) == COLUMNS else None


def _pages(body: dict, held: set[str], client: SecClient) -> tuple[pd.DataFrame, date]:
    """All rows from the newest back to `SINCE`, or back to a filing already on disk."""
    filings = body.get("filings") if isinstance(body.get("filings"), dict) else {}
    recent = rows_of(filings.get("recent") or {})
    parts, covered = [recent], _first_day(recent)
    if held & set(recent["accession"]):
        return recent, covered
    older = sorted(filings.get("files") or [], key=lambda p: str(p.get("filingTo")), reverse=True)
    for number, page in enumerate(older):
        name, through = str(page.get("name")), str(page.get("filingTo"))
        if through < SINCE.isoformat():
            return pd.concat(parts, ignore_index=True), SINCE
        if number == MAX_PAGES or not re.fullmatch(r"[A-Za-z0-9_-]+\.json", name):
            return pd.concat(parts, ignore_index=True), covered
        rows = rows_of(client.json(SUBMISSIONS + name))
        parts.append(rows)
        covered = min(covered, _first_day(rows))
        if held & set(rows["accession"]):
            return pd.concat(parts, ignore_index=True), covered
    return pd.concat(parts, ignore_index=True), SINCE


def _first_day(rows: pd.DataFrame) -> date:
    """The first day that `rows` cover, never before `SINCE`: older rows are not kept."""
    if rows.empty:
        return datetime.now(UTC).date()
    return max(SINCE, date.fromisoformat(rows["filing_date"].min()))


def _young(held: tuple[pd.DataFrame, dict] | None, now: datetime, fresh: timedelta) -> bool:
    return held is not None and now - datetime.fromisoformat(held[1]["read_at"]) <= fresh


def load_filings(
    symbol: str,
    client: SecClient | None = None,
    now: datetime | None = None,
    fresh: timedelta = FRESH,
) -> Filings:
    """The filings of `symbol` since 2016, read again when the copy is older than `fresh`."""
    client, now = client or SecClient(), now or datetime.now(UTC)
    try:
        cik, name = cik_of(symbol, client)
        held = _held(cik)
        if not _young(held, now, fresh):
            held = _refresh(cik, held, client, now)
    except CompanyError as error:
        raise unknown(error, f"the filings of {symbol}") from None
    return _filings(symbol, cik, name, held)


def filings_on_disk(symbol: str, fresh: timedelta, now: datetime | None = None) -> Filings | None:
    """The same from a copy not older than `fresh`, without asking the SEC; else None."""
    try:
        cik, name = cik_of(symbol, None)
    except CompanyError:
        return None
    held = _held(cik)
    if not _young(held, now or datetime.now(UTC), fresh):
        return None
    return _filings(symbol, cik, name, held)


def _filings(symbol: str, cik: str, name: str, held: tuple[pd.DataFrame, dict]) -> Filings:
    table, about = held
    covered, read_at = date.fromisoformat(about["covered_from"]), about["read_at"]
    found = Filings(symbol, cik, name, table, covered, datetime.fromisoformat(read_at))
    return with_times(found)


def with_times(filings: Filings) -> Filings:
    """The same filings with every time that is on disk, in the order in which they were known."""
    table, moments = filings.table[COLUMNS], moments_on_disk(filings.cik)
    taken = pd.Series(
        pd.DatetimeIndex([moments.get(a) for a in table["accession"]], dtype="datetime64[us, UTC]"),
        index=table.index,
    )
    day, form = table["filing_date"], table["form"]
    known = known_from(taken, day, form)
    known = known.where(taken.notna(), never_too_early(table["accepted"], day, form))
    table = table.assign(accepted_at=taken, known_from=known)
    return replace(filings, table=table.sort_values(["known_from", "accession"], ignore_index=True))


def read_times(
    filings: Filings,
    rows: pd.Series,
    client: SecClient | None,
    seconds: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Filings, Read]:
    """The filings with the times of `rows` (True for each row to open), and how far that came.

    The newest are opened first. The rows of the answer can have another order.
    """
    wanted = filings.table.loc[rows, "accession"].iloc[::-1]
    read = read_stamps(filings.cik, wanted, client, seconds, clock)
    return with_times(filings), read


def _refresh(
    cik: str, held: tuple[pd.DataFrame, dict] | None, client: SecClient, now: datetime
) -> tuple[pd.DataFrame, dict]:
    before = held[0] if held else pd.DataFrame(columns=COLUMNS, dtype=str)
    try:
        body = client.json(f"{SUBMISSIONS}CIK{cik}.json")
        rows, covered = _pages(body, set(before["accession"]), client)
    except SecEmpty:
        if held:
            return held
        raise
    if rows.empty and held:
        return held
    if held:
        covered = min(covered, date.fromisoformat(held[1]["covered_from"]))
    # The SEC's newest block and its pages can reach back past `SINCE`.
    kept = rows["form"].isin(KEPT_FORMS) & rows["filing_date"].ge(SINCE.isoformat())
    fresh = rows[kept & ~rows["accession"].isin(before["accession"])]
    table = pd.concat([before, fresh], ignore_index=True).drop_duplicates("accession")
    about = {"covered_from": covered.isoformat(), "read_at": now.isoformat()}
    if rows.empty:
        return table, about
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    folder = _folder(cik)
    write_whole(folder / "filings.parquet", buffer.getvalue())
    write_whole(folder / "filings.json", json.dumps(about).encode())
    return table, about
