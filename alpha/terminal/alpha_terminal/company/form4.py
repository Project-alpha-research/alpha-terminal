"""Purchases by a company's own directors and officers, from the SEC's Form 4.

Carried from Project-ALPHA (`alpha_data.context.edgar.map_form4`). Only code P counts here: the
SEC's code for a purchase on the market or in a private deal. Grants, option exercises and gifts
have other codes and say little about a person's view. A purchase counts from the moment its form
was public (`known_from`), never from the day of the trade: the form may come two business days
later, or much later. A correction (4/A) repeats trades of the first form, so it is not read.

The SEC's list of a company also holds the forms that the company filed itself, as an owner of
shares of another one. Each form names the company whose shares were traded (`issuerCik`), and only
the forms about the company asked for count; the others are told as `others`.

The time of a form needs a second request (`accepted.py`), so it is asked for only when the form
holds a purchase; few do.
"""

from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import pandas as pd

from alpha_terminal.company.accepted import read_stamps
from alpha_terminal.company.filings import Filings, with_times
from alpha_terminal.company.sec import CompanyError, SecClient, SecUnavailable

COLUMNS = ["accession", "known_from", "owner", "role", "day", "shares", "price", "value", "planned"]
_TRADES = "nonDerivativeTable/nonDerivativeTransaction"


@dataclass(frozen=True)
class Purchases:
    table: pd.DataFrame  # one row for each owner and trade, oldest first
    forms: int  # forms on the list
    read: int  # forms about this company's own shares, read now or before
    others: int  # forms about the shares of another company
    broken: int  # forms that could not be read
    back_to: date | None  # every form of a later filing day was looked at; None for no form
    untimed: int  # forms with a purchase for which the SEC gave no time
    why: str = ""  # the sentence that ended the reading early

    @property
    def left(self) -> int:
        return self.forms - self.read - self.others - self.broken


def _number(text: str | None) -> float:
    try:
        value = float(text) if text else math.nan
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _yes(text: str | None) -> bool:
    return (text or "").strip().lower() in ("1", "true")


def _role(owner: ET.Element) -> str:
    held = "reportingOwnerRelationship/"
    if _yes(owner.findtext(held + "isOfficer")):
        return (owner.findtext(held + "officerTitle") or "officer").strip()
    if _yes(owner.findtext(held + "isDirector")):
        return "director"
    return "10% owner" if _yes(owner.findtext(held + "isTenPercentOwner")) else "other"


def purchases_in(raw: bytes, cik: str) -> list[dict] | None:
    """The code P trades of one Form 4, or None when it is about another company than `cik`.

    A form with several owners is one trade, told once.
    """
    if b"\x00" in raw or re.search(rb"<!DOCTYPE|<!ENTITY", raw, re.IGNORECASE):
        raise CompanyError("A Form 4 holds something that is not plain data.")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise CompanyError("A Form 4 could not be read.") from None
    owners = root.findall("reportingOwner")
    issuer = (root.findtext("issuer/issuerCik") or "").strip()
    if root.tag != "ownershipDocument" or not owners or not re.fullmatch(r"[0-9]{1,10}", issuer):
        raise CompanyError("A Form 4 could not be read.")
    if int(issuer) != int(cik):
        return None
    first = owners[0]
    # A fund and its manager often file one form together; counting both would double the buyers.
    person = {
        "owner": (first.findtext("reportingOwnerId/rptOwnerCik") or "").strip().zfill(10),
        "role": _role(first),
        "planned": _yes(root.findtext("aff10b5One")),
    }
    rows = []
    for trade in root.findall(_TRADES):
        amounts = "transactionAmounts/"
        if (trade.findtext("transactionCoding/transactionCode") or "").strip() != "P":
            continue
        if (trade.findtext(amounts + "transactionAcquiredDisposedCode/value") or "A") != "A":
            continue
        shares = _number(trade.findtext(amounts + "transactionShares/value"))
        price = _number(trade.findtext(amounts + "transactionPricePerShare/value"))
        rows.append(
            {
                **person,
                "day": (trade.findtext("transactionDate/value") or "")[:10],
                "shares": shares,
                "price": price,
                "value": shares * price,
            }
        )
    return rows


def purchases(
    filings: Filings,
    client: SecClient,
    seconds: float = 400.0,
    clock: Callable[[], float] = time.monotonic,
) -> Purchases:
    """Read the forms, newest first, until the time is used up; forms on disk cost no call."""
    started = clock()
    forms = filings.table[filings.table["form"].eq("4")].iloc[::-1]
    # By filing day, because a form with its time can stand before an older one without it.
    forms = forms.sort_values("filing_date", ascending=False, kind="stable")
    rows: list[dict] = []
    read = others = broken = untimed = 0
    why = ""
    for form in forms.itertuples():
        if clock() - started > seconds:
            break
        try:
            raw = client.document(filings.cik, form.accession, form.document)
            found = purchases_in(raw, filings.cik)
            if found:
                timed = read_stamps(filings.cik, [form.accession], client)
                if timed.left:
                    raise SecUnavailable(timed.why)
                untimed += timed.missing
        except SecUnavailable as error:
            if not read and not others:
                raise
            why = str(error)
            break  # what was read so far counts; the rest is told as left
        except CompanyError:
            broken += 1
            continue
        if found is None:
            others += 1
            continue
        read += 1
        rows += [{"accession": form.accession, **row} for row in found]
    table = pd.DataFrame(rows, columns=COLUMNS)
    known = with_times(filings).table.set_index("accession")["known_from"]
    table["known_from"] = known.reindex(table["accession"]).array
    table = table.sort_values("known_from", ignore_index=True)
    seen = read + others + broken
    back_to = date.fromisoformat(forms["filing_date"].iloc[seen - 1]) if seen else None
    return Purchases(table, len(forms), read, others, broken, back_to, untimed, why)


def clusters(table: pd.DataFrame, buyers: int = 3, days: int = 30) -> list[pd.Timestamp]:
    """The moments at which `buyers` different people had bought within the last `days` days.

    Both ends are moments of filing. After a cluster the count starts again with later forms, so
    one busy month is one event.
    """
    window: list[tuple[pd.Timestamp, str]] = []
    found: list[pd.Timestamp] = []
    span = pd.Timedelta(days=days)
    for row in table.sort_values("known_from").itertuples():
        window = [(at, who) for at, who in window if row.known_from - at <= span]
        window.append((row.known_from, row.owner))
        if len({who for _, who in window}) >= buyers:
            found.append(row.known_from)
            window = []
    return found
