"""What a company told the SEC, in words the owner reads: each filing with its moment.

Why it is built this way: a filing counts from the moment at which everyone could read it, so that
moment stands beside each one. An empty list is "unknown" and never "none", because companies from
abroad and funds use other forms. It tests nothing, so it writes no ledger row and adds no try.
`company_numbers` (what the company earned) has its own module and is found here too.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from alpha_terminal.company.accepted import time_lines
from alpha_terminal.company.filings import Filings, is_earnings, load_filings, read_times
from alpha_terminal.company.numbers_report import company_numbers as company_numbers
from alpha_terminal.company.sec import CompanyError, SecClient
from alpha_terminal.text import fit

INSIDER_FORMS = ("4", "4/A")
# The order in which the forms are told; a correction (/A) follows its form.
FORMS = ("10-K", "10-Q", "8-K", "20-F", "40-F", "6-K", "4")
ITEMS = {
    "1.01": "a large agreement",
    "1.05": "a cyber incident",
    "2.01": "a purchase or sale of a business",
    "2.02": "results",
    "2.05": "costs of closing something",
    "2.06": "a write-down",
    "3.01": "a delisting notice",
    "4.01": "a new auditor",
    "4.02": "earlier reports not to be relied on",
    "5.02": "a change of director or officer",
    "5.07": "votes of the owners",
    "7.01": "a talk to investors",
    "8.01": "other news",
    "9.01": "papers added",
}
KNOWN = (
    "Known from the moment the SEC showed the filing. "
    "The company may have told the news earlier in a press release."
)
SECONDS = 60  # for the times of the filings listed; about 3 a second
NO_REPORTS = "Earnings reports: unknown. This company files none as an 8-K with item 2.02."


def filings(
    symbol: str,
    count: int = 10,
    *,
    client: SecClient | None = None,
    now: datetime | None = None,
) -> str:
    """The company's filings since 2016 and the newest `count`, each with the moment it was known.

    For the question "What has NVDA filed lately, and when could I have known?". Only the filings
    listed are opened for their time. `client` and `now` are for tests.
    """
    if count < 1:
        return "count must be 1 or more: it is the number of filings to list."
    client = client or SecClient()  # one for the list and the times: all requests keep apart
    try:
        found = load_filings(symbol, client, now)
    except CompanyError as error:
        return str(error)
    if found.table.empty:
        return f"Unknown: the SEC's list holds no filings for {found.symbol}."
    listed = ~found.table["form"].isin(INSIDER_FORMS)
    listed &= listed.iloc[::-1].cumsum() <= count
    names = found.table.loc[listed, "accession"]
    found, read = read_times(found, listed, client, SECONDS)
    return _text(found, found.table["accession"].isin(names), time_lines(read))


def _text(found: Filings, chosen: pd.Series, times: list[str]) -> str:
    table = found.table
    head = [
        f"{found.name} ({found.symbol}): filings with the SEC since {found.covered_from}.",
        _form_counts(table["form"]),
        _reports(table),
    ]
    listed = table[chosen].iloc[::-1]
    lines = [_line(row) for row in listed.itertuples()]
    if lines:
        head.append(f"The newest {len(lines)} without Form 4, newest first:")
    else:
        head.append("The list holds no other form than Form 4.")
    return fit(head, lines, [KNOWN, *times], left_out=_left_out)


def _left_out(count: int) -> str:
    return f"{count} more are not shown to keep this short." if count else ""


def _form_counts(forms: pd.Series) -> str:
    counts = forms.value_counts()
    names = [form + end for form in FORMS for end in ("", "/A")]
    return ", ".join(f"{name}: {counts[name]}" for name in names if name in counts) + "."


def _reports(table: pd.DataFrame) -> str:
    # The filing day is the day on which it was shown, so no report is opened for these two days.
    days = table.loc[is_earnings(table), "filing_date"]
    if days.empty:
        return NO_REPORTS
    return f"Earnings reports: {len(days)}, the first {days.min()}, the newest {days.max()}."


def _line(row) -> str:
    numbers = [item.strip() for item in row.items.split(",") if item.strip()]
    words = "; ".join(ITEMS.get(number, f"item {number}") for number in numbers)
    at = "" if pd.notna(row.accepted_at) else "at the latest "
    told = f"{row.form}, {at}{row.known_from:%Y-%m-%d %H:%M} UTC"
    return told + (f": {words}" if words else "")
