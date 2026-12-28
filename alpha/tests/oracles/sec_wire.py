"""A made-up SEC for the tests: no network, no real company and no real contact."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pandas as pd
from alpha_terminal.company.sec import SecClient

NOW = datetime(2024, 3, 1, 12, tzinfo=UTC)
CONTACT = "Test Person test@example.invalid"
# The made-up SEC puts the company of the folder in place of ISSUER.
FORM4 = """<ownershipDocument><issuer><issuerCik>ISSUER</issuerCik></issuer>
<aff10b5One>0</aff10b5One>
<reportingOwner><reportingOwnerId><rptOwnerCik>{who}</rptOwnerCik></reportingOwnerId>
<reportingOwnerRelationship><isDirector>1</isDirector></reportingOwnerRelationship></reportingOwner>
<nonDerivativeTable><nonDerivativeTransaction>
<transactionDate><value>2024-01-25</value></transactionDate>
<transactionCoding><transactionCode>{code}</transactionCode></transactionCoding>
<transactionAmounts><transactionShares><value>10</value></transactionShares>
<transactionPricePerShare><value>12.5</value></transactionPricePerShare>
<transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
</transactionAmounts></nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""

# `<accession>-index-headers.html` as the SEC publishes it, cut to its first lines: the header
# stands in a comment and again as text.
HEADER = """<HTML><HEAD><TITLE>SEC EDGAR Submission {accession}</TITLE>
<!--
<SEC-HEADER>{accession}.hdr.sgml : {day}
<ACCEPTANCE-DATETIME>{stamp}
<ACCESSION-NUMBER>{accession}
<PUBLIC-DOCUMENT-COUNT>1
</SEC-HEADER>
-->
</HEAD><BODY>
<PRE>&lt;SEC-DOCUMENT&gt;{accession}-index.html : {day}
&lt;SEC-HEADER&gt;{accession}.hdr.sgml : {day}
&lt;ACCEPTANCE-DATETIME&gt;{stamp}
ACCESSION NUMBER:\t\t{accession}
&lt;/SEC-HEADER&gt;</PRE></BODY></HTML>"""


def accession(number: int) -> str:
    return f"0000000001-24-{number:06d}"


def header(number: int, stamp: str) -> str:
    return HEADER.format(accession=accession(number), day=stamp[:8], stamp=stamp)


def arrays(rows: list[tuple]) -> dict:
    """Rows of (number, form, filing day, accepted, items, document)."""
    return {
        "accessionNumber": [accession(r[0]) for r in rows],
        "form": [r[1] for r in rows],
        "filingDate": [r[2] for r in rows],
        "reportDate": [""] * len(rows),
        "acceptanceDateTime": [r[3] for r in rows],
        "items": [r[4] for r in rows],
        "primaryDocument": [r[5] for r in rows],
    }


class Wire:
    """The SEC, made up. The times of the rows are the true ones, on the clock of `zone`.

    The list shows them as they are written, with a Z behind them whatever their clock is, as the
    SEC's list does. The header of each filing holds the true time in New York.
    """

    zone = "America/New_York"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.listed: dict[int, str] = {}  # another time in the list for a number
        self.headers: dict[int, str | None] = {}  # another page for a number; None for no page
        self.now = 0.0
        self.status = 200
        self.recent = [
            (4, "4", "2024-01-26", "2024-01-26T18:30:00.000Z", "", "xslF345X05/own.xml"),
            (3, "8-K", "2024-01-25", "2024-01-25T16:05:12.000Z", "2.02,9.01", "a.htm"),
            (2, "424B2", "2024-01-25", "2024-01-25T07:01:00.000Z", "", "b.htm"),
        ]
        self.older = [(1, "8-K", "2023-10-26", "2023-10-26T16:05:00.000Z", "2.02", "c.htm")]
        self.documents = {"own.xml": FORM4.format(who=7, code="P")}

    def rows(self, cik: int) -> list[tuple]:
        return [*self.recent, *self.older]

    def list_of(self, rows: list[tuple]) -> dict:
        return arrays([(*r[:3], self.listed.get(r[0], r[3]), *r[4:]) for r in rows])

    def archive(self, url: str) -> httpx.Response:
        """A document of a filing, or the page with its header."""
        cik, _, name = url.split("/data/")[1].split("/")
        if not name.endswith("-index-headers.html"):
            return httpx.Response(200, text=self.documents[name].replace("ISSUER", cik.zfill(10)))
        number = int(name.removesuffix("-index-headers.html")[-6:])
        if number in self.headers:
            page = self.headers[number]
            return httpx.Response(404) if page is None else httpx.Response(200, text=page)
        (taken,) = (r[3] for r in self.rows(int(cik)) if r[0] == number)
        local = pd.Timestamp(taken[:19], tz=self.zone).tz_convert("America/New_York")
        return httpx.Response(200, text=header(number, f"{local:%Y%m%d%H%M%S}"))

    def opened(self) -> list[int]:
        """The numbers of the filings whose header was asked for, in this order."""
        pages = [url for url in self.calls if url.endswith("-index-headers.html")]
        return [int(url.removesuffix("-index-headers.html")[-6:]) for url in pages]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert request.headers["User-Agent"] == CONTACT
        self.calls.append(url)
        if self.status != 200:
            return httpx.Response(self.status, text=CONTACT)
        if url.endswith("company_tickers.json"):
            body = {"0": {"cik_str": 1, "ticker": "AAA-B", "title": "Made up"}}
        elif url.endswith("-001.json"):
            body = self.list_of(self.older)
        elif "/Archives/" in url:
            return self.archive(url)
        else:
            files = [{"name": "CIK0000000001-submissions-001.json", "filingTo": "2023-12-31"}]
            body = {"cik": "1", "filings": {"recent": self.list_of(self.recent), "files": files}}
        return httpx.Response(200, json=body)

    def client(self) -> SecClient:
        def sleep(seconds: float) -> None:
            self.now += seconds

        return SecClient(httpx.MockTransport(self), lambda: self.now, sleep)
