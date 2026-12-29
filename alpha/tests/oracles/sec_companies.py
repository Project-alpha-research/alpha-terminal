"""A made-up SEC with several companies, each with its own list of filings. No network."""

from __future__ import annotations

import httpx
from sec_wire import CONTACT, Wire


class Companies(Wire):
    """`lists` holds the rows of each ticker, as `sec_wire.arrays` takes them; the times are UTC.

    A number stands for another filing in each list, so `listed` and `headers` hold for all of them.
    After `refuse_after` lists the server refuses, as the SEC does when it is asked too much.
    """

    zone = "UTC"

    def __init__(self, lists: dict[str, list[tuple]]) -> None:
        super().__init__()
        self.lists = lists
        self.refuse_after: int | None = None

    def rows(self, cik: int) -> list[tuple]:
        return list(self.lists.values())[cik - 1]

    def asked(self) -> list[str]:
        """The lists that were asked for, by ticker."""
        numbers = [url[-15:-5] for url in self.calls if "/submissions/" in url]
        return [list(self.lists)[int(number) - 1] for number in numbers]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert request.headers["User-Agent"] == CONTACT
        self.calls.append(url)
        if url.endswith("company_tickers.json"):
            body = {
                str(n): {"cik_str": n, "ticker": ticker, "title": f"Company {ticker}"}
                for n, ticker in enumerate(self.lists, 1)
            }
            return httpx.Response(200, json=body)
        if "/Archives/" in url:
            return self.archive(url) if self.status == 200 else httpx.Response(self.status)
        asked = self.asked()
        if self.refuse_after is not None and len(asked) > self.refuse_after:
            return httpx.Response(429, text=CONTACT)
        rows = self.lists[asked[-1]]
        body = {"filings": {"recent": self.list_of(rows), "files": []}}
        return httpx.Response(200, json=body)
