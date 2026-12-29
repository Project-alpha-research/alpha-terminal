"""One polite client for the SEC's free files.

Carried from Project-ALPHA (`alpha_data.context.sec_http`), with httpx in place of urllib. The SEC
allows 10 requests a second and wants a name and an address with each; this client starts at most 5
a second, one after the other, and takes the contact from the owner's setting. It talks to the
SEC's two hosts only and follows no redirect. A document of the archive never changes, so it is
kept on disk and asked for once. The contact is never part of an error text or of a kept file.
An empty answer is a fault of the moment (`SecEmpty`): it is never kept, and an older copy stays.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from alpha_terminal.files import write_whole
from alpha_terminal.owner_settings import OwnerSettingError, sec_contact
from alpha_terminal.paths import state_dir

FOLDER = "company"
HOSTS = ("https://www.sec.gov/", "https://data.sec.gov/")
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
SECONDS_APART = 0.2
TIMEOUT = 30.0
MAX_BYTES = 64 * 1024 * 1024
_PATH = re.compile(r"[A-Za-z0-9_./-]+")
_ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")


class CompanyError(ValueError):
    """The question cannot be answered; the message is one plain sentence."""


class SecUnavailable(CompanyError):
    """The server refused or did not answer; the next request would end the same way."""


class ContactMissing(CompanyError):
    """The owner gave no usable contact, so nothing was asked."""


class SecEmpty(CompanyError):
    """The SEC answered with nothing in it; a copy from before still holds."""


class SecNotFound(SecEmpty):
    """The SEC has no file at this address."""


def unknown(error: CompanyError, what: str) -> CompanyError:
    """The same kind of error, whose text also says that `what` is unknown because of it."""
    said = str(error)
    if isinstance(error, ContactMissing) or "unknown" in said:
        return error
    # A text that ends with an advice keeps it whole.
    joined = f"{said} So {what}" if ". " in said else f"{said.removesuffix('.')}, so {what}"
    return type(error)(f"{joined} are unknown.")


class SecClient:
    """`transport`, `clock` and `sleep` are for tests."""

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx.Client(transport=transport, timeout=TIMEOUT, follow_redirects=False)
        self._clock, self._sleep = clock, sleep
        self._last: float | None = None
        self.calls = 0

    def get(self, url: str) -> bytes:
        try:
            contact = sec_contact()
        except OwnerSettingError as error:
            raise ContactMissing(str(error)) from None
        host = next((h for h in HOSTS if url.startswith(h)), None)
        path = url[len(host) :] if host else ""
        if not _PATH.fullmatch(path) or ".." in path.split("/"):
            raise CompanyError("That address is not a file of the SEC.")
        if self._last is not None:
            wait = SECONDS_APART - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()
        self.calls += 1
        try:
            answer = self._http.get(url, headers={"User-Agent": contact})
        except (httpx.HTTPError, OSError):
            raise SecUnavailable("The SEC's server did not answer. Try again later.") from None
        if answer.status_code in (403, 429):
            raise SecUnavailable(
                "The SEC's server refused the request. Check your SEC contact in the ALPHA "
                "panel, wait ten minutes, then ask again."
            )
        if answer.status_code == 404:
            raise SecNotFound("The SEC has no such file.")
        if answer.status_code != 200:
            raise CompanyError(f"The SEC's server answered with code {answer.status_code}.")
        if len(answer.content) > MAX_BYTES:
            raise CompanyError("The SEC's answer is too large to read.")
        return answer.content

    def json(self, url: str) -> dict[str, Any]:
        raw = self.get(url)
        body = _parsed(raw)
        if body is None:
            kind = SecEmpty if raw.strip() in (b"", b"[]") else CompanyError
            raise kind("The SEC's answer could not be read.")
        return body

    def document(self, cik: str, accession: str, name: str) -> bytes:
        """A filed document; from disk when it was read before."""
        # The list names the page drawn for a browser; the plain XML has the same name without it.
        plain = re.sub(r"^xsl[^/]*/", "", name)
        if not _ACCESSION.fullmatch(accession) or not re.fullmatch(r"[A-Za-z0-9_.-]+", plain):
            raise CompanyError("The SEC's list names a document that cannot be read.")
        url = f"{_folder_of(cik, accession)}{plain}"
        folder = state_dir() / FOLDER / "documents"
        kept = folder / hashlib.sha256(url.encode()).hexdigest()
        if kept.exists():
            return kept.read_bytes()
        raw = self.get(url)
        write_whole(kept, raw)
        return raw

    def header(self, cik: str, accession: str) -> bytes:
        """The small page with the header of a filing; `accepted.py` keeps what is used of it."""
        if not _ACCESSION.fullmatch(accession):
            raise CompanyError("The SEC's list names a filing that cannot be read.")
        return self.get(f"{_folder_of(cik, accession)}{accession}-index-headers.html")


def _folder_of(cik: str, accession: str) -> str:
    return f"{ARCHIVE}{int(cik)}/{accession.replace('-', '')}/"


def cik_of(symbol: str, client: SecClient | None) -> tuple[str, str]:
    """The SEC's ten-digit company number and name for a US ticker; the list is kept a week.

    A list without a company is never kept, and an older one is used in its place.
    Without a client nothing is asked, and the list on disk counts however old it is.
    """
    kept = state_dir() / FOLDER / "tickers.json"
    wanted = symbol.strip().upper().replace(".", "-")
    held = _companies(_parsed(kept.read_bytes())) if kept.exists() else []
    if client is None and not held:
        raise CompanyError("The SEC's list of companies was not read yet.")
    if client and not (held and time.time() - kept.stat().st_mtime < 7 * 86_400):
        try:
            body = client.json(TICKERS)
        except SecEmpty:
            if not held:
                raise
            body = {}
        if found := _companies(body):
            write_whole(kept, json.dumps(body).encode())
            held = found
    for row in held:
        if str(row["ticker"]).upper() == wanted:
            return str(int(row["cik_str"])).zfill(10), str(row.get("title") or wanted)
    raise CompanyError(
        f"The SEC has no company with the ticker {symbol}, so its filings are unknown."
    )


def _companies(body: dict | None) -> list[dict]:
    return [row for row in (body or {}).values() if isinstance(row, dict) and row.get("ticker")]


def _parsed(raw: bytes) -> dict | None:
    try:
        body = json.loads(raw)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None
