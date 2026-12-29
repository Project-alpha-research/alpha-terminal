"""The SEC door and the list of filings, against the made-up SEC of `sec_wire.py`."""

from __future__ import annotations

import os
from datetime import date, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import filings as fl
from alpha_terminal.company import report
from alpha_terminal.company.facts import load_facts
from alpha_terminal.company.sec import FOLDER, CompanyError, SecClient, SecUnavailable, cik_of
from alpha_terminal.paths import state_dir
from sec_wire import CONTACT, NOW, Wire


@pytest.fixture
def wire() -> Wire:
    owner_settings.save_sec_contact(CONTACT)
    return Wire()


def test_without_a_contact_no_request_is_made() -> None:
    with pytest.raises(CompanyError, match="SEC contact"):
        SecClient(httpx.MockTransport(lambda r: pytest.fail("no request"))).get(
            "https://data.sec.gov/submissions/a.json"
        )


def test_client_waits_stays_on_the_sec_and_never_repeats_the_contact(wire: Wire) -> None:
    client = wire.client()
    for _ in range(3):
        client.get("https://data.sec.gov/submissions/CIK1.json")
    assert wire.now == pytest.approx(0.4)
    for url in (
        "http://www.sec.gov/a",
        "https://www.sec.gov@evil.invalid/a",
        "https://www.sec.gov/../a",
        "https://www.sec.gov/a?b=c",
    ):
        with pytest.raises(CompanyError, match="not a file of the SEC"):
            client.get(url)
    for status, words in ((403, "SEC contact"), (302, "302"), (404, "no such file"), (500, "500")):
        wire.status = status
        with pytest.raises(CompanyError, match=words) as said:
            client.get("https://data.sec.gov/submissions/CIK1.json")
        assert "example.invalid" not in str(said.value)


def test_ticker_with_a_dot_and_an_unknown_one(wire: Wire) -> None:
    client = wire.client()
    assert cik_of("AAA.B", client) == ("0000000001", "Made up")
    with pytest.raises(CompanyError, match="unknown"):
        cik_of("ZZZ", client)
    assert len(wire.calls) == 1


def test_filings_are_read_once_and_kept(wire: Wire) -> None:
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    assert (found.cik, found.covered_from) == ("0000000001", fl.SINCE)
    # The price sheet is not kept.
    assert found.table["form"].tolist() == ["8-K", "8-K", "4"]
    assert fl.is_earnings(found.table).tolist() == [True, True, False]
    assert len(wire.calls) == 3
    fl.load_filings("AAA.B", wire.client(), NOW + timedelta(hours=1))
    assert len(wire.calls) == 3
    # A day later one new filing; the older page is not asked for again, and an old row stays.
    wire.recent[1] = (3, "8-K", "2024-01-25", "2024-01-25T09:00:00.000Z", "9.01", "a.htm")
    wire.recent.insert(0, (5, "8-K", "2024-02-28", "2024-02-28T16:01:00.000Z", "2.02", "d.htm"))
    later = fl.load_filings("AAA.B", wire.client(), NOW + timedelta(days=1))
    assert len(wire.calls) == 4
    assert len(later.table) == 4
    pd.testing.assert_frame_equal(later.table.iloc[:3], found.table)
    assert later.covered_from == date(2016, 1, 1)


EMPTY = [(200, b""), (200, b"{}"), (200, b"[]"), (404, b"")]
NO_FILINGS = b"""{"filings": {"files": [], "recent": {"accessionNumber": [], "form": [],
"filingDate": [], "reportDate": [], "acceptanceDateTime": [], "items": [],
"primaryDocument": []}}}"""


def giving(wire: Wire, part: str, status: int, content: bytes) -> SecClient:
    """The SEC of `wire`, with this one answer for each address that holds `part`."""

    def answer(request: httpx.Request) -> httpx.Response:
        full = wire(request)
        return httpx.Response(status, content=content) if part in str(request.url) else full

    return SecClient(httpx.MockTransport(answer), sleep=lambda s: None)


@pytest.mark.parametrize(("status", "content"), [*EMPTY, (200, NO_FILINGS)])
def test_an_empty_list_of_filings_is_unknown_and_never_kept(wire: Wire, status, content) -> None:
    empty = giving(wire, "/submissions/", status, content)
    assert "unknown" in report.filings("AAA.B", client=empty, now=NOW).lower()
    asked = len(wire.calls)
    # The SEC is well again at the same moment.
    full = fl.load_filings("AAA.B", wire.client(), NOW)
    assert len(full.table) == 3
    assert len(wire.calls) > asked
    # The copy grew old: it stays, keeps its day, and each question asks again.
    for _ in range(2):
        asked = len(wire.calls)
        held = fl.load_filings("AAA.B", empty, NOW + timedelta(days=2))
        assert len(wire.calls) == asked + 1
        pd.testing.assert_frame_equal(held.table, full.table)
        assert (held.read_at, held.covered_from) == (NOW, full.covered_from)


@pytest.mark.parametrize(
    ("status", "content", "words"),
    [
        (200, b"", "The SEC's answer could not be read, so the filings of AAA.B are unknown."),
        (
            200,
            b"{}",
            "The SEC's list of filings has a form that ALPHA cannot read, so the filings of AAA.B "
            "are unknown.",
        ),
        (404, b"", "The SEC has no such file, so the filings of AAA.B are unknown."),
    ],
)
def test_an_error_says_what_it_means_for_the_question(wire: Wire, status, content, words) -> None:
    empty = giving(wire, "/submissions/", status, content)
    assert report.filings("AAA.B", client=empty, now=NOW) == words


def test_a_server_that_refuses_keeps_its_kind_of_error(wire: Wire) -> None:
    fl.load_filings("AAA.B", wire.client(), NOW)
    with pytest.raises(SecUnavailable, match=r"ask again\. So the filings of AAA\.B are unknown\."):
        fl.load_filings("AAA.B", giving(wire, "/submissions/", 403, b""), NOW + timedelta(days=2))


def test_a_changed_form_of_the_list_is_told_and_not_hidden_by_the_copy(wire: Wire) -> None:
    fl.load_filings("AAA.B", wire.client(), NOW)
    changed = giving(wire, "/submissions/", 200, b'{"filings": {"recent": {"newName": ["a"]}}}')
    with pytest.raises(CompanyError, match="cannot read, so the filings of AAA.B are unknown"):
        fl.load_filings("AAA.B", changed, NOW + timedelta(days=2))


@pytest.mark.parametrize(("status", "content"), EMPTY)
def test_an_empty_list_of_companies_is_unknown_and_never_kept(wire: Wire, status, content) -> None:
    empty = giving(wire, "company_tickers", status, content)
    kept = state_dir() / FOLDER / "tickers.json"
    for load in (fl.load_filings, load_facts):
        with pytest.raises(CompanyError, match="unknown"):
            load("AAA.B", empty, NOW)
        assert not kept.exists()
    assert cik_of("AAA.B", wire.client()) == ("0000000001", "Made up")
    # The list grew old: the fuller copy is used and keeps its day.
    os.utime(kept, (1e9, 1e9))
    asked = len(wire.calls)
    assert cik_of("AAA.B", empty) == ("0000000001", "Made up")
    assert (len(wire.calls), kept.stat().st_mtime) == (asked + 1, 1e9)


def test_an_empty_list_kept_by_an_older_version_is_asked_again(wire: Wire) -> None:
    kept = state_dir() / FOLDER / "tickers.json"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text("{}")
    assert cik_of("AAA.B", wire.client()) == ("0000000001", "Made up")


def test_the_copy_on_disk_is_answered_without_a_request(wire: Wire) -> None:
    assert fl.filings_on_disk("AAA.B", timedelta.max, NOW) is None
    assert wire.calls == []
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    calls, late = len(wire.calls), NOW + timedelta(days=400)
    held = fl.filings_on_disk("AAA.B", timedelta.max, late)
    assert held is not None
    pd.testing.assert_frame_equal(held.table, found.table)
    assert (held.covered_from, held.read_at) == (found.covered_from, NOW)
    assert fl.filings_on_disk("AAA.B", timedelta(days=7), late) is None
    assert fl.filings_on_disk("ZZZ", timedelta.max, late) is None
    # A longer `fresh` asks for the list later, and nothing else changes.
    fl.load_filings("AAA.B", wire.client(), NOW + timedelta(days=6), timedelta(days=7))
    assert len(wire.calls) == calls


def test_match_is_the_bar_before_the_first_open_after_the_filing() -> None:
    days = pd.to_datetime(["2024-01-24", "2024-01-25", "2024-01-26", "2024-01-29"], utc=True)
    bars = np.array([int(d.timestamp()) for d in days])

    def match(text: str) -> int:
        return int(fl.match_bars(bars, [pd.Timestamp(text, tz="UTC")])[0])

    assert match("2024-01-25 21:05") == 1  # known at 21:05, bought at the open of the 26th
    assert match("2024-01-26 00:30") == 2  # after the 26th opened: bought on the 29th
    assert match("2024-01-26 00:00") == 1  # exactly at that open
    assert match("2024-01-27 01:00") == 2  # Friday evening in New York: Monday's open
    assert match("2024-01-23 12:00") == -1
    assert match("2024-01-30 00:00") == -1  # after the last bar: no open is known yet
    moments = [pd.Timestamp("2024-01-25 21:05", tz="UTC")]
    for end in (2, 3, 4):
        assert fl.match_bars(bars[:end], moments)[0] == 1
