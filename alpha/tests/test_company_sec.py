"""The SEC door and the list of filings, against the made-up SEC of `sec_wire.py`."""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import filings as fl
from alpha_terminal.company.sec import CompanyError, SecClient, cik_of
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
