"""`filings`: what a company filed and when it could be known, on the made-up SEC of `sec_wire`."""

from __future__ import annotations

from datetime import timedelta

import httpx
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import report
from alpha_terminal.company.report import filings
from alpha_terminal.company.sec import SecClient
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.text import MAX_TEXT
from sec_wire import CONTACT, NOW, Wire


@pytest.fixture
def wire() -> Wire:
    owner_settings.save_sec_contact(CONTACT)
    return Wire()


def told(wire: Wire, symbol: str = "AAA.B", count: int = 10) -> str:
    return filings(symbol, count, client=wire.client(), now=NOW)


def test_the_filings_with_the_moment_each_was_known(wire: Wire) -> None:
    before = read_rows()
    text = told(wire)
    lines = text.splitlines()
    assert lines[0] == "Made up (AAA.B): filings with the SEC since 2016-01-01."
    assert lines[1] == "8-K: 2, 4: 1."
    assert lines[2] == "Earnings reports: 2, the first 2023-10-26, the newest 2024-01-25."
    # Form 4 is counted and not listed, the newest filing stands first.
    assert lines[4:6] == [
        "8-K, 2024-01-25 21:05 UTC: results; papers added",
        "8-K, 2023-10-26 20:05 UTC: results",
    ]
    assert "424B2" not in text
    assert text.endswith("The company may have told the news earlier in a press release.")
    assert "at the latest" not in text and "must still be opened" not in text
    # Only the two filings listed were opened for their time.
    assert wire.opened() == [3, 1]
    assert read_rows() == before


def test_a_filing_from_before_2016_is_never_counted(wire: Wire) -> None:
    # The newest block of the list can reach back past 2016, and so can an older page.
    wire.recent.append((9, "8-K", "2009-02-10", "2009-02-10T16:05:00.000Z", "2.02", "o.htm"))
    wire.older += [
        (8, "8-K", "2016-01-01", "2016-01-01T10:00:00.000Z", "2.02", "p.htm"),
        (7, "8-K", "2015-12-31", "2015-12-31T16:05:00.000Z", "2.02", "q.htm"),
    ]
    first = told(wire)
    # A day later the newest block alone is read, and it still holds the filing of 2009.
    again = filings("AAA.B", client=wire.client(), now=NOW + timedelta(days=1))
    assert len([url for url in wire.calls if "/submissions/" in url]) == 3
    for text in (first, again):
        assert text.splitlines()[:3] == [
            "Made up (AAA.B): filings with the SEC since 2016-01-01.",
            "8-K: 3, 4: 1.",
            "Earnings reports: 3, the first 2016-01-01, the newest 2024-01-25.",
        ]
        assert "2009" not in text and "2015" not in text


def test_only_the_newest_are_listed_and_an_unknown_item_keeps_its_number(wire: Wire) -> None:
    wire.recent.insert(
        0, (5, "8-K/A", "2024-02-28", "2024-02-28T16:01:00.000Z", "5.02, 6.03", "d.htm")
    )
    wire.recent.insert(0, (6, "10-K", "2024-02-29", "2024-02-29T16:01:00.000Z", "", "e.htm"))
    text = told(wire, count=2)
    assert "\n10-K, 2024-02-29 21:01 UTC\n" in text
    assert "\n8-K/A, 2024-02-28 21:01 UTC: a change of director or officer; item 6.03\n" in text
    assert "2024-01-25 21:05" not in text
    assert "10-K: 1, 8-K: 2, 8-K/A: 1, 4: 1." in text
    # The correction is not one more report.
    assert "Earnings reports: 2," in text


def test_a_filing_without_its_time_is_told_with_a_safe_moment(wire: Wire) -> None:
    wire.headers[3] = None
    text = told(wire)
    # The first morning after the 25th in New York, and never the time of the list.
    assert "8-K, at the latest 2024-01-26 11:00 UTC: results; papers added" in text
    assert "8-K, 2023-10-26 20:05 UTC: results" in text
    assert "The SEC gave no time for 1 filing." in text
    assert "never too early, but up to one trading day late." in text


def test_times_that_take_too_long_are_left_for_the_next_question(wire: Wire, monkeypatch) -> None:
    monkeypatch.setattr(report, "SECONDS", 0)
    text = told(wire)
    assert wire.opened() == []
    assert text.count("at the latest") == 2
    assert "2 filings must still be opened to see when the SEC took them" in text
    assert "Ask again to go on." in text


def test_an_empty_answer_is_unknown_and_never_none(wire: Wire) -> None:
    wire.recent, wire.older = [], []
    assert told(wire) == "Unknown: the SEC's list holds no filings for AAA.B."


def test_without_results_the_reports_are_unknown(wire: Wire) -> None:
    wire.recent = [(4, "6-K", "2024-01-26", "2024-01-26T07:30:00.000Z", "", "a.htm")]
    wire.older = []
    text = told(wire)
    assert "Earnings reports: unknown. This company files none as an 8-K with item 2.02." in text
    assert "none." not in text


def test_only_form_4_has_no_list(wire: Wire) -> None:
    wire.recent, wire.older = wire.recent[:1], []
    text = told(wire)
    assert "4: 1." in text
    assert "The list holds no other form than Form 4." in text


def test_a_company_that_is_unknown_or_a_missing_contact_is_one_sentence(wire: Wire) -> None:
    assert told(wire, "ZZZ") == (
        "The SEC has no company with the ticker ZZZ, so its filings are unknown."
    )
    owner_settings.save_sec_contact("")
    client = SecClient(httpx.MockTransport(lambda r: pytest.fail("a request was made")))
    text = filings("AAA.B", client=client, now=NOW)
    assert text == owner_settings.SEC_CONTACT_MISSING


def test_a_count_below_one_is_one_sentence(wire: Wire) -> None:
    assert told(wire, count=0) == "count must be 1 or more: it is the number of filings to list."
    assert wire.calls == []


def test_a_long_list_stays_short_and_says_what_is_left_out(wire: Wire) -> None:
    items = "1.01,2.05,2.06,3.01,4.01,4.02,5.02,5.07,7.01,8.01,9.01"
    wire.recent += [
        (100 + n, "8-K", "2024-01-10", f"2024-01-10T16:{n:02d}:00.000Z", items, "x.htm")
        for n in range(60)
    ]
    text = told(wire, count=100)
    assert len(text) < MAX_TEXT
    listed = text.count("8-K, 20")
    assert f"{62 - listed} more are not shown to keep this short." in text
