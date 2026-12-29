"""Purchases by insiders, against the made-up SEC of `sec_wire.py`."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import filings as fl
from alpha_terminal.company.form4 import clusters, purchases, purchases_in
from alpha_terminal.company.sec import CompanyError
from sec_wire import CONTACT, FORM4, NOW, Wire, accession


@pytest.fixture
def wire() -> Wire:
    owner_settings.save_sec_contact(CONTACT)
    return Wire()


def test_form4_keeps_purchases_only_and_refuses_what_is_not_data(wire: Wire) -> None:
    def raw(code: str, issuer: str = "0000000001") -> bytes:
        return FORM4.format(who=7, code=code).replace("ISSUER", issuer).encode()

    rows = purchases_in(raw("P"), "0000000001")
    assert len(rows) == 1
    assert (rows[0]["owner"], rows[0]["role"], rows[0]["value"]) == ("0000000007", "director", 125)
    assert purchases_in(raw("P", "1"), "0000000001") == rows
    assert purchases_in(raw("M"), "0000000001") == []
    assert purchases_in(raw("P", "0000000009"), "0000000001") is None
    not_data = (b"<!DOCTYPE x><ownershipDocument/>", b"<broken>", b"<ownershipDocument/>")
    for bad in (*not_data, raw("P", ""), raw("P", "abc")):
        with pytest.raises(CompanyError):
            purchases_in(bad, "0000000001")
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    bought = purchases(found, wire.client())
    assert (bought.forms, bought.read, bought.left) == (1, 1, 0)
    # Known from the filing at 18:30 in New York, not from the trade a day earlier.
    assert str(bought.table["known_from"].iloc[0]) == "2024-01-26 23:30:00+00:00"
    # The form, and then its header, because it holds a purchase.
    folder = "/data/1/000000000124000004/"
    assert wire.calls[-2].endswith(f"{folder}own.xml")
    assert wire.calls[-1].endswith(f"{folder}0000000001-24-000004-index-headers.html")
    calls = len(wire.calls)
    assert len(purchases(found, wire.client()).table) == 1
    assert len(wire.calls) == calls
    assert bought.back_to == date(2024, 1, 26)
    none = purchases(found, wire.client(), seconds=-1)
    assert (none.left, none.back_to) == (1, None)


def test_a_refusing_server_stops_the_reading_at_once(wire: Wire) -> None:
    forms = [(n, "4", "2024-01-26", "2024-01-26T18:30:00.000Z", "", f"{n}.xml") for n in (4, 5, 6)]
    wire.recent = forms + wire.recent[1:]
    wire.documents = {f"{n}.xml": FORM4.format(who=n, code="P") for n in (4, 5, 6)}
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    wire.status = 403
    with pytest.raises(CompanyError, match="refused"):
        purchases(found, wire.client())
    assert len(wire.calls) == 4
    wire.status, wire.documents["5.xml"] = 200, "<broken>"
    bought = purchases(found, wire.client())
    assert (bought.read, bought.broken, bought.left) == (2, 1, 0)


def test_only_a_form_with_a_purchase_is_opened_for_its_time(wire: Wire) -> None:
    forms = [(n, "4", "2024-01-26", "2024-01-26T18:30:00.000Z", "", f"{n}.xml") for n in (4, 5, 6)]
    wire.recent = forms + wire.recent[1:]
    wire.documents = {f"{n}.xml": FORM4.format(who=n, code="P") for n in (4, 5, 6)}
    wire.documents["5.xml"] = FORM4.format(who=5, code="A")
    wire.headers[6] = None
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    bought = purchases(found, wire.client())
    assert sorted(wire.opened()) == [4, 6]
    assert (bought.read, bought.untimed) == (3, 1)
    # The one without a time counts from the end of its filing day in New York.
    assert [str(t) for t in bought.table["known_from"]] == [
        "2024-01-26 23:30:00+00:00",
        "2024-01-27 05:00:00+00:00",
    ]


def test_a_form_about_another_company_is_no_purchase_of_this_one(wire: Wire) -> None:
    forms = [(n, "4", "2024-01-26", "2024-01-26T18:30:00.000Z", "", f"{n}.xml") for n in (4, 5, 6)]
    wire.recent = forms + wire.recent[1:]
    wire.documents = {f"{n}.xml": FORM4.format(who=n, code="P") for n in (4, 5, 6)}
    # The company itself bought shares of another one: the SEC lists that form here too.
    wire.documents["6.xml"] = wire.documents["6.xml"].replace("ISSUER", "0000000009")
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    bought = purchases(found, wire.client())
    assert sorted(bought.table["accession"].str[-1]) == ["4", "5"]
    assert (bought.forms, bought.read, bought.others, bought.left) == (3, 2, 1, 0)
    # Its time is not asked for.
    assert sorted(wire.opened()) == [4, 5]


def test_a_refusal_in_the_middle_keeps_what_was_read_and_says_why(wire: Wire) -> None:
    forms = [(n, "4", "2024-01-26", "2024-01-26T18:30:00.000Z", "", f"{n}.xml") for n in (4, 5, 6)]
    wire.recent = forms + wire.recent[1:]
    text = FORM4.format(who=6, code="P")
    wire.documents = {f"{n}.xml": text.replace("ISSUER", "0000000009") for n in (4, 5, 6)}
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    # One form about another company is on disk; the server refuses the next one.
    wire.client().document(found.cik, accession(6), "6.xml")
    wire.status = 403
    bought = purchases(found, wire.client())
    assert (bought.others, bought.read, bought.left) == (1, 0, 2)
    assert "refused the request" in bought.why
    wire.status = 200
    assert purchases(found, wire.client()).why == ""


def test_a_header_that_is_refused_leaves_its_form_for_the_next_call(wire: Wire) -> None:
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    wire.client().document(found.cik, found.table["accession"].iloc[-1], "own.xml")
    wire.status = 403
    with pytest.raises(CompanyError, match="refused"):
        purchases(found, wire.client())
    wire.status = 200
    assert purchases(found, wire.client()).left == 0


def test_three_people_within_thirty_days_are_one_event() -> None:
    day = pd.Timestamp("2024-01-01 21:00", tz="UTC")
    plan = [(0, "a"), (5, "a"), (10, "b"), (29, "c"), (30, "d"), (70, "e"), (99, "f"), (101, "g")]
    table = pd.DataFrame({"known_from": [day + pd.Timedelta(days=d) for d, _ in plan]})
    table["owner"] = [who for _, who in plan]
    assert clusters(table) == [day + pd.Timedelta(days=29)]
    assert clusters(table.iloc[:3]) == []
    assert clusters(table, buyers=2) == [day + pd.Timedelta(days=d) for d in (10, 30, 99)]
