"""When a filing could be known: from its own header, and until then at a moment never too early.

The SEC's list is made up in the three forms that were reported of it: in UTC, in New York time
marked as UTC, and late by New York's distance from UTC.
"""

from __future__ import annotations

import json
from datetime import timedelta

import httpx
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import accepted
from alpha_terminal.company import filings as fl
from alpha_terminal.company.sec import SecClient
from sec_wire import CONTACT, NOW, Wire, accession, header

NEW_YORK = "America/New_York"
# Results after the close of New York and forms of its evening, true New York times.
TAKEN = {
    1: "2023-01-26T16:30:05",
    2: "2023-02-02T18:30:10",
    3: "2023-04-27T16:30:20",
    4: "2023-07-27T16:01:00",
    5: "2023-10-26T16:30:11",
    6: "2024-01-25T21:55:12",
}


@pytest.fixture
def wire() -> Wire:
    owner_settings.save_sec_contact(CONTACT)
    made = Wire()
    rows = [(n, "4", t[:10], f"{t}.000Z", "", f"{n}.xml") for n, t in TAKEN.items()]
    made.recent, made.older = rows[::-1], []
    return made


def true_time(number: int) -> pd.Timestamp:
    return pd.Timestamp(TAKEN[number], tz=NEW_YORK).tz_convert("UTC")


def in_list(number: int, form: str) -> str:
    """The true time as the SEC's list tells it in one of its three forms."""
    local = pd.Timestamp(TAKEN[number], tz=NEW_YORK)
    shown = {
        "utc": local.tz_convert("UTC").tz_localize(None),
        "new york": local.tz_localize(None),
        "late": local.tz_convert("UTC").tz_localize(None) - local.utcoffset(),
    }[form]
    return f"{shown:%Y-%m-%dT%H:%M:%S}.000Z"


def by_number(found: fl.Filings, column: str) -> dict[int, pd.Timestamp]:
    return {
        int(a[-6:]): t for a, t in zip(found.table["accession"], found.table[column], strict=True)
    }


def spans(found: fl.Filings) -> list[tuple]:
    numbers = [int(a[-6:]) for a in found.table["accession"]]
    return list(zip(numbers, *fl.taken_between(found.table), strict=True))


def everything(found: fl.Filings, client: SecClient | None, **more):
    return fl.read_times(found, found.table["form"].ne(""), client, **more)


@pytest.mark.parametrize(
    "forms",
    [
        ("new york",) * 4 + ("utc",) * 2,
        ("new york",) * 4 + ("late",) * 2,
        ("utc",) * 4 + ("new york",) * 2,
        ("late", "utc", "new york", "late", "utc", "new york"),
    ],
)
def test_a_list_that_changes_its_clock_never_makes_a_filing_known_too_early(
    wire: Wire, forms
) -> None:
    wire.listed = {n: in_list(n, form) for n, form in enumerate(forms, 1)}
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    # Only the list was read: no time is told, and none is too early or more than a day late.
    assert wire.opened() == []
    assert found.table["accepted_at"].isna().all()
    for number, first, last in spans(found):
        assert first <= true_time(number) <= last
    for number, known in by_number(found, "known_from").items():
        assert pd.Timedelta(0) < known - true_time(number) < pd.Timedelta(days=1)
    timed, read = everything(found, wire.client())
    assert (read.left, read.missing, read.why) == (0, 0, "")
    truth = {n: true_time(n) for n in TAKEN}
    assert by_number(timed, "accepted_at") == truth
    assert by_number(timed, "known_from") == truth
    assert spans(timed) == [(n, truth[n], truth[n]) for n in TAKEN]


def test_rows_that_come_later_on_another_clock_move_no_earlier_row(wire: Wire) -> None:
    newest, wire.recent = wire.recent[:2], wire.recent[2:]
    first = fl.load_filings("AAA.B", wire.client(), NOW)
    wire.recent = [*newest, *wire.recent]
    wire.listed = {n: in_list(n, "utc") for n in (5, 6)}
    later = fl.load_filings("AAA.B", wire.client(), NOW + timedelta(days=1))
    pd.testing.assert_frame_equal(later.table.iloc[:4], first.table)


def test_winter_summer_and_the_two_hours_of_a_clock_change() -> None:
    def utc(stamp: str) -> str:
        return f"{accepted.moment_of(stamp):%Y-%m-%d %H:%M:%S}"

    assert utc("20240125160512") == "2024-01-25 21:05:12"
    assert utc("20240725160512") == "2024-07-25 20:05:12"
    # On the days of the change, before it and after it.
    assert utc("20240310015959") == "2024-03-10 06:59:59"
    assert utc("20240310030000") == "2024-03-10 07:00:00"
    # 01:30 comes twice on 3 November: the second one is taken, so it is never too early.
    assert utc("20241103013000") == "2024-11-03 06:30:00"
    assert utc("20241103005959") == "2024-11-03 04:59:59"
    assert utc("20241103020000") == "2024-11-03 07:00:00"
    # 02:30 does not exist on 10 March: again the later reading.
    assert utc("20240310023000") == "2024-03-10 07:30:00"


def test_a_filing_after_the_close_is_known_from_six_on_its_filing_day(wire: Wire) -> None:
    # Taken on Thursday at 18:10 in New York with Friday's date: shown on Friday at 06:00.
    late = (1, "8-K", "2024-01-26", "2024-01-25T18:10:00.000Z", "2.02", "a.htm")
    # Taken on Thursday at 16:05 with Thursday's date: shown at once.
    same = (2, "8-K", "2024-01-25", "2024-01-25T16:05:00.000Z", "2.02", "a.htm")
    wire.recent = [late, same]
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    # Until the header is read: the first morning after the filing day, here Monday and Friday.
    assert {n: str(t) for n, t in by_number(found, "known_from").items()} == {
        1: "2024-01-29 11:00:00+00:00",
        2: "2024-01-26 11:00:00+00:00",
    }
    timed, _ = everything(found, wire.client())
    assert {n: str(t) for n, t in by_number(timed, "known_from").items()} == {
        1: "2024-01-26 11:00:00+00:00",
        2: "2024-01-25 21:05:00+00:00",
    }
    assert str(by_number(timed, "accepted_at")[1]) == "2024-01-25 23:10:00+00:00"


def test_a_filing_day_after_the_day_it_was_taken_counts(wire: Wire) -> None:
    # Taken on 24 December 2024 at 10:00, a day on which the SEC was closed by an order of the
    # president. The list of US holidays does not know it; the filing day does.
    wire.recent = [(1, "8-K", "2024-12-26", "2024-12-24T10:00:00.000Z", "2.02", "a.htm")]
    timed, _ = everything(fl.load_filings("AAA.B", wire.client(), NOW), wire.client())
    assert str(by_number(timed, "accepted_at")[1]) == "2024-12-24 15:00:00+00:00"
    assert str(by_number(timed, "known_from")[1]) == "2024-12-26 11:00:00+00:00"


def test_a_filing_day_set_back_by_the_sec_is_not_known_before_it_was_taken(wire: Wire) -> None:
    # The SEC may give a filing an earlier day after a fault. The list's own time then counts too.
    wire.recent = [(1, "8-K", "2024-01-24", "2024-01-25T16:05:00.000Z", "2.02", "a.htm")]
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    assert by_number(found, "known_from")[1] >= pd.Timestamp("2024-01-25 21:05", tz="UTC")


# Taken in New York, the filing day after the SEC set it back, and when it was shown (UTC).
SET_BACK = [
    ("2024-01-25T18:10:00", "2024-01-25", "2024-01-26 11:00"),
    ("2024-07-25T21:59:00", "2024-07-24", "2024-07-26 10:00"),
    ("2024-01-26T19:30:00", "2024-01-26", "2024-01-29 11:00"),  # over a weekend
    ("2023-11-22T19:30:00", "2023-11-20", "2023-11-24 11:00"),  # over Thanksgiving
]


@pytest.mark.parametrize("form", ["utc", "new york", "late"])
@pytest.mark.parametrize(("taken", "day", "shown"), SET_BACK)
def test_an_evening_filing_is_never_known_before_the_next_morning(
    wire: Wire, monkeypatch, taken: str, day: str, shown: str, form: str
) -> None:
    monkeypatch.setitem(TAKEN, 1, taken)
    wire.recent = [(1, "8-K", day, f"{taken}.000Z", "2.02", "a.htm")]
    wire.listed = {1: in_list(1, form)}
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    assert by_number(found, "known_from")[1] >= pd.Timestamp(shown, tz="UTC")
    timed, _ = everything(found, wire.client())
    assert by_number(timed, "known_from")[1] == pd.Timestamp(shown, tz="UTC")
    assert by_number(timed, "accepted_at")[1] == true_time(1)


def test_form_4_is_shown_in_the_evening_of_its_day(wire: Wire) -> None:
    timed, _ = everything(fl.load_filings("AAA.B", wire.client(), NOW), wire.client())
    assert by_number(timed, "known_from")[6] == pd.Timestamp("2024-01-26 02:55:12", tz="UTC")


@pytest.mark.parametrize(
    ("day", "listed"),
    [
        ("", "2024-01-25T16:05:00.000Z"),
        ("2024-13-01", "2024-01-25T16:05:00.000Z"),
        ("2024-01-25", "2024-01-45T16:05:00.000Z"),
        ("2024-01-25", ""),
    ],
)
def test_a_row_without_a_real_day_or_time_is_left_out(wire: Wire, day: str, listed: str) -> None:
    wire.recent = [(9, "8-K", day, listed, "2.02", "a.htm"), *wire.recent]
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    assert sorted(by_number(found, "known_from")) == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    "page",
    [
        None,
        "<html>nothing here</html>",
        header(6, "20240125215512").replace("ACCEPTANCE", "OTHER"),
        header(6, "20240125215512").replace("&gt;20240125", "&gt;20240126"),
        header(6, "20240199215512"),
        header(6, "99991231235959"),
        header(5, "20240125215512"),
    ],
)
def test_a_missing_or_doubtful_header_leaves_the_safe_moment(wire: Wire, page) -> None:
    wire.headers[6] = page
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    timed, read = everything(found, wire.client())
    assert (read.left, read.missing, read.why) == (0, 1, "")
    assert pd.isna(by_number(timed, "accepted_at")[6])
    assert by_number(timed, "known_from")[6] == by_number(found, "known_from")[6]
    assert by_number(timed, "accepted_at")[5] == true_time(5)
    said = " ".join(accepted.time_lines(read))
    assert "The SEC gave no time for 1 filing" in said
    assert "never too early" in said
    # Not asked again on the same day, and again after it.
    asked = len(wire.calls)
    assert everything(found, wire.client())[1].missing == 1
    assert len(wire.calls) == asked
    kept = fl.state_dir() / "company" / found.cik / accepted.FILE
    held = json.loads(kept.read_bytes())
    held[accession(6)] = "2024-01-01"
    kept.write_text(json.dumps(held))
    # Without a client nothing is asked, and it still counts as missing.
    assert everything(found, None)[1].missing == 1
    del wire.headers[6]
    timed, read = everything(found, wire.client())
    assert (read.missing, by_number(timed, "accepted_at")[6]) == (0, true_time(6))


def test_many_pages_without_a_time_end_the_reading(wire: Wire) -> None:
    # If the SEC stops giving this page, thousands of useless requests must not follow.
    wire.headers = dict.fromkeys(TAKEN)
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    _, read = everything(found, wire.client())
    assert wire.opened() == [6, 5, 4]
    assert (read.left, read.missing) == (3, 3)
    assert "3 filings in a row" in read.why


def test_a_kill_between_two_reads_loses_nothing(wire: Wire) -> None:
    found = fl.load_filings("AAA.B", wire.client(), NOW)

    def killed(request: httpx.Request) -> httpx.Response:
        if len(wire.opened()) == 2:
            raise KeyboardInterrupt
        return wire(request)

    with pytest.raises(KeyboardInterrupt):
        everything(found, SecClient(httpx.MockTransport(killed), sleep=lambda s: None))
    assert wire.opened() == [6, 5]
    folder = fl.state_dir() / "company" / found.cik
    assert not list(folder.glob("*.tmp"))
    timed, read = everything(found, wire.client())
    # The newest first, and none twice.
    assert wire.opened() == [6, 5, 4, 3, 2, 1]
    assert (read.left, by_number(timed, "accepted_at")) == (0, {n: true_time(n) for n in TAKEN})
    # A file that a crash of the machine cut short is read as empty, and never as a time.
    (folder / accepted.FILE).write_text('{"0000000001-24-0000')
    assert fl.load_filings("AAA.B", wire.client(), NOW).table["accepted_at"].isna().all()


def test_the_reading_stops_when_its_time_is_used_and_says_what_is_left(wire: Wire) -> None:
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    timed, read = everything(found, wire.client(), seconds=0.5, clock=lambda: wire.now)
    assert wire.opened() == [6, 5, 4, 3]
    assert read.left == 2
    known = by_number(timed, "known_from")
    assert known[3] == true_time(3)
    assert known[2] > true_time(2)
    assert accepted.time_lines(read)[0] == (
        "2 filings must still be opened to see when the SEC took them, at most 5 a second, so at "
        "least 1 second. Ask again to go on."
    )
    assert accepted.waiting_line(12_000, "report") == (
        "12,000 reports must still be opened to see when the SEC took them, at most 5 a second, "
        "so at least 40 minutes. Ask again to go on."
    )
    assert everything(found, wire.client(), seconds=0)[1].left == 2
    assert len(wire.opened()) == 4


def test_the_requests_keep_their_distance(wire: Wire) -> None:
    client = wire.client()
    found = fl.load_filings("AAA.B", client, NOW)
    everything(found, client)
    # The tickers, the list, its older page and six headers: nine requests, eight pauses.
    assert len(wire.calls) == 9
    assert wire.now == pytest.approx(8 * 0.2)


def test_a_server_that_refuses_and_a_missing_contact_end_the_reading(wire: Wire) -> None:
    found = fl.load_filings("AAA.B", wire.client(), NOW)
    wire.status = 403
    timed, read = everything(found, wire.client())
    assert len(wire.opened()) == 1
    assert (read.left, read.missing) == (6, 0)
    assert "refused the request" in read.why
    assert timed.table["known_from"].equals(found.table["known_from"])
    wire.status = 200
    owner_settings.save_sec_contact("")
    _, read = everything(found, SecClient(httpx.MockTransport(lambda r: pytest.fail("asked"))))
    assert (read.left, read.why) == (6, owner_settings.SEC_CONTACT_MISSING)
