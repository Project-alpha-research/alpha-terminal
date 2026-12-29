"""What a stock does after its earnings: made-up filings on made-up daily bars at 00:00 UTC."""

from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import events, filings
from alpha_terminal.company.events import company_event_days
from alpha_terminal.company.moments import after_moments, move_bars
from alpha_terminal.company.sec import SecClient
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.setup_lab import SetupLabResult, event_days, setup_lab
from sec_wire import CONTACT, Wire

DAY = 86_400
# It is no report.
FORM_4 = (999, "4", "2024-01-25", "2024-01-25T21:30:00.000Z", "", "own.xml")


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    owner_settings.save_sec_contact(CONTACT)
    made = Wire()
    made.zone, made.older = "UTC", []
    monkeypatch.setattr(events, "SecClient", made.client)
    return made


def reports(*moments: str, form: str = "8-K", items: str = "2.02,9.01") -> list[tuple]:
    """Filings at UTC moments, each with the day of its moment as its filing day."""
    rows = [
        (n, form, m[:10], f"{m[:10]}T{m[11:]}:00.000Z", items, "a.htm")
        for n, m in enumerate(moments, 1)
    ]
    return [FORM_4, *rows]


def flat(days: pd.DatetimeIndex, close: dict[int, float] | None = None) -> pd.DataFrame:
    """Bars at 100; `close` changes single closes, and the high with them."""
    closes = np.full(len(days), 100.0)
    for bar, value in (close or {}).items():
        closes[bar] = value
    return pd.DataFrame(
        {
            "ts": days.as_unit("s").asi8,
            "open": 100.0,
            "high": np.maximum(closes, 100.0),
            "low": np.minimum(closes, 100.0),
            "close": closes,
            "volume": 1000.0,
        }
    )


def ask(monkeypatch: pytest.MonkeyPatch, bars: pd.DataFrame, event: str = "earnings", **more):
    monkeypatch.setattr(events, "read_bars", lambda symbol, **_: bars.copy())
    return company_event_days("AAA.B", event, **more)


def planted(count: int = 12, apart: int = 60) -> tuple[pd.DatetimeIndex, list[int]]:
    days = pd.date_range("2018-01-01", periods=apart * count + 20)
    return days, [10 + apart * n for n in range(count)]


def test_a_gain_after_each_report_is_read_beside_random_dates(wire, monkeypatch) -> None:
    days, on = planted()
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    before = len(read_rows())
    got = ask(monkeypatch, flat(days, {b + 1: 104.0 for b in on}))
    one = got.data["horizons"][1]
    assert one["n"] == 12
    assert one["mean"] == pytest.approx(0.04 - 0.002, abs=1e-12)
    assert one["random_mean"] == pytest.approx(-0.002 + 0.04 * 12 / 680, abs=0.0005)
    assert [e["match_ts"] for e in got.data["events"]] == [int(days[b].timestamp()) for b in on]
    text = str(got)
    assert "mean +3.80%" in text
    assert "The entry is the first daily open after the SEC showed the report." in text
    assert "Earnings reports found: 12" in text
    assert len(text) < 3000
    rows = read_rows()
    assert len(rows) == before + 1
    row = rows[-1]
    assert (row["kind"], row["variants"], row["market"]) == ("event_days", 4, "AAA.B|1d")
    assert (row["source"], row["options"]["event"]) == ("setup_lab", "earnings")
    assert row["readings"]["alphaLookaheadChecked"] == got.data["lookahead"]["checked"] > 0


def test_the_bars_begin_at_the_first_report_used(wire, monkeypatch) -> None:
    days, on = planted(3)
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    got = ask(monkeypatch, flat(days))
    assert got.data["bars_from"] == int(days[on[0]].timestamp())
    assert got.data["match_bars"] == [0, 60, 120]


@pytest.mark.parametrize("moment", ["2024-01-26 21:05", "2024-01-26 22:20"])
def test_a_report_on_a_friday_is_bought_on_monday(wire, monkeypatch, moment: str) -> None:
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    wire.recent = reports(moment)
    got = ask(monkeypatch, flat(days))
    (event,) = got.data["events"]
    assert pd.Timestamp(event["match_ts"], unit="s") == pd.Timestamp("2024-01-26")
    assert pd.Timestamp(event["entry_ts"], unit="s") == pd.Timestamp("2024-01-29")


def test_a_report_after_the_sec_closed_on_friday_is_bought_on_tuesday(wire, monkeypatch) -> None:
    # Saturday 01:00 UTC is Friday 20:00 in New York; the SEC shows it on Monday at 06:00.
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    wire.recent = [FORM_4, (1, "8-K", "2024-01-29", "2024-01-27T01:00:00.000Z", "2.02", "a.htm")]
    (event,) = ask(monkeypatch, flat(days)).data["events"]
    assert pd.Timestamp(event["match_ts"], unit="s") == pd.Timestamp("2024-01-29")
    assert pd.Timestamp(event["entry_ts"], unit="s") == pd.Timestamp("2024-01-30")


def test_an_evening_report_is_used_from_its_filing_day(wire, monkeypatch) -> None:
    # Taken on Thursday at 23:10 UTC with Friday's filing day: shown on Friday at 11:00 UTC.
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    wire.recent = [FORM_4, (1, "8-K", "2024-01-26", "2024-01-25T23:10:00.000Z", "2.02", "a.htm")]
    got = ask(monkeypatch, flat(days, {18: 110.0}))
    (event,) = got.data["events"]
    assert pd.Timestamp(event["match_ts"], unit="s") == pd.Timestamp("2024-01-26")
    assert pd.Timestamp(event["entry_ts"], unit="s") == pd.Timestamp("2024-01-29")
    # The price moved on Friday, the first New York day after the evening of the report.
    assert days[18] == pd.Timestamp("2024-01-26")
    assert got.data["move"]["own"] == pytest.approx(0.10)
    assert got.data["move"]["others"] == pytest.approx(0.0)


def test_a_filing_day_that_was_set_back_brings_no_earlier_entry(wire, monkeypatch) -> None:
    # Taken on Thursday at 18:10 in New York and shown on Friday at 06:00. The SEC set the filing
    # day back to Thursday later: a purchase at Friday's open, 00:00 UTC, was still not possible.
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    wire.recent = [FORM_4, (1, "8-K", "2024-01-25", "2024-01-25T23:10:00.000Z", "2.02", "a.htm")]
    (event,) = ask(monkeypatch, flat(days)).data["events"]
    assert pd.Timestamp(event["match_ts"], unit="s") == pd.Timestamp("2024-01-26")
    assert pd.Timestamp(event["entry_ts"], unit="s") == pd.Timestamp("2024-01-29")


def test_the_day_of_the_move(wire) -> None:
    days = pd.bdate_range("2024-01-22", "2024-02-02")
    ts = days.as_unit("s").asi8

    def day(text: str) -> str:
        (bar,) = move_bars(ts, [pd.Timestamp(text, tz="UTC")])
        return f"{days[bar]:%Y-%m-%d}" if bar >= 0 else "none"

    assert day("2024-01-24 12:00") == "2024-01-24"  # before the New York open
    assert day("2024-01-24 21:05") == "2024-01-25"  # after the New York close
    assert day("2024-01-25 00:30") == "2024-01-25"  # the evening of the 24th in New York
    assert day("2024-01-26 21:05") == "2024-01-29"
    assert day("2024-01-27 01:00") == "2024-01-29"
    assert day("2024-01-27 15:00") == "2024-01-29"  # no bar on that day
    assert day("2024-02-02 21:05") == "none"
    assert day("2024-01-10 12:00") == "none"


def test_the_move_is_read_for_the_earlier_and_the_recent_years(wire, monkeypatch) -> None:
    # The day after a report runs from 100 to 104, on the last report from 100 to 110.
    days, on = planted(3)
    days = days[:140]
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    got = ask(monkeypatch, flat(days, {on[0] + 1: 104.0, on[1] + 1: 104.0, on[2] + 1: 110.0}))
    move = got.data["move"]
    assert (move["days"], move["other_days"]) == (3, len(days) - on[0] - 3)
    assert move["own"] == pytest.approx((0.04 + 0.04 + 0.10) / 3)
    assert move["earlier"] == (pytest.approx(0.04), 0.0)
    assert move["recent"] == (pytest.approx(0.10), 0.0)
    assert "high to low: 6.00% on the 3 days of the news, 0.00% on the" in str(got)
    assert "earlier 4.00% beside 0.00% | recent 10.00% beside 0.00%" in str(got)


def test_a_report_soon_after_another_is_told_and_not_used_twice(wire, monkeypatch) -> None:
    days = pd.date_range("2018-01-01", periods=200)
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in (20, 30, 31, 90)))
    got = ask(monkeypatch, flat(days))
    # The spacing is counted from the last one kept, so bar 31 is used again.
    kept = [pd.Timestamp(e["match_ts"], unit="s") for e in got.data["events"] if e["used"]]
    assert kept == [days[20], days[31], days[90]]
    assert "1 closer than 10 bars to the one before" in str(got)


def test_two_reports_on_one_day_are_one_event(wire, monkeypatch) -> None:
    days = pd.date_range("2018-01-01", periods=60)
    wire.recent = reports(*(f"{days[20]:%Y-%m-%d} {at}" for at in ("12:00", "21:05")))
    got = ask(monkeypatch, flat(days))
    assert [e["used"] for e in got.data["events"]] == [True, False]
    assert got.data["match_bars"] == [0]
    assert "The study uses 1. Left out: 1 closer than" in str(got)


def test_reports_outside_the_bars_add_no_match(wire, monkeypatch) -> None:
    days = pd.date_range("2018-03-01", periods=100)
    wire.recent = reports("2018-01-10 21:05", f"{days[40]:%Y-%m-%d} 21:05", "2018-08-10 21:05")
    got = ask(monkeypatch, flat(days))
    assert [e["used"] for e in got.data["events"]] == [True]
    assert "2 outside the bars" in str(got)


def test_later_bars_and_filings_change_no_earlier_figure(wire, monkeypatch) -> None:
    days, on = planted(6)
    rng = np.random.default_rng(3)
    bars = flat(days)
    bars["close"] = 100 + rng.normal(0, 1, len(days))
    bars["high"], bars["low"] = bars["close"] + 2, bars["close"] - 2
    said = [f"{days[b]:%Y-%m-%d} 21:05" for b in on]
    wire.recent = reports(*said[:3])
    short = ask(monkeypatch, bars.iloc[: on[2] + 12])
    later = bars.copy()
    later.loc[on[2] + 12 :, ["open", "high", "low", "close"]] *= 3
    # The same three reports on the longer bars: each return is the one of before.
    same = ask(monkeypatch, later).data["horizons"]
    means = [short.data["horizons"][h]["mean"] for h in (1, 3, 5, 10)]
    assert [same[h]["mean"] for h in (1, 3, 5, 10)] == pytest.approx(means, abs=1e-12)
    wire.recent = reports(*said)
    for kept in (filings._folder("0000000001")).iterdir():
        kept.unlink()
    long = ask(monkeypatch, later)
    assert long.data["events"][:3] == short.data["events"]
    assert len(long.data["events"]) == 6


def test_a_correction_and_another_item_are_no_report(wire, monkeypatch) -> None:
    before = read_rows()
    wire.recent = [
        *reports("2024-01-25 21:05", form="8-K/A"),
        *reports("2024-02-01 21:05", items="5.02")[1:],
    ]
    wire.recent[2] = (77, *wire.recent[2][1:])
    got = ask(monkeypatch, flat(pd.bdate_range("2024-01-02", "2024-03-29")))
    assert str(got) == (
        "Earnings reports of AAA.B are unknown: the SEC's list holds no 8-K with item 2.02 for "
        "it. A fund or a coin has no such report, and a company from abroad uses form 6-K."
    )
    assert got.data["horizons"] == {}
    assert read_rows() == before


def test_a_company_that_the_sec_does_not_know_is_its_sentence(wire, monkeypatch) -> None:
    before = read_rows()
    monkeypatch.setattr(events, "read_bars", lambda symbol, **_: pytest.fail("no bars are needed"))
    got = company_event_days("ZZZ", "earnings")
    assert str(got) == "The SEC has no company with the ticker ZZZ, so its filings are unknown."
    assert read_rows() == before


def test_no_report_inside_the_bars_gives_no_figure_and_no_row(wire, monkeypatch) -> None:
    before = read_rows()
    wire.recent = reports("2018-01-10 21:05")
    got = ask(monkeypatch, flat(pd.date_range("2019-01-01", periods=50)))
    assert "0 of them lie inside the daily bars of AAA.B, so there are no figures." in str(got)
    assert got.data["horizons"] == {}
    assert read_rows() == before


def test_a_report_without_its_time_is_used_later_and_never_earlier(wire, monkeypatch) -> None:
    days = pd.bdate_range("2018-01-01", periods=100)
    on = (10, 40, 70)  # a Monday each
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    # The list shows the second one in New York time: read as UTC it would be 5 hours too early.
    wire.listed[2] = f"{days[40]:%Y-%m-%d}T16:05:00.000Z"
    wire.headers[2] = None
    got = ask(monkeypatch, flat(days, {41: 110.0}))
    starts = [pd.Timestamp(e["match_ts"], unit="s") for e in got.data["events"]]
    assert starts == [days[10], days[41], days[70]]
    assert got.data["move"] is None
    text = str(got)
    assert "The SEC gave no time for 1 report." in text
    assert "never too early, but up to one trading day late" in text
    assert "The size of the move is left out: it needs the time of every report." in text


def test_reports_that_were_not_opened_in_time_are_said(wire, monkeypatch) -> None:
    days, on = planted(3)
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    monkeypatch.setattr(events, "SECONDS", 0)
    text = str(ask(monkeypatch, flat(days), commission_pct=0))
    assert "3 reports must still be opened to see when the SEC took them" in text
    assert "not after costs" in text
    monkeypatch.setattr(events, "SECONDS", 90)
    assert "must still be opened" not in str(ask(monkeypatch, flat(days)))
    # The Form 4 was never opened, and each report once.
    assert sorted(wire.opened()) == [1, 2, 3]


def test_the_call_the_owner_uses_gives_the_same_answer(wire, monkeypatch) -> None:
    days, on = planted(3)
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    one = ask(monkeypatch, flat(days))
    two = event_days("AAA.B", " Earnings ")
    assert isinstance(two, SetupLabResult)
    assert two.data["horizons"] == one.data["horizons"]
    assert "Each horizon counted as one try (run 1)." in str(one)
    assert "The same look was made before, so it adds no try (run 2)." in str(two)
    # The commission is handed on, and one that cannot be used is told.
    assert "not after costs" in str(event_days("AAA.B", "earnings", commission_pct=0))
    assert "The option commission_pct was -1" in str(
        event_days("AAA.B", "earnings", commission_pct=-1)
    )


def test_the_options_of_event_days_are_handed_on(wire, monkeypatch) -> None:
    days, on = planted(3)
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    asked = []

    def read_bars(symbol: str, **options) -> pd.DataFrame:
        asked.append(options)
        return flat(days)

    monkeypatch.setattr(events, "read_bars", read_bars)
    got = event_days("AAA.B", "earnings", my_data=True, seed=3)
    assert asked[0]["my_data"] is True
    assert asked[0]["call"] == 'event_days("AAA.B", "earnings", my_data=True)'
    assert got.data["seed"] == 3


def test_the_random_dates_are_those_of_setup_lab_on_the_same_bars(wire, monkeypatch) -> None:
    days, on = planted(12)
    wire.recent = reports(*(f"{days[b]:%Y-%m-%d} 21:05" for b in on))
    bars = flat(days, {b + 1: 104.0 for b in on})
    bars.attrs["note"] = "Dropped: 1 bar still forming."
    got = ask(monkeypatch, bars)
    cut = bars.iloc[on[0] :].reset_index(drop=True)
    stamps = [e["match_ts"] for e in got.data["events"]]
    same = setup_lab(cut, lambda df: df["ts"].isin(stamps), symbol="AAA.B", horizons=(1, 3, 5, 10))
    assert got.data["horizons"] == same.data["horizons"]
    assert "Dropped: 1 bar still forming." in str(got)


def test_a_study_of_moments_needs_no_filing() -> None:
    days = pd.date_range("2018-01-01", periods=60)
    moments = pd.Series([pd.Timestamp("2018-01-20 12:00", tz="UTC")])
    got = after_moments("AAA", flat(days), moments, event="x", found="Moments found", lines=[])
    assert "Moments found: 1" in str(got)
    assert got.data["move"] is None


@pytest.mark.parametrize(
    ("status", "content"), [(200, b""), (200, b"{}"), (200, b"[]"), (404, b"")]
)
def test_an_empty_answer_of_the_sec_is_unknown_and_no_row(
    wire, monkeypatch, status: int, content: bytes
) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        full = wire(request)
        listed = "/submissions/" in str(request.url)
        return httpx.Response(status, content=content) if listed else full

    empty = SecClient(httpx.MockTransport(answer), sleep=lambda s: None)
    monkeypatch.setattr(events, "SecClient", lambda: empty)
    before = read_rows()
    got = event_days("AAA.B", "earnings")
    assert str(got).endswith("so the filings of AAA.B are unknown.")
    assert read_rows() == before
