"""Which trades of a run were held through an earnings report, on a made-up company."""

from __future__ import annotations

from dataclasses import replace

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import events, filings
from alpha_terminal.company.held import held_through
from alpha_terminal.company.sec import SecClient
from alpha_terminal.engine import runner
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import SURVIVORS, load_run
from alpha_terminal.engine.trials import earlier_looks
from sec_wire import CONTACT, Wire

DAYS = pd.date_range("2024-01-01", periods=30)
FORM_4 = (999, "4", "2024-01-25", "2024-01-25T21:30:00.000Z", "", "own.xml")
THREE = """# run: AAA.B 1d
trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8}, {"entry_i": 10, "exit_i": 12}]
"""


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    owner_settings.save_sec_contact(CONTACT)
    made = Wire()
    made.zone, made.older = "UTC", []
    monkeypatch.setattr(events, "SecClient", made.client)
    return made


def reports(*bars: int, time: str = "21:05") -> list[tuple]:
    rows = []
    for n, bar in enumerate(bars, 1):
        day = f"{DAYS[bar]:%Y-%m-%d}"
        rows.append((n, "8-K", day, f"{day}T{time}:00.000Z", "2.02", "a.htm"))
    return [FORM_4, *rows]


def backtest(script: str = THREE, commission: float = 0.0, symbol: str = "AAA.B") -> pd.DataFrame:
    opened = 100.0 + np.arange(30) * np.where(np.arange(30) % 2, 1.0, 1.1)
    bars = pd.DataFrame(
        {
            "ts": DAYS.as_unit("s").asi8,
            "open": opened,
            "high": opened + 3,
            "low": opened - 3,
            "close": opened + 1,
            "volume": 1000.0,
        }
    )
    options = {"params": {}, "commission_pct": commission, "capital": 10_000.0}
    runner.AlphaEngine().run(script, bars, symbol, "1d", options)
    return bars


def test_only_a_report_between_the_entry_and_the_exit_counts(wire: Wire) -> None:
    bars = backtest()
    # Bar 3: inside the first trade. Bar 8: after the exit at its open. Bar 9: before the entry.
    wire.recent = reports(3, 8, 9)
    before = len(read_rows())
    looks = earlier_looks(read_rows(), "AAA.B|1d", "")
    got = held_through(1)
    first, second, third = (
        (bars["open"][out] / bars["open"][into] - 1) * 100
        for into, out in ((2, 5), (6, 8), (10, 12))
    )
    assert [t["reports"] for t in got.data["trades"]] == [1, 0, 0]
    assert got.data["held"]["mean"] == pytest.approx(first)
    assert got.data["not_held"]["mean"] == pytest.approx((second + third) / 2)
    text = str(got)
    assert text.startswith("Run 1: AAA.B 1d")
    assert "not after costs" in text and "commission of both" not in text
    assert "Trades: 3. Held through a report: 1; not: 2. Reports inside trades: 1." in text
    assert (
        "Trades held through a report are often the longer ones, so the two groups differ in more "
        "than the report. Median bars held: 3 and 2." in text
    )
    assert text.splitlines()[-1] == SURVIVORS
    assert len(text) < 3000
    # One row for the look, and no new try.
    assert len(read_rows()) == before + 1
    assert read_rows()[-1]["look"] == "held_through"
    assert read_rows()[-1]["variants"] == 0
    assert earlier_looks(read_rows(), "AAA.B|1d", "") == looks


def test_the_commission_of_both_sides_is_in_the_result(wire: Wire) -> None:
    backtest(commission=0.5)
    wire.recent = reports(3)
    got = held_through(1)
    stored = read_rows()[0]
    assert stored["costs"]["pct"] == 0.5
    own = [t["pnl_pct"] for t in load_run(1).result["trades"]]
    assert [t["pct"] for t in got.data["trades"]] == pytest.approx(own)
    assert "The commission of both sides is in these results." in str(got)


def test_an_exit_at_the_close_lasts_to_the_end_of_the_bar(wire: Wire) -> None:
    script = """# run: AAA.B 1d
trades = [{"entry_i": 2, "exit_i": 5, "exit_price": float(df.close[5])},
          {"entry_i": 7, "exit_i": 9, "entry_price": float(df.close[7])}]
"""
    backtest(script)
    # On bar 5 the report comes before the close; on bar 7 before an entry at the close.
    wire.recent = reports(5, 7)
    assert [t["reports"] for t in held_through(1).data["trades"]] == [1, 0]


def test_short_and_overlapping_trades_by_hand(wire: Wire) -> None:
    script = """# run: AAA.B 1d
trades = [{"entry_i": 1, "exit_i": 8}, {"entry_i": 3, "exit_i": 6, "direction": "short"},
          {"entry_i": 3, "exit_i": 5}, {"entry_i": 12, "exit_i": 14}]
"""
    bars = backtest(script)
    # One report on bar 4: it lies inside three trades and is still one report.
    wire.recent = reports(4)
    got = held_through(1)
    opened = bars["open"]
    results = [
        (opened[8] / opened[1] - 1) * 100,
        (opened[3] - opened[6]) / opened[3] * 100,
        (opened[5] / opened[3] - 1) * 100,
    ]
    assert got.data["reports_inside"] == 1
    held = got.data["held"]
    assert (held["n"], held["median_bars"]) == (3, 3)
    assert held["mean"] == pytest.approx(sum(results) / 3)
    # The short trade lost while the prices rose.
    assert held["worst"] == pytest.approx(min(results)) and min(results) == results[1] < 0
    assert held["worst_day"] == "2024-01-04"
    assert "Held through a report: 3; not: 1. Reports inside trades: 1." in str(got)


def test_the_moment_the_sec_took_it_counts_and_not_when_it_was_shown(wire: Wire) -> None:
    backtest()
    # Taken on bar 4 at 23:10 UTC and shown on bar 5, after the exit at that open.
    day, shown = (f"{DAYS[b]:%Y-%m-%d}" for b in (4, 5))
    wire.recent = [FORM_4, (1, "8-K", shown, f"{day}T23:10:00.000Z", "2.02", "a.htm")]
    assert [t["reports"] for t in held_through(1).data["trades"]] == [1, 0, 0]


def test_a_trade_before_the_first_day_read_is_unknown(wire: Wire, monkeypatch) -> None:
    backtest()
    wire.recent = reports(11)
    found = filings.load_filings("AAA.B", wire.client())
    late = replace(found, covered_from=DAYS[7].date())
    monkeypatch.setattr("alpha_terminal.company.events.load_filings", lambda symbol, client: late)
    got = held_through(1)
    assert [t["reports"] for t in got.data["trades"]] == [None, None, 1]
    text = str(got)
    assert "Unknown: 2 trades began before 2024-01-08, the first day of the SEC's list" in text
    assert "Without a report: no trade." in text


def test_a_report_without_its_time_leaves_the_trades_open_that_it_may_lie_in(wire: Wire) -> None:
    backtest()
    # Bar 3 lies inside the first trade. Bar 9 lies before the entry on bar 10, but only its header
    # says so: until that is read it may have come up to the end of its day in New York.
    wire.recent = reports(3, 9)
    wire.headers = {1: None, 2: None}
    got = held_through(1)
    assert [t["reports"] for t in got.data["trades"]] == [None, 0, None]
    assert (got.data["unsure"], got.data["unknown"], got.data["held"]["n"]) == (2, 0, 0)
    text = str(got)
    assert "Unknown: 2 trades may have held a report whose time was not read" in text
    assert "The SEC gave no time for 2 reports." in text


def test_a_trade_with_a_report_for_certain_stays_beside_one_without_its_time(wire: Wire) -> None:
    backtest()
    # Bars 3 and 4 lie inside the first trade. Bar 4 is a Friday: without its time, the second
    # report may have come up to Monday, bar 7, so it may lie in the second trade too.
    wire.recent = reports(3, 4)
    wire.headers = {2: None}
    got = held_through(1)
    assert [t["reports"] for t in got.data["trades"]] == [1, None, 0]
    assert (got.data["unsure"], got.data["held"]["n"], got.data["not_held"]["n"]) == (1, 1, 1)
    assert (
        "Unknown: 1 trade may have held a report whose time was not read; also in neither group."
        in str(got)
    )


def test_a_later_filing_changes_no_trade_before_it(wire: Wire) -> None:
    backtest()
    wire.recent = reports(3)
    first = held_through(1).data["trades"]
    for kept in filings._folder("0000000001").iterdir():
        kept.unlink()
    wire.recent = reports(3, 11, 20)
    later = held_through(1).data["trades"]
    assert later[:2] == first[:2]
    assert later[2]["reports"] == 1


def test_what_cannot_be_answered_is_one_sentence_and_no_row(wire: Wire) -> None:
    assert "No run is recorded yet" in str(held_through(1))
    backtest()
    before = read_rows()
    assert str(held_through(7)) == "There is no run 7. The newest run is 1."
    wire.recent = [FORM_4]
    assert "Earnings reports of AAA.B are unknown" in str(held_through(1))
    owner_settings.save_sec_contact("")
    for kept in (filings._folder("x").parent).glob("tickers.json"):
        kept.unlink()
    assert str(held_through(1)) == owner_settings.SEC_CONTACT_MISSING
    assert read_rows() == before


@pytest.mark.parametrize("body", [b"", b"{}", b"[]", None])
def test_an_empty_answer_of_the_sec_is_unknown_and_no_row(wire: Wire, monkeypatch, body) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if "/submissions/" not in str(request.url):
            return wire(request)
        return httpx.Response(404) if body is None else httpx.Response(200, content=body)

    monkeypatch.setattr(events, "SecClient", lambda: SecClient(httpx.MockTransport(answer)))
    backtest()
    before = read_rows()
    assert str(held_through(1)).endswith("so the filings of AAA.B are unknown.")
    assert read_rows() == before


def test_a_run_without_trades_says_so(wire: Wire) -> None:
    backtest("# run: AAA.B 1d\ntrades = []\n")
    wire.recent = reports(3)
    assert "This run made no trades." in str(held_through(1))
