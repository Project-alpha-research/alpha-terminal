"""One made-up option in plain words; each figure is worked out by hand."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.options.explain import explain_option
from alpha_terminal.options.source import reports_on_disk
from alpha_terminal.terminal_api import TerminalApiError
from sec_disk import put_reports

NOW = datetime(2026, 12, 28, 18, tzinfo=UTC)
EXPIRY = "2027-01-15"
CHAIN, NAMES = "/api/options/chain", "/api/options/underlyings"
OLD = {"last_trade_at": "2026-12-01T17:00:00Z"}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def row(kind: str = "call", strike: float = 100, last: float | None = 3.0, **more) -> dict:
    return {
        "contract_type": kind,
        "strike": strike,
        "expiry": EXPIRY,
        "last_price": last,
        "volume_today": "38",
        "iv": 0.3,
        "underlying_price": 101.0,
        "last_trade_at": "2026-12-28T17:00:00Z",
        "updated_at": "2026-12-28T17:30:00Z",
        **more,
    }


class Api:
    """The terminal's two option routes over made-up rows; `asked` keeps every request."""

    def __init__(self, *rows: dict) -> None:
        self.rows, self.asked = rows, []

    def get(self, path: str, params: dict | None = None) -> list[dict]:
        params = dict(params or {})
        self.asked.append((path, params))
        if path == NAMES:
            return [{"symbol": "AAA", "name": "Made up"}]
        assert (path, params["underlying"], params["limit"]) == (CHAIN, params["underlying"], 5000)
        if params["underlying"] != "AAA":
            return []
        return [r for r in self.rows if params.get("expiry") in (None, r["expiry"])]


def explain(api: Api, *args, **more):
    return explain_option(*(args or ("AAA", 100, EXPIRY)), api=api, now=NOW, **more)


def test_a_call_by_hand() -> None:
    api = Api(row(), row("put", 100, 2.0))
    found = explain(api)
    text, data = found.text, found.data
    assert text.startswith("AAA 100 call of 2027-01-15, 18 days away.")
    assert "3.00 a share, 300.00 for 1 contract of 100 shares" in text
    assert "traded 2026-12-28 17:00 UTC, 38 that day" in text
    assert "This is the last trade, not a quote. The price you pay can differ." in text
    assert "Break-even at expiry: 103.00." in text
    assert "The stock is at 101.00, so the move needed is +1.98% in 18 days." in text
    assert "The most that can be lost is 300.00" in text
    # 18 days at 30% and 4%: 3.1016 now and 2.4907 a week later, 0.61 or 20% of 3.00.
    assert data["week_a_share"] == pytest.approx(0.61, abs=0.005)
    assert "a week costs 0.61 a share, 61" in text and "20% of the price" in text
    assert "rate of 4%" in text
    at_expiry = {round(r["stock"], 2): r["a_share"] for r in data["at_expiry"]}
    assert at_expiry[101.0] == pytest.approx(-2)
    assert at_expiry[111.1] == pytest.approx(8.1)
    assert at_expiry[90.9] == at_expiry[80.8] == -3
    assert "111.10 (10% up): +8.10 a share, +810.00" in text
    assert "101.00 (unchanged): -2.00 a share, -200.00" in text
    assert "80.80 (20% down): -3.00 a share, -300.00" in text
    assert "121.20 (20% up): +18.20 a share, +1,820.00" in text
    assert "a call then buys 100 shares for 10,000.00, a put sells 100 shares" in text
    assert "a seller can be assigned early" in text
    assert "after a split or a merger some contracts differ" in text
    assert "fees are not in these numbers" in text
    assert api.asked == [(CHAIN, {"underlying": "AAA", "expiry": EXPIRY, "limit": 5000})]
    assert len(text) < 2500
    for word in ("cheap", "expensive", "should"):
        assert word not in text


def test_the_expiry_may_be_written_without_dashes() -> None:
    assert explain(Api(row()), "aaa ", 100, "20270115").text == explain(Api(row())).text


def test_a_put_and_more_contracts_by_hand() -> None:
    found = explain(Api(row("put", 100, 2.0)), kind="PUT", contracts=3)
    assert "Break-even at expiry: 98.00." in found.text
    assert "the move needed is -2.97% in 18 days" in found.text
    assert "2.00 a share, 600.00 for 3 contracts of 100 shares" in found.text
    assert "The most that can be lost is 600.00" in found.text
    assert "a put then sells 300 shares for 30,000.00" in found.text
    assert found.data["most_lost"] == 600


def test_a_deep_put_can_gain_with_time() -> None:
    # In the model a put far inside earns the interest on its strike as the days pass.
    text = explain(Api(row("put", 200, 99.0)), "AAA", 200, EXPIRY, "put").text
    assert "a week adds 0.15 a share" in text


def test_the_last_week_loses_all_the_time_value() -> None:
    soon = "2027-01-02"
    found = explain(Api(row(expiry=soon, last=1.8)), "AAA", 100, soon)
    assert "In its last 5 days all of its time value goes" in found.text
    today = f"{NOW:%Y-%m-%d}"
    last = explain(Api(row(expiry=today, last=1.1)), "AAA", 100, today).text
    assert "the move needed is +0.10% today" in last
    one = explain(Api(row(expiry="2026-12-29", last=1.4)), "AAA", 100, "2026-12-29").text
    assert "1 day away" in one and "in 1 day." in one and "In its last 1 day all" in one
    # With seven days left there is still a week to lose.
    assert "a week costs" in explain(Api(row(expiry="2027-01-04")), "AAA", 100, "2027-01-04").text
    assert "expires today" in last and "time value goes" not in last


def test_no_number_from_an_old_price() -> None:
    api = Api(row(**OLD))
    found = explain(api)
    assert found.text == (
        "No number: AAA 100 call of 2027-01-15: its last trade was on 2026-12-01, more than "
        "3 days ago. Give price= from your broker."
    )
    given = explain(api, price=3)
    assert "Break-even at expiry: 103.00." in given.text
    assert "3.00 a share as you gave it" in given.text
    assert "The most that can be lost is 300.00" in given.text
    # The volatility is as old as the price, so no week is worked out from it.
    assert "The week's cost is unknown" in given.text
    assert "not a quote" not in given.text


def test_reasons_for_other_prices() -> None:
    crossed = explain(Api(row(bid=3.2, ask=3.0)))
    assert "No number" in crossed.text and "crossed" in crossed.text
    assert "no traded price" in explain(Api(row(last=None))).text
    low = explain(Api(row("call", 80, 21.5)), "AAA", 80, EXPIRY, price=15)
    assert low.text.startswith("No number:")
    assert "below the 21.00 that exercise would pay now" in low.text
    # A price a little below it can be of a moment before.
    assert "Break-even" in explain(Api(row("call", 80, 21.5)), "AAA", 80, EXPIRY, price=20.6).text
    assert "No number" in explain(Api(row("call", 80, 21.5)), "AAA", 80, EXPIRY, price=20.5).text
    all_of_it = explain(Api(row()), price=101).text
    assert "a call is never worth the whole stock" in all_of_it
    assert "Break-even" in explain(Api(row()), "AAA", 100, EXPIRY, price=100.5).text
    assert "Break-even" in explain(Api(row("put", 200, 99)), "AAA", 200, EXPIRY, "put", 102).text
    high = explain(Api(row("put", 100, 2.0)), kind="put", price=100)
    assert "a put is never worth its whole strike" in high.text


def test_without_a_volatility_the_week_is_unknown() -> None:
    text = explain(Api(row(iv=0))).text
    assert "The week's cost is unknown: LSE gives no volatility for this option." in text
    assert "Break-even at expiry: 103.00." in text


def test_what_is_not_there() -> None:
    dates = ["2027-01-08", "2027-01-22", "2027-02-19", "2027-06-18"]
    api = Api(*(row(expiry=d) for d in dates), row("call", 90), row("call", 95), row("call", 105))
    api.rows += (row("call", 110),)
    # The 15th is there; the 16th is not.
    text = explain(api, "AAA", 100, "2027-01-16").text
    assert text == (
        "AAA has no options of 2027-01-16. The nearest expiries: 2027-01-08, 2027-01-15, "
        "2027-01-22."
    )
    assert explain(api, "AAA", 104, EXPIRY).text == (
        "There is no AAA 104 call of 2027-01-15. The nearest strikes: 95, 105, 110."
    )
    assert "There is no AAA 90 put of 2027-01-15." in explain(api, "AAA", 90, EXPIRY, "put").text
    api.asked.clear()
    assert explain(api, "XYZ", 100, EXPIRY).text == "LSE has no options for XYZ."
    assert {path for path, _ in api.asked} == {CHAIN, NAMES}
    assert explain(Api()).text == "LSE has no option prices for AAA now."


def test_a_wrong_question_is_one_sentence_and_asks_nothing() -> None:
    api = Api(row())
    for args, more, said in (
        (("AAA", 100, "2026-12-18"), {}, "The expiry 2026-12-18 is in the past."),
        (("AAA", 100, "January"), {}, "Give the expiry as a day, for example 2027-01-15."),
        (("AAA", 100, EXPIRY), {"price": 0}, "price= must be a number above 0."),
        (("AAA", -1, EXPIRY), {}, "The strike must be a number above 0."),
        (("AAA", 100, EXPIRY), {"kind": "both"}, 'kind= is "call" or "put".'),
        (("AAA", 100, EXPIRY), {"contracts": 0}, "contracts= must be a whole number above 0."),
        (("AAA", 100, EXPIRY), {"rate": "x"}, "rate= must be a number, for example 0.04 for 4%."),
    ):
        assert explain(api, *args, **more).text == said
    assert api.asked == []

    class Down:
        def get(self, path: str, params: dict | None = None) -> list:
            raise TerminalApiError("ALPHA Terminal does not answer.")

    assert explain(Down()).text == "ALPHA Terminal does not answer."


def test_nothing_is_recorded() -> None:
    explain(Api(row()))
    assert read_rows() == []


# The report that may fall before the expiry


def test_the_next_report_is_told_from_84_days_on(state: Path) -> None:
    last = datetime(2026, 11, 19)
    days = {n: f"{last + timedelta(days=n):%Y-%m-%d}" for n in (83, 84)}
    api = Api(*(row(expiry=d) for d in days.values()))
    assert "reported" not in explain(api, "AAA", 100, days[84]).text
    put_reports(state, "2026-08-20T20:05:00.000Z", "2026-11-19T21:05:00.000Z")
    assert days == {83: "2027-02-10", 84: "2027-02-11"}
    assert "reported" not in explain(api, "AAA", 100, days[83]).text
    assert (
        "It reported on 2026-11-19, so the next report may fall before the expiry of 2027-02-11."
        in explain(api, "AAA", 100, days[84]).text
    )
    # A report whose time was not read counts with its filing day.
    put_reports(state, "2026-08-20T20:05:00.000Z", "2026-11-19T21:05:00.000Z", untimed=[1])
    assert "reported" not in explain(api, "AAA", 100, days[83]).text
    assert "It reported on 2026-11-19, so" in explain(api, "AAA", 100, days[84]).text
    # Taken in the evening of the 19th in New York, which is the 20th in UTC.
    put_reports(state, "2026-11-20T01:30:00.000Z")
    assert "It reported on 2026-11-19, so" in explain(api, "AAA", 100, days[84]).text
    assert {path for path, _ in api.asked} == {CHAIN}
    # The longest text: the report line, more contracts and large numbers.
    big = row("put", 12000, 1000.0, expiry=days[84], underlying_price=11800.0)
    text = explain(Api(big), "AAA", 12000, days[84], "put", contracts=1000).text
    assert "It reported on" in text and len(text) < 2500
    # A copy that cannot be read leaves the line out and nothing else.
    (state / "company" / "tickers.json").write_text("{")
    assert "Break-even" in (text := explain(api, "AAA", 100, days[84]).text)
    assert "reported" not in text


def test_the_span_in_which_each_report_was_taken(state: Path) -> None:
    assert reports_on_disk("AAA") is None
    taken = ("2026-08-20T20:05:00.000Z", "2026-11-19T21:05:00.000Z")
    put_reports(state, *taken, untimed=[1])
    found = reports_on_disk("AAA")
    assert found is not None
    august = pd.Timestamp("2026-08-20T20:05Z")
    # Without its time: 5 hours before the list's time, until 06:00 in New York on the next day.
    november = (pd.Timestamp("2026-11-19T16:05Z"), pd.Timestamp("2026-11-20T11:00Z"))
    assert found.taken == [(august, august), november]
    assert found.known_from == pd.Timestamp("2016-01-01T00:00Z")
    assert found.known_until == pd.Timestamp("2026-12-28T00:00Z")


# A price that cannot be right


def test_a_price_above_all_that_the_option_can_be_worth_gives_no_number() -> None:
    two_days = {"last_trade_at": "2026-12-26T17:00:00Z", "underlying_price": 40.0}
    found = explain(Api(row("call", 90, 45.0, **two_days)), "AAA", 90, EXPIRY)
    assert found.data == {}
    assert found.text == (
        "No number: AAA 90 call of 2027-01-15: its last price is more than the whole stock, so it "
        "is older than the stock price. Give price= from your broker."
    )
    good = explain(Api(row("call", 90, 39.0, **two_days)), "AAA", 90, EXPIRY)
    assert good.data["break_even"] == 129
    for last in (102.0, 100.0):
        put = explain(Api(row("put", 100, last, underlying_price=99.0)), kind="put")
        assert put.data == {}
        assert "as much as its strike or more, so it cannot be right" in put.text
    fair = explain(Api(row("put", 100, 3.0, underlying_price=99.0)), kind="put")
    assert fair.data["break_even"] == 97


def test_an_option_that_nobody_bids_for_gives_no_number() -> None:
    def asked(quote: dict, **more):
        return explain(
            Api(row("put", 100, 3.0, underlying_price=99.0, **quote)), kind="put", **more
        )

    for quote in ({"bid": 0, "ask": 3.2}, {"ask": 3.2}, {"bid": 0, "ask": 0}):
        assert asked(quote).data == {}
        assert "nobody bids for it now, so it cannot be sold at this price" in asked(quote).text
        # The owner's own price still gives numbers.
        assert asked(quote, price=3).data["break_even"] == 97
    for quote in ({"bid": 2.95, "ask": 3.05}, {"bid": 3.0, "ask": 3.0}, {}):
        assert asked(quote).data["break_even"] == 97
