"""Made-up options; the model against its textbook case, and reasons instead of bad numbers."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from alpha_terminal.options.chain import OptionsError, read_chain, straddle
from alpha_terminal.options.model import at_expiry, lost_to_time, price

NOW = datetime(2026, 12, 28, 18, tzinfo=UTC)


def row(kind: str, strike: float, last: float | None, **more) -> dict:
    return {
        "contract_type": kind,
        "strike": strike,
        "expiry": "2027-01-15",
        "last_price": last,
        "iv": 0.3,
        "underlying_price": 101.0,
        "last_trade_at": "2026-12-28T17:00:00Z",
        "updated_at": "2026-12-28T17:30:00Z",
        **more,
    }


def test_the_model_gives_the_textbook_values() -> None:
    # Hull, Options, Futures, and Other Derivatives: 42, strike 40, 10%, 20%, six months.
    assert price("call", 42, 40, 182.5, 0.2, 0.1) == pytest.approx(4.7594, abs=1e-4)
    assert price("put", 42, 40, 182.5, 0.2, 0.1) == pytest.approx(0.8086, abs=1e-4)
    assert price("call", 105, 100, 0, 0.3, 0.04) == 5
    assert price("put", 105, 100, 0, 0.3, 0.04) == 0
    for wrong in (("other", 1, 1, 1, 1, 0), ("call", 0, 1, 1, 1, 0), ("call", 1, 1, 1, 0, 0)):
        with pytest.raises(ValueError, match="above 0"):
            price(*wrong)


def test_a_week_of_time() -> None:
    # 30 days at 30%: 3.5911 with a rate of 4%, and 3.1274 with 23 days.
    assert lost_to_time("call", 100, 100, 30, 0.3, 0.04) == pytest.approx(0.4637, abs=1e-4)
    # In its last week the option loses all that is left.
    assert lost_to_time("call", 100, 100, 5, 0.3, 0.0) == price("call", 100, 100, 5, 0.3, 0.0)


def test_results_at_expiry() -> None:
    assert at_expiry("call", 100, 3, 103) == 0
    assert at_expiry("put", 100, 3, 97) == 0
    assert at_expiry("call", 100, 3, 90) == -3


def test_one_stock_price_from_the_newest_row_and_reasons_for_the_rest() -> None:
    old = {"last_trade_at": "2026-12-01T17:00:00Z", "updated_at": "2026-12-01T17:00:00Z"}
    rows = [
        row("call", 100, 3.0),
        row("put", 100, 2.0),
        row("call", 105, 1.0, underlying_price=90.0, **old),
        row("put", 105, None),
        row("call", 80, 15.0),
        row("call", 110, 1.0, bid=1.2, ask=1.0),
        row("put", 110, 9.5, last_trade_at=None),
        row("call", 100, 9.0, expiry="2026-12-18"),
    ]
    chain = read_chain("AAA", rows, NOW)
    assert (chain.spot, len(chain.table)) == (101, 7)
    why = {(r.kind, r.strike): r.why_not for r in chain.table.itertuples()}
    assert why["call", 100] == why["put", 100] == ""
    assert "2026-12-01" in why["call", 105]
    assert "no traded price" in why["put", 105]
    assert "exercise would pay" in why["call", 80]
    assert "crossed" in why["call", 110]
    assert "not known" in why["put", 110]
    # 105 is as far away as 97 would be; only 100 has both sides.
    assert straddle(chain, "2027-01-15") == (100, 5)
    with pytest.raises(OptionsError, match="2027-02-19"):
        straddle(chain, "2027-02-19")
    with pytest.raises(OptionsError, match="no option prices"):
        read_chain("AAA", [], NOW)


@pytest.mark.parametrize(
    ("kind", "strike", "last", "spot", "said"),
    [
        ("call", 90, 45.0, 40.0, "its last price is more than the whole stock, so it is older"),
        ("call", 90, 39.0, 40.0, ""),
        ("put", 100, 102.0, 99.0, "its last price is as much as its strike or more, so it cannot"),
        ("put", 100, 100.0, 99.0, "its last price is as much as its strike or more, so it cannot"),
        ("put", 100, 3.0, 99.0, ""),
    ],
)
def test_a_price_above_all_that_the_option_can_be_worth(kind, strike, last, spot, said) -> None:
    chain = read_chain("AAA", [row(kind, strike, last, underlying_price=spot)], NOW)
    [why] = chain.table["why_not"]
    assert why.startswith(said) if said else why == ""


@pytest.mark.parametrize(
    ("quote", "said"),
    [
        ({"bid": 0, "ask": 3.2}, "nobody bids for it now, so it cannot be sold at this price"),
        ({"ask": 3.2}, "nobody bids for it now, so it cannot be sold at this price"),
        ({"bid": 0, "ask": 0}, "nobody bids for it now, so it cannot be sold at this price"),
        ({"bid": 2.95, "ask": 3.05}, ""),
        ({"bid": 3.0, "ask": 3.0}, ""),
        ({"bid": 2.95}, ""),
        ({"bid": None, "ask": None}, ""),
        ({}, ""),
    ],
)
def test_an_option_without_a_bid_gives_its_reason(quote: dict, said: str) -> None:
    [why] = read_chain("AAA", [row("put", 100, 3.0, **quote)], NOW).table["why_not"]
    assert why == said
