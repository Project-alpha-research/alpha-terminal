"""One view as stock, as option and as no trade, on a made-up chain worked out by hand."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.options.view import one_view
from alpha_terminal.terminal_api import TerminalApiError

NOW = datetime(2026, 12, 28, 18, tzinfo=UTC)
EXPIRY = "2027-02-11"  # 45 days away
VIEW = {"target": 108, "days": 20, "wrong_at": 96, "risk": 500, "rate": 0, "option_fee": 0}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def row(kind: str = "call", strike: float = 100, last: float | None = 4.2, **more) -> dict:
    return {
        "contract_type": kind,
        "strike": strike,
        "expiry": EXPIRY,
        "last_price": last,
        "iv": 0.3,
        "underlying_price": 100.0,
        "last_trade_at": "2026-12-28T17:00:00Z",
        "updated_at": "2026-12-28T17:30:00Z",
        **more,
    }


class Api:
    def __init__(self, *rows: dict) -> None:
        self.rows, self.asked = rows or (row(), row("put", 100, 4.2)), []

    def get(self, path: str, params: dict | None = None) -> list[dict]:
        params = dict(params or {})
        self.asked.append(path)
        if path == "/api/options/underlyings":
            return []
        return [r for r in self.rows if params.get("expiry") in (None, r["expiry"])]


def view(api: Api | None = None, **more):
    return one_view("AAA", api=api or Api(), now=NOW, **{**VIEW, **more})


def column(found, name: str) -> list[float]:
    return [r[name] for r in found.data["table"]]


def test_the_stock_by_hand() -> None:
    found = view()
    stock = found.data["stock"]
    assert (stock["shares"], stock["money"]) == (125, 12_500)
    # 125 x 8 = 1,000 less 0.10% of 12,500 and of 13,500
    assert column(found, "stock") == pytest.approx([974, 474.5, -25, -524.5])
    assert [r["price"] for r in found.data["table"]] == [108, 104, 100, 96]
    assert column(found, "nothing") == [0, 0, 0, 0]


def test_the_option_by_hand() -> None:
    found = view()
    assert (found.data["option"]["contracts"], found.data["option"]["paid"]) == (1, 420)
    assert column(found, "option") == pytest.approx([450.54, 138.42, -106.86, -272.58], abs=0.01)
    assert column(found, "option_low") == pytest.approx([414.75, 83.79, -169.46, -324.39], abs=0.01)
    # Late: 108 on the option's last day is 800 less 420.
    assert found.data["late"]["option"] == pytest.approx(380)
    assert found.data["late"]["stock"] == pytest.approx(974)
    assert "If 108.00 comes only on the option's last day (2027-02-11)" in found.text
    fee = view(option_fee=1)
    assert column(fee, "option") == pytest.approx([v - 2 for v in column(found, "option")])
    assert column(fee, "option_low") == pytest.approx([v - 2 for v in column(found, "option_low")])
    assert fee.data["late"]["option"] == pytest.approx(378)


def test_a_price_far_beyond_the_point_where_the_view_is_wrong() -> None:
    found = view()
    # 10% under 96 is 86.40: 125 x 13.60, and 0.10% of 12,500 and of 10,800.
    assert found.data["beyond"]["price"] == pytest.approx(86.4)
    assert found.data["beyond"]["stock"] == pytest.approx(-1723.3)
    assert (
        "If the price opens 10% beyond the point where you are wrong (86.40), the stock loses "
        "1,723.30. The option never loses more than 420.00." in found.text
    )


def test_the_text_repeats_the_view_and_marks_no_column() -> None:
    found = view(option_fee=1)
    text = found.text
    assert text.startswith(
        "Your view: AAA goes from 100.00 up to 108.00 within 20 days, and you are wrong at 96.00. "
        "You are ready to lose 500.00."
    )
    assert "Black, Scholes and Merton" in text
    assert "the last trade and not a quote" in text
    assert "do not need the same money" in text
    assert "No chance is given for any row" in text
    assert "an example" in text
    assert "0.10% a side" in text and "on top of the 500.00" in text
    header = next(line for line in text.splitlines() if line.startswith("Price"))
    assert "Stock" in header and "Option" in header and "No trade" in header
    assert len(text) < 2500
    for word in ("best", "better", "should", "recommend", "cheap", "expensive"):
        assert word not in text.lower()
    assert read_rows() == []


def test_the_mirror_is_a_short_and_a_put() -> None:
    found = view(target=92, wrong_at=104)
    assert (found.data["stock"]["side"], found.data["option"]["kind"]) == ("short", "put")
    assert "down to 92.00" in found.text
    # 125 x 8 less 0.10% of 12,500 and of 11,500
    assert column(found, "stock") == pytest.approx([976, 475.5, -25, -525.5])
    assert column(found, "option")[0] > 0 > column(found, "option")[-1]
    assert found.data["beyond"]["price"] == pytest.approx(114.4)


def test_an_option_that_does_not_fit_leaves_its_column_out() -> None:
    found = view(risk=400)
    assert "One contract costs 420.00, more than the 400.00 you want to risk." in found.text
    assert found.data["option"] is None
    assert "option" not in found.data["table"][0]
    assert column(found, "stock")[0] == pytest.approx(800 - 0.1 * (100 + 108))
    assert "Option" not in next(li for li in found.text.splitlines() if li.startswith("Price"))
    assert "No trade" in found.text
    assert "The option never loses" not in found.text


def test_a_row_without_a_price_or_a_volatility_gives_its_reason() -> None:
    old = Api(row(last_trade_at="2026-12-01T17:00:00Z"))
    for more in ({}, {"strike": 100, "expiry": EXPIRY}):
        found = view(old, **more)
        assert "its last trade was on 2026-12-01" in found.text
        assert found.data["option"] is None
        assert column(found, "stock")[0] == pytest.approx(974)
    flat = view(Api(row(iv=0)))
    assert "LSE gives no volatility for this option" in flat.text
    assert flat.data["option"] is None


def test_the_expiry_and_the_strike_that_are_taken() -> None:
    rows = [
        row(expiry="2027-01-22"),  # 25 days, less than 1.5 times 20
        row(expiry="2027-01-27"),  # 30 days
        row(strike=101, last=None, expiry="2027-01-27", underlying_price=100.6),
        row(strike=105, last=2.0, expiry="2027-01-27"),
        row(expiry="2027-06-18", last=9.0),
    ]
    assert view(Api(*rows)).data["option"]["expiry"] == "2027-01-27"
    # The nearest strike has no price, so the next one is taken.
    assert view(Api(*rows)).data["option"]["strike"] == 100
    chosen = view(Api(*rows), strike=105, expiry="2027-01-22")
    assert "There is no AAA 105 call of 2027-01-22" in chosen.text
    assert view(Api(*rows), strike=105).data["option"]["strike"] == 105
    soon = view(Api(*rows), days=30, expiry="2027-01-22")
    assert "expires before the last day of your view" in soon.text
    assert soon.data["option"] is None


def test_a_strike_that_is_passed_over_is_named_with_its_reason() -> None:
    spot = {"underlying_price": 60.4}
    asked = {"target": 66, "wrong_at": 58}
    good = row(strike=62.5, last=1.0, **spot)
    crossed = Api(row(strike=60, last=2.05, bid=2.2, ask=2.0, **spot), good)
    found = view(crossed, **asked)
    said = "The nearest strike, 60, is not used: its quote is crossed: the bid lies above the ask."
    assert found.data["option"]["strike"] == 62.5
    [line] = [line for line in found.text.splitlines() if line.startswith("Option: buy")]
    assert line.endswith(said)
    assert "The nearest strike" not in view(crossed, strike=62.5, **asked).text
    fine = view(Api(row(strike=60, last=2.05, **spot), good), **asked)
    assert fine.data["option"]["strike"] == 60 and "The nearest strike" not in fine.text


def test_a_wrong_question_is_one_sentence() -> None:
    api = Api()
    for more, said in (
        ({"days": 0}, "days= must be a whole number above 0."),
        ({"risk": 0}, "risk= must be a number above 0."),
        ({"target": -1}, "target= must be a number above 0."),
        ({"iv_drop": 1}, "iv_drop= must be a number from 0 to below 1, for example 0.2 for 20%."),
        ({"option_fee": -1}, "option_fee= must be 0 or more."),
        ({"commission_pct": "x"}, "commission_pct= must be 0 or more."),
    ):
        assert view(api, **more).text == said
    assert api.asked == []
    assert view(target=100).text == (
        "The target is the price now (100.00), so there is no view to show."
    )
    assert "wrong_at= must lie on the other side" in view(wrong_at=109).text
    assert "wrong_at= must lie on the other side" in view(wrong_at=100).text
    assert "wrong_at= must lie on the other side" in view(target=92, wrong_at=91).text

    class Down:
        def get(self, path: str, params: dict | None = None) -> list:
            raise TerminalApiError("ALPHA Terminal does not answer.")

    assert view(Down()).text == "ALPHA Terminal does not answer."


def test_a_risk_below_one_share_leaves_the_stock_column_out() -> None:
    # 3.00 is less than the 4.00 of one share, and an option at 0.02 still fits.
    found = view(Api(row(last=0.02)), risk=3)
    assert "One share risks 4.00, more than the 3.00 you want to risk" in found.text
    assert found.data["stock"] is None and "stock" not in found.data["table"][0]
    assert found.data["option"]["contracts"] == 1
    neither = view(risk=3)
    assert "One contract costs 420.00" in neither.text
    assert column(neither, "nothing") == [0, 0, 0, 0]


def test_no_commission_is_said() -> None:
    found = view(commission_pct=0)
    assert column(found, "stock") == pytest.approx([1000, 500, 0, -500])
    assert "not after costs" in found.text


def test_a_market_without_options_takes_the_newest_daily_close() -> None:
    class Bars(Api):
        def get(self, path: str, params: dict | None = None):
            if path == "/api/candles":
                self.asked.append(path)
                start = 1_798_329_600  # Sunday 27 December 2026
                return {"candles": [[start, 100.0, 100.0, 100.0, 100.0, 1.0]]}
            return super().get(path, params)

    api = Bars(row(expiry="2020-01-17"))
    api.rows = []
    found = view(api)
    assert "LSE has no options for AAA." in found.text
    assert found.data["option"] is None
    assert column(found, "stock") == pytest.approx([974, 474.5, -25, -524.5])
    assert "daily close of 2026-12-27" in found.text


def test_two_contracts_with_fees_by_hand() -> None:
    found = view(risk=1000, option_fee=1)
    option = found.data["option"]
    # One contract is 420 and 2 of fees; two are 844 of the 1,000.
    assert (option["contracts"], option["paid"], option["fees"]) == (2, 840, 4)
    assert found.data["late"]["option"] == pytest.approx(2 * 800 - 840 - 4)
    assert found.data["beyond"]["option"] == pytest.approx(-844)
    assert column(found, "option")[0] == pytest.approx(2 * 450.54 - 4, abs=0.02)
    assert "Stock: buy 250 shares, 25,000.00 in money." in found.text
    assert "Option: buy 2 contracts of the AAA 100 call of 2027-02-11 at 4.20" in found.text
    assert "The option never loses more than 844.00." in found.text
    # Money for exactly one contract is enough for it.
    assert view(risk=420).data["option"]["contracts"] == 1
    assert "with its fees, more than the 421.00" in view(risk=421, option_fee=1).text


def test_the_printed_table() -> None:
    lines = view().text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("Price"))
    assert "on 2027-01-17, the last day of your view" in lines[at - 1]
    assert lines[at : at + 5] == [
        "Price | Stock | Option | Option, volatility 20% lower | No trade",
        "108.00 (target) | +974.00 | +450.54 | +414.75 | 0.00",
        "104.00 (half the way) | +474.50 | +138.42 | +83.79 | 0.00",
        "100.00 (unchanged) | -25.00 | -106.86 | -169.46 | 0.00",
        "96.00 (you are wrong) | -524.50 | -272.58 | -324.39 | 0.00",
    ]


def test_a_short_says_so_and_loses_when_the_price_opens_higher() -> None:
    text = view(target=92, wrong_at=104).text
    assert "Stock: sell short 125 shares" in text
    assert "What it costs to borrow the shares is not counted." in text
    # 125 x 14.40, and 0.10% of 12,500 and of 14,300.
    assert "wrong (114.40), the stock loses 1,826.80." in text
    assert "borrow" not in view().text


def test_an_option_that_ends_with_the_view_and_the_usual_rate() -> None:
    asked = {k: v for k, v in VIEW.items() if k != "rate"} | {"days": 45}
    found = one_view("AAA", api=Api(), now=NOW, expiry=EXPIRY, **asked)
    assert found.data["option"]["days_left"] == 0
    assert column(found, "option") == pytest.approx([380, -20, -420, -420])
    assert "a rate of 4%" in found.text


def test_only_options_of_the_right_kind_are_taken() -> None:
    calls = (row("call", 90, 10.5), row("call", 105, 2.0), row("call", 104, 2.3))
    found = view(Api(row("put", 100, 4.2), *calls))
    assert (found.data["option"]["kind"], found.data["option"]["strike"]) == ("call", 104)


def test_a_pair_is_bought_in_parts() -> None:
    class Coin(Api):
        def get(self, path: str, params: dict | None = None):
            if path == "/api/candles":
                return {"candles": [[1_798_329_600, 100.0, 100.0, 100.0, 100.0, 1.0]]}
            return []

    found = one_view("BTC/USD", api=Coin(), now=NOW, **{**VIEW, "risk": 3})
    assert found.data["stock"]["shares"] == pytest.approx(0.75)
    assert column(found, "stock")[0] == pytest.approx(6 - 0.001 * (75 + 81))
    assert "Stock: buy 0.75 shares" in found.text


def test_a_view_of_one_day_reads_as_one_day() -> None:
    assert "within 1 day, and" in view(days=1).text
    none_later = view(Api(row(expiry="2026-12-29")), days=1).text
    assert "1.5 times your 1 day." in none_later
    today_only = view(Api(row(expiry="2026-12-28")), days=1, expiry="2026-12-28").text
    assert "the last day of your view, 1 day away" in today_only
