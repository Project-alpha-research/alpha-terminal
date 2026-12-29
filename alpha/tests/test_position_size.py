"""Position size: the worked cases of the order, seen through the one call the owner makes."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.setup_lab import load
from alpha_terminal.sizing import position_size
from alpha_terminal.sizing.fees import order_fee
from alpha_terminal.terminal_api import TerminalApi

DAY = 86400
MON = 1578268800  # 2020-01-06 00:00 UTC
LONG = {"entry": 100, "stop": 96}
SHORT = {"entry": 100, "stop": 104}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture
def closes(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The closes the fake terminal sends, one a day from 2020-01-06; the test fills the list."""
    sent: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[{"symbol": "SPY", "category": "Stocks"}])
        bars = [[MON + i * DAY, c, c, c, c, 1.0] for i, c in enumerate(sent)]
        return httpx.Response(200, json={"candles": bars})

    use_terminal(monkeypatch, answer)
    return sent


def use_terminal(monkeypatch: pytest.MonkeyPatch, answer: object) -> None:
    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
    monkeypatch.setattr(load, "TerminalApi", lambda: TerminalApi(client=client))


def line(result: object, start: str) -> str:
    return next(row for row in str(result).splitlines() if row.startswith(start))


def test_the_fee_of_one_order() -> None:
    table = {"pct": 0.1, "per_share": 0.005, "minimum": 1.0}
    assert order_fee(100, 25, **table) == 1.0
    assert order_fee(1000, 25, **table) == 5.0
    assert order_fee(100, 25, pct=0.1) == 2.5
    assert order_fee(100, 25, pct=0.1, minimum=3.0) == 3.0
    assert order_fee(0, 25, **table) == 0


def test_a_long_trade() -> None:
    result = position_size(5000, **LONG, risk_pct=1)
    assert str(result).splitlines() == [
        "12 shares, long.",
        "Loss at the stop: 48.00 (0.96% of the account).",
        "Total value: 1,200.00 (0.24 times your money).",
        "Fees: 1.20 to buy and 1.15 to sell at the stop. Loss at the stop with fees: 50.35.",
        "Fee used: 0.10% of the value of each order. "
        "It is an example until you give your broker's own fee table.",
        "If the price opens 5% beyond the stop (91.20): loss 105.60 (2.11% of the account) "
        "before fees.",
        "If the price opens 10% beyond the stop (86.40): loss 163.20 (3.26% of the account) "
        "before fees.",
        "If the price opens 20% beyond the stop (76.80): loss 278.40 (5.57% of the account) "
        "before fees.",
        "The account and the prices are taken to be in the same currency.",
        "The stop sets the planned loss. It is not a maximum loss, because a price can open "
        "beyond a stop. It is also not a volatility target.",
    ]
    assert result.data["shares"] == 12
    assert result.data["loss_with_fees"] == pytest.approx(50.352)


def test_the_mirror_short() -> None:
    text = str(position_size(5000, **SHORT))
    assert text.startswith("12 shares, short.\nLoss at the stop: 48.00 (0.96%")
    assert "Fees: 1.20 to sell and 1.25 to buy back at the stop." in text
    assert "10% beyond the stop (114.40): loss 172.80" in text


def test_a_value_above_the_account_says_what_fits_without_borrowed_money() -> None:
    text = str(position_size(5000, entry=100, stop=99.5))
    assert text.startswith("100 shares, long.")
    assert (
        "This needs 2.0 times your money. Without borrowed money the most is 50 shares "
        "before fees, which risks 25.00." in text
    )
    assert "borrowed" not in str(position_size(5000, entry=100, stop=99))  # exactly the account


def test_floating_point_does_not_lose_a_share() -> None:
    assert position_size(10_000, entry=1.1, stop=1.0).data["shares"] == 1000


def test_when_not_one_share_fits() -> None:
    result = position_size(5000, entry=100, stop=40)
    assert str(result) == (
        "One share risks 60.00, more than the 50.00 you want to risk, so the answer is 0 shares."
    )
    assert result.data["shares"] == 0


def test_a_part_of_a_share_is_shown_with_six_digits(closes: list[float]) -> None:
    trade = {"entry": 100, "stop": 40}
    assert str(position_size(5000, **trade, whole=False)).startswith("0.833333 shares, long.")
    assert str(position_size(5000, **trade, symbol="BTC/USD")).startswith("0.833333 shares, long.")


def test_the_fees_the_owner_gives_are_used_and_stated() -> None:
    text = str(position_size(5000, **LONG, fee_per_share=0.005, min_fee=1.0))
    assert "Fees: 1.00 to buy and 1.00 to sell at the stop. Loss at the stop with fees: 50.00." in (
        text
    )
    assert "Fee used: 0.005 a share, at least 1.00 an order, as you gave it." in text
    text = str(position_size(5000, **LONG, commission_pct=0))
    assert "Fee used: 0.00% of the value of each order, as you gave it. " in text
    assert "not after costs" in text


def test_the_worst_day_against_a_long_and_a_short(closes: list[float]) -> None:
    closes += [100, 104, 93.6, 98.28]  # +4%, -10%, +5%
    long, short = (position_size(5000, **t, symbol="SPY") for t in (LONG, SHORT))
    assert line(long, "Worst") == (
        "Worst one-day fall of SPY, close to close: 10.00% on 2020-01-08. "
        "On this position that costs 120.00."
    )
    assert line(short, "Worst") == (
        "Worst one-day rise of SPY, close to close: 5.00% on 2020-01-09. "
        "On this position that costs 60.00."
    )
    assert line(long, "Read") == (
        "Read: daily bars from 2020-01-06 to 2020-01-09, UTC days with extended hours. "
        "A worse day can come."
    )
    assert len(str(long)) < 1500


def test_a_newer_bar_counts_only_when_its_move_is_larger(closes: list[float]) -> None:
    closes += [100, 90, 90]
    before = line(position_size(5000, **LONG, symbol="SPY"), "Worst")
    closes.append(81)  # the same fall again
    assert line(position_size(5000, **LONG, symbol="SPY"), "Worst") == before
    closes[-1] = 72
    after = line(position_size(5000, **LONG, symbol="SPY"), "Worst")
    assert "20.00% on 2020-01-09" in after


def test_bars_without_a_move_against_the_trade_say_so(closes: list[float]) -> None:
    closes += [100, 101]
    text = str(position_size(5000, **LONG, symbol="SPY"))
    assert "The daily bars of SPY hold no one-day fall." in text
    assert "A worse day can come." in text


def test_the_worst_day_of_the_owners_own_file(closes: list[float]) -> None:
    closes += [100, 100, 90, 99]
    text = str(position_size(10_000, entry=100, stop=95, symbol="RIVER", my_data=True))
    assert text.startswith("20 shares, long.") and "Total value: 2,000.00" in text
    assert "close to close: 10.00% on 2020-01-08. On this position that costs 200.00." in text
    assert "Data: My Data file 'RIVER', a local file and not LSE market data." in text


def test_no_answer_from_the_terminal_still_gives_the_size(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("gone", request=request)

    use_terminal(monkeypatch, gone)
    text = str(position_size(5000, **LONG, symbol="SPY"))
    assert text.startswith("12 shares, long.")
    assert "The past of SPY was not read, because its daily bars could not be loaded." in text


def test_a_market_with_no_bars_still_gives_the_size(closes: list[float]) -> None:
    text = str(position_size(5000, **LONG, symbol="SPY"))
    assert text.startswith("12 shares, long.")
    assert "The past of SPY was not read" in text


def test_london_prices_are_in_pence_and_the_longest_text_is_short(closes: list[float]) -> None:
    closes += [12000.5, 9000.25, 13000.75]
    result = position_size(
        5_000_000, entry=12345.67, stop=12300.12, symbol="LLOYDS.UK", fee_per_share=0.0035,
        min_fee=1.25,
    )  # fmt: skip
    assert "London prices are in pence, so give the account in pence too." in str(result)
    assert "borrowed" in str(result)
    assert len(str(result)) < 1500
    assert "pence" not in str(position_size(5000, **LONG))


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"account": 0}, "The account must be above 0, so there is no size."),
        ({"entry": -1}, "The entry must be above 0, so there is no size."),
        ({"stop": 0}, "The stop must be above 0, so there is no size."),
        ({"risk_pct": 0}, "The risk in percent must be above 0, so there is no size."),
        ({"stop": 100}, "The stop is equal to the entry, so there is no size."),
        ({"account": "much"}, "The account is not a number, so there is no size."),
        ({"stop": None}, "The stop is not a number, so there is no size."),
        ({"entry": float("nan")}, "The entry is not a number, so there is no size."),
        ({"min_fee": "x"}, "The smallest fee is not a number, so there is no size."),
        ({"commission_pct": -1}, "The commission must be 0 or more, so there is no size."),
    ],
)
def test_inputs_that_give_no_size_return_one_sentence(changed: dict, said: str) -> None:
    given = {"account": 5000, **LONG, **changed}
    result = position_size(given.pop("account"), **given)
    assert str(result) == said
    assert result.data == {"shares": None}


def test_nothing_is_written_to_the_ledger(closes: list[float]) -> None:
    closes += [100, 90]
    position_size(5000, **LONG, symbol="SPY")
    position_size(5000, entry=100, stop=40)
    assert not ledger_path().exists()


def test_the_panel_offers_it_with_a_prompt_that_names_the_call() -> None:
    tool = next(t for t in load_tools() if t.call == "alpha_terminal.sizing:position_size")
    assert "5,000 dollars, entry 100, stop 96, 1% risk?" in tool.prompt
    # The rules do not name this function, so the prompt has to.
    assert "position_size from alpha_terminal.sizing" in tool.prompt
