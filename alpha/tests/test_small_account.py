"""The account section of `real_costs`: whole shares, a smallest fee and typed rates.

The figures are worked by hand on bars whose prices change on one bar only. The runs trade 100,000,
as every run does; the call books the same trades for a small account.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.small_account import Terms, section, tax_due
from alpha_terminal.real_costs import real_costs
from alpha_terminal.sizing.fees import order_fee

DAY = 86400
TABLE = {"fee_per_share": 0.005, "min_fee": 1.0}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def steps(*levels: tuple[int, float], start: str = "2020-01-01") -> pd.DataFrame:
    """Daily bars that stay at each price for so many days; each bar opens and closes there."""
    price = np.concatenate([np.full(days, level) for days, level in levels])
    first = int(pd.Timestamp(start, tz="UTC").timestamp())
    return pd.DataFrame(
        {
            "ts": first + np.arange(len(price)) * DAY,
            "open": price,
            "high": price + 1,
            "low": price - 1,
            "close": price,
            "volume": 1000.0,
        }
    )


def backtest(frame: pd.DataFrame, trades: list[dict] | str, pct: float = 0, symbol: str = "TEST"):
    script = trades if isinstance(trades, str) else f"trades = {trades!r}"
    AlphaEngine().run(script, frame, symbol, "1d", {"commission_pct": pct})
    return len(read_rows())


def account_of(run: int, **typed) -> dict:
    return real_costs(run, **{"account": 5000, **typed}).data["account"]


ONE = [{"entry_i": 2, "exit_i": 7}]


def test_one_trade_in_whole_shares_with_a_smallest_fee() -> None:
    run = backtest(steps((5, 300.0), (5, 330.0)), ONE)
    found = account_of(run, **TABLE)
    assert found["exact_final"] == pytest.approx(5500.0)
    assert found["final"] == pytest.approx(5478.0)
    assert (found["made"][0]["shares"], found["fees"], found["orders"]) == (16, 2.0, 2)
    assert found["fee_of_order_pct"] == pytest.approx(2.0 / (16 * 630) * 100)
    text = str(real_costs(run, account=5000, **TABLE))
    assert "Your account of 5,000" in text and "5,478.00" in text and "5,500.00" in text
    assert "0.005 a share, at least 1.00 an order, as you typed it" in text
    assert order_fee(100, 25, pct=0.1, per_share=0.005, minimum=1.0) == 1.0


def test_the_fee_is_the_runs_own_percent_when_none_is_typed() -> None:
    run = backtest(steps((5, 300.0), (5, 330.0)), ONE, pct=0.1)
    found = account_of(run)
    assert found["fees"] == pytest.approx(16 * 630 * 0.001)
    assert "the run's own 0.1% of the value of each order" in str(real_costs(run, account=5000))
    # The exact row is the run itself on 5,000: the same return a year.
    tested = real_costs(run).data["fills"][0]
    assert found["exact_year_pct"] == pytest.approx(tested["year_pct"])


def test_a_market_dearer_than_the_account_is_not_traded_but_a_pair_is_in_parts() -> None:
    frame = steps((5, 6000.0), (5, 6600.0))
    whole = account_of(backtest(frame, ONE))
    assert (whole["made"], whole["none_fits"], whole["final"]) == ([], 1, 5000.0)
    run = backtest(frame, ONE, symbol="BTC/USD")
    parts = account_of(run)
    assert parts["made"][0]["shares"] == pytest.approx(5 / 6)
    assert (parts["none_fits"], parts["final"]) == (0, pytest.approx(5500.0))
    assert "Not one share fitted in 1 of 1 trades" in str(real_costs(1, account=5000))


def test_the_cash_also_pays_the_fee() -> None:
    run = backtest(steps((5, 100.0), (5, 110.0)), ONE)
    assert account_of(run, account=1000.5, min_fee=1.0)["made"][0]["shares"] == 9


def test_a_script_that_uses_half_uses_half_of_the_small_account() -> None:
    frame = steps((5, 100.0), (5, 110.0))
    run = backtest(frame, "trades = [{'entry_i': 2, 'exit_i': 7, 'qty': 500}]")
    found = account_of(run)
    assert found["made"][0]["shares"] == 25 and found["final"] == pytest.approx(5250.0)
    assert found["exact_final"] == pytest.approx(5250.0)


def test_the_share_is_of_the_closed_equity_in_the_order_of_the_engine() -> None:
    # The first trade doubles the account and leaves on the bar where the second one enters.
    frame = steps((5, 100.0), (5, 200.0), (5, 220.0))
    script = (
        "trades = [{'entry_i': 2, 'exit_i': 6}, "
        "{'entry_i': 6, 'exit_i': 11, 'qty': 500, 'side': 'short'}]"
    )
    found = account_of(backtest(frame, script))
    # 100,000 of 200,000 is half; the small account holds 10,000 then, so 25 shares short at 200.
    assert [made["shares"] for made in found["made"]] == [50, 25]
    assert found["final"] == pytest.approx(5000 + 5000 - 25 * 20)


def test_a_larger_smallest_fee_never_leaves_more(walk400) -> None:
    rng = np.random.default_rng(11)
    trades = [{"entry_i": i, "exit_i": i + int(rng.integers(1, 10))} for i in range(20, 380, 12)]
    run = backtest(walk400, trades, symbol="BTC/USD")
    assert len(trades) == 30
    finals = [account_of(run, min_fee=fee)["final"] for fee in (0, 1, 5, 20)]
    assert finals == sorted(finals, reverse=True) and len(set(finals)) == 4


def test_the_order_size_is_measured_on_the_bars_before_the_entry() -> None:
    def largest(bar: int | None) -> float:
        frame = steps((40, 100.0))
        if bar is not None:
            frame.loc[bar, "volume"] = 9000.0
        return account_of(backtest(frame, [{"entry_i": 25, "exit_i": 30}]))["volume"]["largest"]

    assert largest(None) == pytest.approx(50 / 1000)
    assert largest(25) == largest(None)
    assert largest(24) == pytest.approx(50 / 1400)
    assert largest(4) == largest(None)  # 21 bars before


def test_bars_without_volume_are_said() -> None:
    run = backtest(steps((40, 100.0)).assign(volume=0.0), [{"entry_i": 25, "exit_i": 30}])
    reading = real_costs(run, account=5000)
    assert reading.data["account"]["volume"] is None
    assert "These bars hold no volume" in str(reading)


TWICE = "trades = [{'entry_i': 1, 'exit_i': 74, 'qty': 2 * 100000 / 100}]"


def test_borrowed_money_costs_interest_for_the_days_it_is_held() -> None:
    run = backtest(steps((80, 100.0)), TWICE)
    found = account_of(run, financing_pct=5)
    assert found["made"][0]["shares"] == 100
    assert found["rates"]["interest"] == pytest.approx(50.0)
    assert found["rates"]["final"] == pytest.approx(4950.0)
    assert found["smaller"] == 0
    text = str(real_costs(run, account=5000, financing_pct=5))
    assert "Borrowed money at 5% a year: 50.00" in text


def test_without_a_rate_for_it_the_cash_limits_a_borrowed_size() -> None:
    run = backtest(steps((80, 100.0)), TWICE)
    found = account_of(run)
    assert (found["made"][0]["shares"], found["smaller"], found["rates"]) == (50, 1, None)
    assert "The cash made 1 trade smaller" in str(real_costs(run, account=5000))


def test_tax_carries_a_losing_year_and_is_taken_at_the_end() -> None:
    assert tax_due({2020: 100.0, 2021: -50.0, 2022: 80.0}, 30) == pytest.approx(39.0)
    assert tax_due({2022: 80.0, 2020: -100.0}, 30) == 0.0
    # The same three years as trades of ten shares, one closed in each year.
    frame = steps((200, 100.0), (200, 110.0), (400, 105.0), (200, 113.0))
    spans = ((100, 250), (300, 450), (780, 850))
    trades = [{"entry_i": i, "exit_i": j, "qty": 200} for i, j in spans]
    found = account_of(backtest(frame, trades), tax_pct=30)
    assert [made["shares"] for made in found["made"]] == [10, 10, 10]
    assert found["rates"]["tax"] == pytest.approx(39.0)
    assert found["rates"]["final"] == pytest.approx(5000 + 130 - 39)
    text = str(real_costs(1, account=5000, tax_pct=30))
    assert "Tax is taken off at the end, not year by year." in text
    assert "This is arithmetic, not tax advice." in text


def test_currency_is_paid_on_each_buy_and_each_sale() -> None:
    script = "trades = [{'entry_i': 2, 'exit_i': 7, 'qty': 200}]"
    found = account_of(backtest(steps((5, 100.0), (5, 110.0)), script), fx_pct=0.25)
    assert found["made"][0]["shares"] == 10  # 1,000 bought and 1,100 sold
    assert found["rates"]["currency"] == pytest.approx(5.25)
    assert found["rates"]["final"] == pytest.approx(5000 + 100 - 5.25)
    assert found["final"] == pytest.approx(5100.0)  # the rows above the typed rates


def test_an_edge_that_is_gone_a_day_later_leaves_the_account_alone() -> None:
    frame = steps((20, 100.0)).assign(open=101.0, high=101.5, low=99.5)
    trades = [{"entry_i": i, "exit_i": i + 1, "entry": 100.0} for i in (1, 3, 5, 7)]
    run = backtest(frame, trades)
    found = account_of(run, when="day_late")
    assert (found["made"], found["final"]) == ([], 5000.0)
    assert "one day later (chosen)" in str(real_costs(run, account=5000, when="day_late"))


def test_overlapping_trades_and_income_columns_are_said() -> None:
    both = [{"entry_i": 2, "exit_i": 7, "qty": 100}, {"entry_i": 4, "exit_i": 8, "qty": 100}]
    after = [{"entry_i": 2, "exit_i": 4}, {"entry_i": 4, "exit_i": 8}]
    said = "An open profit of another trade is not counted"
    frame = steps((5, 100.0), (5, 110.0))
    assert said in str(real_costs(backtest(frame, both), account=5000))
    assert said not in str(real_costs(backtest(frame, after), account=5000))
    left = "Dividends and interest on cash are left out of this section"
    paid = frame.assign(dividend=np.where(frame.index == 5, 1.0, 0.0), cash_rate=3.6)
    run = backtest(paid, after)
    assert left in str(real_costs(run, account=5000))
    assert account_of(run)["final"] == account_of(backtest(frame, after))["final"]


def test_without_an_account_one_line_says_how_to_ask() -> None:
    run = backtest(steps((5, 100.0), (5, 110.0)), ONE)
    plain, late = real_costs(run), real_costs(run, when="next_close")
    assert "Add account=5000 to see a small account." in str(plain)
    assert "account" not in plain.data
    assert "next close (chosen)" in str(late) and "chosen" not in str(plain)
    assert [r["options"] for r in read_rows()[1:]] == [{"run": 1}, {"run": 1, "when": "next_close"}]


@pytest.mark.parametrize(
    ("typed", "said"),
    [
        ({"account": 0}, "account must be a number above 0"),
        ({"account": "much"}, "account must be a number above 0"),
        ({"account": 5000, "min_fee": -1}, "min_fee must be a number of 0 or more"),
        ({"account": 5000, "min_fee": None}, "min_fee must be a number of 0 or more"),
        ({"account": 5000, "tax_pct": float("nan")}, "tax_pct must be a number of 0 or more"),
        ({"account": 5000, "when": "soon"}, "tested, next_open, next_close or day_late"),
    ],
)
def test_a_wrong_value_is_one_sentence_with_the_allowed_ones(typed: dict, said: str) -> None:
    run = backtest(steps((5, 100.0), (5, 110.0)), ONE)
    text = str(real_costs(run, **typed))
    assert said in text and "\n" not in text
    assert len(read_rows()) == 1


EVERYTHING = {"account": 12345.5, "when": "day_late", "fee_per_share": 0.0055, "min_fee": 1.05} | {
    "financing_pct": 5.25,
    "tax_pct": 32.5,
    "fx_pct": 0.255,
}
# Overlapping sizes, fills outside their bar, fills at a close, and a last trade with no bar left.
CROWDED = """trades = []
for i in range(30, len(df) - 13, 9):
    trade = {"entry_i": i, "exit_i": i + (12 if i % 4 else 1), "qty": 700 * (1 + i % 2)}
    if i % 4 == 0: trade["entry"] = df.close[i]
    if i % 4 == 1: trade["exit"] = df.close[i + 11] * 0.99
    trades.append(trade)
trades.append({"entry_i": len(df) - 1, "exit_i": len(df) - 1, "entry": df.close[len(df) - 1]})"""


def test_every_argument_at_once_is_one_row_and_a_short_text(walk400) -> None:
    run = backtest(walk400.assign(dividend=0.0), CROWDED, pct=0.175)
    text = str(real_costs(run, **EVERYTHING))
    rows = read_rows()
    assert len(rows) == 2 and rows[1]["variants"] == 0
    assert rows[1]["options"] == {"run": 1, **EVERYTHING}
    assert len(text) < 2900 and text.endswith(SURVIVORS)
    for part in ("Borrowed money at", "Currency at", "Tax at", "Trades overlap", "are left out of"):
        assert part in text


def test_a_long_text_leaves_two_cost_rows_out_and_says_so(monkeypatch, walk400) -> None:
    run = backtest(walk400, CROWDED, pct=0.05)
    full = str(real_costs(run, account=5000))
    monkeypatch.setattr("alpha_terminal.real_costs.LONGEST", 1000)
    short = str(real_costs(run, account=5000))
    assert "0.05% (this run)" in short and "\n0.25%" in full and "\n0.25%" not in short
    assert "Left out to keep this short: the cost of 0.25%." in short


def test_in_parts_with_borrowing_allowed_the_walk_equals_the_engines_booking(walk400) -> None:
    rng = np.random.default_rng(5)
    trades = [
        {
            "entry_i": int(i),
            "exit_i": int(i + rng.integers(0, 15)),
            "qty": float(rng.uniform(100, 1500)),
            "side": str(rng.choice(["long", "short"])),
        }
        for i in rng.integers(1, 380, 60)
    ]
    for trade in trades:
        if trade["entry_i"] == trade["exit_i"]:
            trade["exit"] = float(walk400["close"][trade["exit_i"]])
    run = backtest(walk400, trades, pct=0.1, symbol="BTC/USD")
    found = account_of(run, financing_pct=0)
    assert found["overlap"] and len(found["made"]) == 60
    assert found["final"] == pytest.approx(found["exact_final"], rel=1e-9)
    assert found["rates"]["final"] == pytest.approx(found["exact_final"], rel=1e-9)


def test_later_bars_change_no_earlier_size(walk400) -> None:
    trades = [{"entry_i": i, "exit_i": i + 6} for i in range(25, 380, 12)]
    changed = walk400.copy()
    changed.loc[200:, ["open", "high", "low", "close", "volume"]] *= 2.0
    first, second = (
        [m for m in account_of(backtest(frame, trades), **TABLE)["made"] if m["bar"] < 200]
        for frame in (walk400, changed)
    )
    assert len(first) == 15 and first == second


def test_a_tiny_order_is_said_in_words_and_not_as_a_power_of_ten() -> None:
    frame = steps((40, 100.0)).assign(volume=8e7)
    text = str(real_costs(backtest(frame, [{"entry_i": 25, "exit_i": 30}]), account=5000))
    assert "middle less than 0.01%, largest less than 0.01%." in text


def test_what_rounding_leaves_of_the_cash_buys_no_parts() -> None:
    # The first trade takes all the cash and rounding leaves a trace of it for the second one.
    both = [{"entry_i": 2, "exit_i": 8, "qty": 1000}, {"entry_i": 3, "exit_i": 8, "qty": 500}]
    run = backtest(steps((9, 100.0)), both, pct=0.07, symbol="BTC/USD")
    found = account_of(run, account=3333.33)
    assert (len(found["made"]), found["none_fits"], found["no_money"]) == (1, 1, 0)


def test_a_trade_the_run_held_with_nothing_is_said_apart() -> None:
    frame = steps((40, 100.0))
    beside = [{"entry_i": 2, "exit_i": 20}, {"entry_i": 4, "exit_i": 8}]
    run = backtest(frame, beside, pct=0.1)
    found = account_of(run)
    assert (len(found["made"]), found["none_fits"], found["no_money"]) == (1, 0, 1)
    assert "In 1 the run itself had no free money." in str(real_costs(run, account=5000))


def test_one_trade_after_the_other_grows_with_the_whole_cash() -> None:
    frame = steps((5, 100.0), (5, 200.0), (5, 220.0))
    trades = [{"entry_i": 2, "exit_i": 6}, {"entry_i": 6, "exit_i": 11}]
    found = account_of(backtest(frame, trades, symbol="BTC/USD"))
    assert found["final"] == pytest.approx(5000 * 2 * 1.1)
    paid = account_of(backtest(frame, trades, pct=0.1, symbol="BTC/USD"))
    # The cash also pays 0.1% of the value: 5,000 buys 5,000 / 1.001, and so again after the gain.
    first = 5000 / 1.001 * (2 - 0.002)
    assert paid["final"] == pytest.approx(first / 1.001 * (1.1 - 0.0011))


def test_the_currency_cost_comes_out_of_the_cash_too() -> None:
    run = backtest(steps((5, 100.0), (5, 110.0)), ONE, pct=0.1, symbol="BTC/USD")
    rates = account_of(run, fx_pct=0.4)["rates"]
    value = 5000 / 1.005  # nothing is borrowed for the fee or the exchange
    assert rates["currency"] == pytest.approx(value * 2.1 * 0.004)
    assert rates["final"] == pytest.approx(value * (1.1 - 1.1 * 0.005))


def test_interest_counts_from_the_closed_equity() -> None:
    # A fee of 1.00 is paid at the entry; the closed equity is 5,000 until the trade has left.
    found = account_of(backtest(steps((80, 100.0)), TWICE), financing_pct=5, min_fee=1.0)
    assert found["rates"]["interest"] == pytest.approx(5000 * 0.05 * 73 / 365)
    assert found["rates"]["final"] == pytest.approx(5000 - 50 - 2)


def test_a_share_that_rounding_makes_a_little_less_than_whole_is_whole() -> None:
    assert 70.49 / 10.07 < 7
    run = backtest(steps((10, 10.07)), ONE)
    assert account_of(run, account=70.49)["made"][0]["shares"] == 7


def test_the_middle_and_the_largest_order_and_the_fees_a_year_by_hand() -> None:
    frame = steps((60, 100.0))
    frame.loc[30:, "volume"] = 4000.0
    trades = [{"entry_i": i, "exit_i": i + 2} for i in (5, 25, 55)]
    found = account_of(backtest(frame, trades), min_fee=1.0)
    # The entry at bar 5 has too few bars before it. 49 shares each, for the fee takes the 50th.
    assert found["volume"] == pytest.approx(
        {"entries": 2, "middle": 49 * (1 / 1000 + 1 / 4000) / 2, "largest": 49 / 1000}
    )
    assert found["fees"] == 6.0
    assert found["fees_year_pct"] == pytest.approx(6 / 5000 / (60 / 365.25) * 100)


def test_two_positions_that_need_borrowed_money_together_are_said() -> None:
    both = [{"entry_i": 2, "exit_i": 7, "qty": 800}, {"entry_i": 4, "exit_i": 8, "qty": 800}]
    found = account_of(backtest(steps((10, 100.0)), both))
    assert [made["shares"] for made in found["made"]] == [40, 10]
    assert found["smaller"] == 1


@pytest.mark.parametrize("symbol", ["TEST", "BTC/USD"])
def test_a_fee_that_lowers_the_small_account_is_not_called_borrowed_money(symbol: str) -> None:
    # Half the account stays open while three trades use the free cash and pay the smallest fee.
    trades = [{"entry_i": 2, "exit_i": 30, "qty": 500}]
    trades += [{"entry_i": i, "exit_i": i + 4} for i in (4, 10, 16)]
    run = backtest(steps((40, 100.0)), trades, symbol=symbol)
    reading = real_costs(run, account=5000, min_fee=1.0)
    assert len(reading.data["account"]["made"]) == 4
    assert reading.data["account"]["smaller"] == 0
    assert "borrow" not in str(reading)


def test_a_borrowed_size_that_the_cash_can_pay_is_not_called_smaller() -> None:
    # The run borrows for its second trade. The small account could not buy one share of the first
    # one, so its cash is free and pays the second one in full.
    frame = steps((3, 6000.0), (7, 100.0))
    both = [{"entry_i": 1, "exit_i": 8, "qty": 15}, {"entry_i": 5, "exit_i": 8, "qty": 800}]
    found = account_of(backtest(frame, both))
    assert (found["made"][0]["shares"], found["none_fits"], found["smaller"]) == (40, 1, 0)


def test_the_amounts_from_before_the_rates_to_after_them_add_up() -> None:
    terms = Terms(account=5000, fx_pct=0.25)
    found = account_of(backtest(steps((5, 100.0), (5, 110.0)), ONE), fx_pct=0.25)
    found["final"] = 8564.15
    found["rates"] |= {"currency": 2140.25, "final": 5158.35}
    said = "Profit lost or saved because the account was smaller: 1,265.55."
    assert said in section(found, terms, 0.0, "as tested")


def test_a_smaller_account_is_said_on_a_run_with_every_rate() -> None:
    frame = steps((5, 100.0), (5, 200.0), (5, 300.0))
    trades = [{"entry_i": 2, "exit_i": 6}, {"entry_i": 6, "exit_i": 11}]
    run = backtest(frame, trades)
    # 50 shares become 10,000 and 50 again 15,000. With 1% on each order 49 fit first, then
    # 4,900 + 4,753 in cash buy 48 at 200: 100 less for the first trade, 200 less for the second.
    rates = account_of(run, fx_pct=1)["rates"]
    assert rates["currency"] == pytest.approx(49 + 98 + 96 + 144)
    assert rates["final"] == pytest.approx(15000 - 387 - 300)
    said = "Profit lost or saved because the account was smaller: 300.00."
    assert said in str(real_costs(run, account=5000, fx_pct=1))
    flat = backtest(steps((10, 100.0)), "trades = [{'entry_i': 2, 'exit_i': 7, 'qty': 200}]")
    said = "Profit lost or saved because the account was smaller: 0.00."
    assert said in str(real_costs(flat, account=5000, fx_pct=0.25))
