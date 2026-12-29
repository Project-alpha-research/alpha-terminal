"""`long_test`: one strategy with dividends and interest on cash, beside holding with the same.

Seams: `long_test` on a made-up store of flat prices, where every figure is worked out by hand, and
`benchmarks.compare`. The accounting itself has its own tests in `test_engine_income.py`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import benchmarks, checks
from alpha_terminal.engine.accounting import account
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import load_run, sizes_used
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_test import long_test
from alpha_terminal.luck import luck_check
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.words import NO_EDGE_FACT
from alpha_terminal.sizing import bet_size, compare_sizes
from alpha_terminal.split_by import split_by

DAYS = pd.bdate_range("2020-01-01", periods=120)
HOLD_ON = 'trades = [{"entry_i": 5, "exit_i": 110}]'
READS = 'paid = df["dividend"]\n' + HOLD_ON
PRICES_SHARED = "Both sides of this comparison leave dividends and interest out."
RANDOM = ("ReturnPerYearPct", "LowPct", "HighPct", "BeatPct")


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: Path) -> Callable[..., None]:
    """AAA at 100 a day with one dividend of 1.00 on bar 50, and a Fed funds rate for every day."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "main"
    for folder in ("store/bars", "store/actions", "context/fred"):
        (root / folder).mkdir(parents=True)

    def write(
        rate: float = 0.0,
        prices: np.ndarray | float = 100.0,
        rates_from: str = "2019-12-01",
        paid_on: tuple[int, ...] = (50,),
        last_close: float | None = None,
    ) -> None:
        count = len(prices) if isinstance(prices, np.ndarray) else len(DAYS)
        bars = {"ts": DAYS[:count].tz_localize("UTC"), "volume": 1.0}
        frame = pd.DataFrame(bars | dict.fromkeys(("open", "high", "low", "close"), prices))
        frame.loc[count - 1, ["high", "close"]] = last_close or frame["close"].iloc[-1]
        frame.to_parquet(root / "store/bars/AAA.parquet", index=False)
        kind = {"action_type": "dividend", "amount": 1.0}
        paid = [{**kind, "ex_date": f"{DAYS[bar]:%Y-%m-%d}"} for bar in paid_on]
        (root / "store/actions/AAA.json").write_text(json.dumps(paid))
        days = pd.date_range(rates_from, DAYS[-1]).date
        rates = {"series_id": "DFF", "obs_date": days, "value": rate, "known_from": days}
        path = root / "context/fred/DFF.parquet"
        pd.DataFrame(rates).to_parquet(path, index=False)
        told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        path.with_suffix(".json").write_text(json.dumps(told))

    write()
    return write


def finals(data: dict) -> dict[str, float]:
    return {name: row["final_equity"] for name, row in data["rows"].items()}


def test_a_dividend_is_in_both_rows_with_it_and_in_no_row_without(store) -> None:
    found = long_test(HOLD_ON, "AAA", commission_pct=0)
    assert finals(found.data) == {
        "strategy with": 101_000.0,
        "holding with": 101_000.0,
        "strategy without": 100_000.0,
        "holding without": 100_000.0,
    }
    [row] = read_rows()
    assert (row["variants"], row["market"], row["kind"]) == (1, "AAA|1d", "run")
    source = row["readings"]["alphaDataSource"]
    assert source == (
        "AAA, 2020-01-01 to 2020-06-16, files on this computer, Yahoo Finance, "
        "with dividends and interest"
    )
    assert row["readings"]["alphaDividends"] == 1000.0


def test_the_text_holds_what_the_owner_needs(store) -> None:
    text = str(long_test(HOLD_ON, "AAA", commission_pct=0))
    assert len(text) < 3000
    for said in (
        "Strategy, with dividends and interest",
        "Holding, on prices alone",
        "Earlier part",
        "2020-01-01 to ",
        " to 2020-06-16",
        "Dividends received less paid: 1,000.00 dollars.",
        "Interest on idle cash: 0.00 dollars.",
        "Trades: 1.",
        "not after costs",
        "Run 1; 1 try on this market.",
        "Dividends are paid on the ex-date here; in life they come some weeks later. Taxes are "
        "left out. Idle cash earns the Fed funds rate, which a broker may not pay in full.",
        "This name exists today; names that failed are not in these files.",
    ):
        assert said in text


def test_idle_cash_earns_the_rate_and_holding_earns_none(store) -> None:
    store(rate=3.6)  # 3.6% over 360 days is 1 dollar a day on 10,000
    found = long_test("trades = []", "AAA", dividends=False, commission_pct=0)
    # 167 calendar days between the first and the last bar, compounded over 119 steps.
    assert found.data["interest"] == pytest.approx(1684, abs=3)
    ends = finals(found.data)
    assert ends["strategy with"] == pytest.approx(100_000 + found.data["interest"])
    assert ends["strategy without"] == ends["holding with"] == ends["holding without"] == 100_000
    [row] = read_rows()
    assert row["readings"]["alphaDataSource"].endswith("Yahoo Finance, with interest")
    assert "alphaDividends" not in row["readings"]


EARNS_NONE = "Holding earns none, because all its money is invested."
PUTS_BACK = "Holding puts each dividend back into the fund at the open of its ex-date."
FIVE = np.array([100.0, 100.0, 50.0, 50.0, 50.0])


def test_dividends_put_back_buy_more_of_the_fund(store) -> None:
    store(prices=FIVE, last_close=60.0, paid_on=(2, 3))
    found = long_test("trades = []", "AAA", cash=False, commission_pct=0)
    ends = finals(found.data)
    # 1,000 shares grow to 1,020 and to 1,040.4, each worth 60 at the end.
    assert ends["holding with"] == pytest.approx(62_424)
    assert ends["holding without"] == pytest.approx(60_000)
    assert found.text.count(PUTS_BACK) == 1
    assert [row["variants"] for row in read_rows()] == [1]


def test_every_place_shows_the_one_holding(store) -> None:
    prices, paid_on = np.linspace(100.0, 200.0, len(DAYS)), tuple(range(5, 105, 10))
    store(rate=5.0, prices=prices, paid_on=paid_on)
    found = long_test(HOLD_ON, "AAA", commission_pct=0)
    held, stats = found.data["rows"]["holding with"], found.data["stats"]
    # 1,000 shares, and each dividend of 1.00 a share buys at the open of its day.
    shares = 1_000 * np.prod(1 + 1 / prices[list(paid_on)])
    assert held["final_equity"] == pytest.approx(shares * 200)
    assert held["return_per_year_pct"] == stats["alphaHoldReturnPerYearPct"]
    days = (DAYS[-1] - DAYS[0]).days * len(DAYS) / (len(DAYS) - 1)
    yearly = ((shares * 200 / 100_000) ** (365.25 / days) - 1) * 100
    assert held["return_per_year_pct"] == pytest.approx(yearly)
    shown = f"{yearly:.1f}%"
    assert f"Holding the market made {shown} a year: " in stats["alphaNotes"]
    [row] = [line for line in found.text.splitlines() if line.startswith("Holding, with")]
    assert shown in row
    page = [block.get("text", "") for block in idea_document("idea", read_rows())]
    [beside] = [text for text in page if text.startswith("Beside")]
    assert beside.splitlines()[1].split()[4] == shown  # after "Return a year" and the strategy


def test_a_dividend_on_the_first_bar_goes_to_no_holder(store) -> None:
    store(prices=FIVE, last_close=60.0, paid_on=(0,))
    ends = finals(long_test("trades = []", "AAA", cash=False, commission_pct=0).data)
    assert ends["holding with"] == pytest.approx(60_000)


def test_a_rate_adds_nothing_to_holding_that_keeps_no_cash(store) -> None:
    store(rate=5.0)
    rated = long_test("trades = []", "AAA", commission_pct=0)
    bare = long_test("trades = []", "AAA", cash=False, commission_pct=0)
    ends, without = finals(rated.data), finals(bare.data)
    assert ends["holding with"] == without["holding with"]
    assert EARNS_NONE in rated.text
    assert "Holding earns" not in bare.text


@pytest.mark.parametrize("dividends", [False, True], ids=["switched-off", "none-paid"])
def test_without_dividends_holding_is_the_price_alone(store, dividends: bool) -> None:
    store(rate=5.0, paid_on=())
    found = long_test("trades = []", "AAA", dividends=dividends, commission_pct=0)
    assert EARNS_NONE in found.text
    ends = finals(found.data)
    assert ends["holding with"] == ends["holding without"] == 100_000
    assert (PUTS_BACK in found.text) == dividends


def test_both_switches_off_is_one_run_on_prices(store) -> None:
    found = long_test(HOLD_ON, "AAA", dividends=False, cash=False)
    assert set(found.data["rows"]) == {"strategy without", "holding without"}
    [row] = read_rows()
    assert not {"alphaDividends", "alphaCashInterest"} & set(row["readings"])
    assert "ex-date" not in found.text
    assert "Fed funds" not in found.text


def test_the_switch_changes_no_trade_and_a_window_holds_for_both(store) -> None:
    rng = np.random.default_rng(3)
    store(rate=5.0, prices=100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS)))))
    window = {"start": "2020-02-03", "end": "2020-05-29"}
    script = 'trades = [{"entry_i": i, "exit_i": i + 4} for i in range(1, 60, 9)]'
    found = long_test(script, "AAA", **window)
    assert found.text.startswith("AAA")
    ends = finals(found.data)
    assert len(ends) == 4
    # The same window on prices alone, as a run of its own, gives the rows without the income.
    alone = long_test(script, "AAA", dividends=False, cash=False, **window)
    assert finals(alone.data) == {k: v for k, v in ends.items() if k.endswith("without")}
    for name, row in alone.data["rows"].items():
        assert row == pytest.approx(found.data["rows"][name])


@pytest.mark.parametrize(
    "script",
    [
        READS,
        'last = 110 if "dividend" in df else 90\ntrades = [{"entry_i": 5, "exit_i": last}]',
    ],
    ids=["stops-without-it", "trades-differ"],
)
def test_a_script_that_reads_the_new_columns_is_named_first(store, script: str) -> None:
    found = long_test(script, "AAA")
    assert "The script reads the dividends or the rate" in found.text.splitlines()[0]
    assert set(found.data["rows"]) == {"strategy with", "holding with"}
    assert "Strategy, on prices alone" not in found.text
    assert len(read_rows()) == 1


def test_holding_covers_the_days_that_the_script_kept(store) -> None:
    prices = np.linspace(100.0, 200.0, len(DAYS))
    store(prices=prices)
    script = (
        'df["average"] = df["close"].rolling(40).mean()\n'
        "df.dropna(inplace=True)\n"
        'trades = [{"entry_i": 0, "exit_i": 60}]'
    )
    found = long_test(script, "AAA", commission_pct=0)
    assert "81 daily bars from 2020-02-25" in found.text
    # Bought at the first bar that is left; the dividend of 1.00 a share comes after it.
    held = 100_000 / prices[39]
    ends = finals(found.data)
    assert ends["holding without"] == pytest.approx(held * 200)
    assert ends["holding with"] == pytest.approx(held * (1 + 1 / prices[50]) * 200)
    rows = found.data["rows"]
    growth = [rows[f"holding {kind}"]["return_per_year_pct"] for kind in ("with", "without")]
    assert growth[0] > growth[1]


def test_days_that_differ_without_the_columns_are_not_set_side_by_side(store) -> None:
    store(rates_from=f"{DAYS[10]:%Y-%m-%d}")
    # The rate is unknown on the first bars, so only the run with it loses them here.
    script = 'df.dropna(inplace=True)\ntrades = [{"entry_i": len(df) - 50, "exit_i": len(df) - 10}]'
    found = long_test(script, "AAA")
    assert "The script reads the dividends or the rate" in found.text.splitlines()[0]
    assert set(found.data["rows"]) == {"strategy with", "holding with"}


def test_a_pin_to_another_market_is_changed_to_the_tested_name(store) -> None:
    long_test("# my rule\n# run: BBB 4h\n" + HOLD_ON, "aaa_long")
    [row] = read_rows()
    assert row["market"] == "AAA|1d"
    assert row["pin"] == {"symbol": "AAA", "timeframe": "1d"}


def test_the_number_of_a_run_brings_its_script_and_params(store) -> None:
    script = 'trades = [{"entry_i": 5, "exit_i": int(params["k"])}]'
    long_test(script, "AAA", params={"k": 60})
    again = long_test(1, "AAA")
    other = long_test(1, "AAA", params={"k": 40})
    assert [again.data["dividends"], other.data["dividends"]] == pytest.approx([999, 0], abs=1)
    first, second, third = read_rows()
    assert first["script_sha256"] == second["script_sha256"] == third["script_sha256"]
    assert [row["options"]["params"]["k"] for row in read_rows()] == [60, 60, 40]


def test_a_ledger_that_cannot_be_written_is_said_loudly(store) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("damaged\n")
    text = long_test(HOLD_ON, "AAA").text
    assert text.startswith("Not recorded; not in the try count.")
    assert len(text) < 3000


def test_the_same_long_test_again_names_the_first_run(store) -> None:
    first, second = long_test(HOLD_ON, "AAA"), long_test(HOLD_ON, "AAA")
    said = "The same script, settings and market were tested before: run 1 on "
    assert said not in first.text and "alphaRepeatOfRun" not in first.data["stats"]
    lines = second.text.splitlines()
    assert lines[lines.index("Run 2; 1 try on this market.") + 1].startswith(said)
    assert second.text.count(said) == 1
    assert second.data["stats"]["alphaRepeatOfRun"] == 1


def test_the_same_long_test_written_anew_names_the_first_run(store) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 3} for i in (5, 25, 45, 65)]'
    first, second = long_test(script, "AAA"), long_test(f"# Written anew.\n{script}", "AAA")
    said = "A test with the same trades and settings was made before: run 1 on "
    assert said not in first.text
    lines = second.text.splitlines()
    assert lines[lines.index("Run 2; 1 try on this market.") + 1].startswith(said)
    assert second.text.count(said) == 1
    assert second.data["stats"]["alphaRepeatOfRun"] == 1


def test_bars_without_a_known_rate_are_named(store, tmp_path: Path) -> None:
    path = tmp_path / "data/main/context/fred/DFF.parquet"
    table = pd.read_parquet(path)
    late = table["obs_date"] >= DAYS[10].date()
    table[late].to_parquet(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    )
    text = long_test(HOLD_ON, "AAA").text
    assert (
        "No Fed funds rate is known on 11 of the 120 bars; idle cash earns nothing there." in text
    )
    path.unlink()
    with pytest.raises(LocalDataError, match="cash=False"):
        long_test(HOLD_ON, "AAA")


def test_random_dates_are_the_same_with_and_without_the_income(walk400: pd.DataFrame) -> None:
    raw = [{"entry_i": i, "exit_i": i + 5} for i in range(10, 390, 20)]
    raw[3]["qty"] = 40.0
    found = []
    paying = walk400.assign(dividend=np.where(np.arange(400) % 20 == 12, 2.0, 0.0), cash_rate=5.0)
    for bars in (walk400, paying):
        with call("run"):
            trades = AlphaEngine()._normalize(raw, bars)
            booked = account(trades, bars, 100_000.0, 0.001)
            sizes = [t.qty for t in trades]
            found.append(benchmarks.compare(trades, bars, booked, 100_000.0, 0.001, "seed"))
            assert [t.qty for t in trades] == sizes  # the strategy's own trades stay as booked
    (plain, said), (income, also) = found
    for key in RANDOM:
        assert income[f"alphaRandom{key}"] == plain[f"alphaRandom{key}"]
    assert income["alphaHoldReturnPerYearPct"] > plain["alphaHoldReturnPerYearPct"]
    assert PRICES_SHARED not in " ".join(said)
    assert PRICES_SHARED in " ".join(also)


def moving() -> np.ndarray:
    return 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.02, len(DAYS))))


@pytest.mark.parametrize(
    "warm_up", ["", 'df["a"] = df["close"].rolling(20).mean()\ndf.dropna(inplace=True)\n']
)
def test_the_whole_account_is_a_size_of_one_with_interest(store, warm_up: str) -> None:
    store(rate=50.0, prices=moving())
    script = warm_up + 'trades = [{"entry_i": i, "exit_i": i + 4} for i in range(9, 90, 9)]'
    found = long_test(script, "AAA", commission_pct=0.1)
    assert found.data["interest"] > 5_000
    assert sizes_used(load_run(1).result) == pytest.approx(np.ones(9), rel=1e-9)
    used = bet_size(1).data["rows"][0]
    assert (used["name"], used["size"]) == ("used", pytest.approx(1.0, rel=1e-9))


def test_the_size_counts_interest_earned_beside_open_trades(store) -> None:
    store(rate=36.0)  # 0.1% a day on the idle half
    script = (
        'trades = [{"entry_i": 0, "exit_i": 100, "exit": 101.0, "qty": 500}, '
        '{"entry_i": 1, "exit_i": 101, "exit": 99.0, "qty": 100}]\n'
        'df["high"], df["low"] = 102.0, 98.0'
    )
    long_test(script, "AAA", dividends=False, commission_pct=0)
    # One night at 0.1% on the idle 50,000 stands beside the first trade when the second starts.
    wanted = [0.5, 10_000 / 100_050]
    assert sizes_used(load_run(1).result) == pytest.approx(wanted, rel=1e-9)


def test_a_trade_that_held_nothing_is_not_counted_with_interest(store) -> None:
    store(rate=50.0, prices=moving())
    alone = 'trades = [{"entry_i": i, "exit_i": i + 6} for i in range(9, 90, 9)]'
    beside = alone + '\ntrades += [{"entry_i": i + 2, "exit_i": i + 4} for i in range(9, 90, 9)]'
    for script in (alone, beside):
        long_test(script, "AAA", dividends=False, commission_pct=0)
    first, second = bet_size(1), bet_size(2)
    assert (second.data["trades"], second.data["empty"]) == (9, 9)
    assert second.data["rows"] == first.data["rows"]


LEFT_OUT = "Dividends and interest are left out of every row."
MARKET_ALONE = (
    "The market's returns leave dividends and interest out; the run's returns hold the ones it "
    "was tested with."
)


def test_comparing_sizes_leaves_the_income_out_and_says_so(store) -> None:
    store(rate=50.0, prices=moving())
    script = 'trades = [{"entry_i": i, "exit_i": i + 6} for i in range(29, 110, 9)]'
    tested = long_test(script, "AAA", commission_pct=0.1)
    assert min(tested.data["dividends"], tested.data["interest"]) > 500
    found = compare_sizes(1)
    same, alone = found.data["rows"][0], tested.data["rows"]["strategy without"]
    assert same["rule"] == "same share"
    assert same["year_pct"] == pytest.approx(alone["return_per_year_pct"], rel=1e-9)
    assert same["sharpe"] == pytest.approx(alone["sharpe"], rel=1e-9)
    assert same["worst_fall_pct"] == pytest.approx(alone["worst_fall_pct"], rel=1e-9)
    assert LEFT_OUT in found.text.splitlines()
    long_test(script, "AAA", dividends=False, cash=False, commission_pct=0.1)
    plain = compare_sizes(3)
    assert plain.data["rows"] == found.data["rows"]
    assert LEFT_OUT not in plain.text


def test_the_profit_concentration_names_the_trades_when_cash_earned_interest(store) -> None:
    def script(first: float, second: float) -> str:
        return (
            'df["high"], df["low"] = 110.0, 90.0\n'
            f'trades = [{{"entry_i": 5, "exit_i": 9, "exit": {first}, "qty": 100}}, '
            f'{{"entry_i": 20, "exit_i": 25, "exit": {second}, "qty": 100}}]'
        )

    store(rate=5.0)
    long_test(script(110.0, 105.0), "AAA", commission_pct=0)
    assert (
        "the best 1 of 2 trades made 67% of the trades' profit; without the single best trade "
        "that profit would be 500." in luck_check(1).text
    )
    # The interest makes a net profit here, although the trades lose.
    lost = long_test(script(99.0, 98.0), "AAA", commission_pct=0)
    assert lost.data["rows"]["strategy with"]["final_equity"] > 100_000
    assert "not computed (no trades, or the trades made no profit)." in luck_check(3).text
    long_test(script(110.0, 105.0), "AAA", cash=False, commission_pct=0)
    assert "made 67% of the net profit; " in luck_check(5).text


def test_a_split_says_that_the_market_beside_the_run_has_no_income(store) -> None:
    long_test(HOLD_ON, "AAA")
    long_test(HOLD_ON, "AAA", dividends=False, cash=False)
    assert MARKET_ALONE in split_by(1, "DFF", edges=[1]).text
    assert MARKET_ALONE not in split_by(2, "DFF", edges=[1]).text


def test_a_run_that_was_not_checked_for_look_ahead_says_so(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "look-ahead" not in long_test(HOLD_ON, "AAA").text.lower()
    monkeypatch.setattr("alpha_terminal.engine.lookahead.SKIP_AFTER_SECONDS", 0.0)
    text = long_test(HOLD_ON, "AAA").text
    said = "This run was not checked for look-ahead."
    assert text.count(said) == 1
    assert text.index(said) < text.index("Return a year")


STEP = np.r_[np.full(21, 100.0), np.full(20, 110.0)]
ONE_BAR = 'trades = [{{"entry_i": 20, "exit_i": 21, "direction": "{}"}}]'


@pytest.mark.parametrize(("direction", "least", "most"), [("long", 95, 100), ("short", 0, 0)])
def test_the_text_holds_the_random_dates_of_the_run(
    store, direction: str, least: float, most: float
) -> None:
    """One bar can start on 40 bars and only bar 20 moves: long is the best place, short the worst.

    The middle place earns nothing and pays 0.2% in 56 days, which is 1.3% a year.
    """
    store(prices=STEP, paid_on=())
    found = long_test(ONE_BAR.format(direction), "AAA", dividends=False, cash=False)
    beat = found.data["stats"]["alphaRandomBeatPct"]
    assert least <= beat <= most
    (line,) = [line for line in found.text.splitlines() if "random dates" in line]
    assert line.startswith("Random dates: the same trades placed on random dates made -1.3% a year")
    assert line.endswith(f"the strategy beat {beat:.0f}% of them.")
    assert found.text.count("random dates") == 1


def test_the_random_dates_say_that_they_leave_the_income_out(store) -> None:
    text = long_test(ONE_BAR.format("long"), "AAA").text
    (line,) = [line for line in text.splitlines() if "random dates" in line]
    assert line.endswith(f"% of them. {PRICES_SHARED}")


def test_random_dates_that_cannot_be_drawn_have_their_reason(store) -> None:
    store(prices=STEP)
    fill = 'trades = [{"entry_i": 0, "exit_i": 20}, {"entry_i": 20, "exit_i": 40}]'
    lines = long_test(fill, "AAA").text.splitlines()
    assert lines.count("Random dates: not computed, because the trades fill all the bars.") == 1
    assert "\n".join(lines).count("Random dates") == 1


def test_the_random_dates_stand_once_when_the_ledger_cannot_be_written(store) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("damaged\n")
    text = long_test(HOLD_ON, "AAA").text
    assert text.count("Random dates: ") == 1 and text.count("Holding the market made") == 0


def test_holding_shows_its_earlier_and_its_recent_part(store) -> None:
    store(paid_on=(), last_close=110.0)
    script = 'trades = [{"entry_i": 5, "exit_i": 20}]'
    found = long_test(script, "AAA", dividends=False, cash=False, commission_pct=0)
    stats = found.data["stats"]
    assert stats["alphaSplitDate"] == "2020-04-22"
    assert stats["alphaEarlierReturnPerYearPct"] == stats["alphaRecentReturnPerYearPct"] == 0.0
    # The recent path runs from 2020-04-21 to 2020-06-16: 56 days, in which 100 became 110.
    recent = (1.10 ** (365.25 / 56) - 1) * 100
    assert stats["alphaHoldEarlierReturnPerYearPct"] == 0.0
    assert stats["alphaHoldRecentReturnPerYearPct"] == pytest.approx(recent)
    rows = [re.split(r"\s{2,}", line) for line in found.text.splitlines()]
    assert ["Holding, return a year", "0.0%", "86.2%"] in rows
    assert [row[0] for row in rows].count("Holding, Sharpe") == 1
    assert ["Holding, worst fall", "0.0%", "0.0%"] in rows
    assert "a year: 0.0% in the earlier part and 86.2% in the recent part." in stats["alphaNotes"]


@pytest.mark.parametrize(
    ("ends", "said", "no_edge"),
    [((0.50, 1.08), "0.50 to 1.08", 0), ((-0.30, 1.20), "-0.30 to 1.20", 1), ((0.0, 0.0), "", 0)],
)
def test_the_text_states_the_sharpe_range_after_the_split_table(
    store, monkeypatch: pytest.MonkeyPatch, ends: tuple[float, float], said: str, no_edge: int
) -> None:
    monkeypatch.setattr(checks, "sharpe_interval", lambda *_: ends)
    store(prices=moving())
    text = long_test(HOLD_ON, "AAA").text
    assert text.count(NO_EDGE_FACT) == no_edge
    assert text.count("Sharpe range (95%") == bool(said)
    if said:
        lines = text.splitlines()
        (at,) = [i for i, line in enumerate(lines) if said in line]
        assert lines[at - 1].startswith("Holding, worst fall")
        assert (lines[at + 1] == NO_EDGE_FACT) == no_edge
