"""`bet_size`: the size with the fastest growth, the same at the low end of the edge, in one text.

Most cases plant the profit of each trade: every trade buys at 100 and sells at the price that
gives the wanted profit, on bars wide enough to hold it. The figures are then worked by hand.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.held import held_trades
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, load_run, record_look
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.sizing import bet_size
from alpha_terminal.sizing.kelly import _during, growth_optimal, outcome

IN_TURN = [0.2, -0.1] * 10


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def wide(count: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": 1577836800 + np.arange(count) * 86400,
            "open": 100.0,
            "high": 200.0,
            "low": 10.0,
            "close": 100.0,
            "volume": 1000.0,
        }
    )


def backtest(frame: pd.DataFrame, trades: list[dict] | str, pct: float = 0.0) -> int:
    script = trades if isinstance(trades, str) else f"trades = {trades!r}"
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": pct})
    return len(read_rows())


def planted(returns, **extra) -> int:
    """A run whose trades, one after the other, have these returns."""
    trades = [
        {"entry_i": 2 * k, "exit_i": 2 * k + 1, "entry": 100.0, "exit": 100.0 * (1 + float(r))}
        | extra
        for k, r in enumerate(returns)
    ]
    return backtest(wide(2 * len(trades) + 2), trades)


def test_the_sizes_and_what_each_would_have_done_by_hand() -> None:
    reading = bet_size(planted(IN_TURN))
    rows = {row["name"]: row for row in reading.data["rows"]}
    assert reading.data["trades"] == 20
    assert [rows[k]["size"] for k in ("full", "half", "quarter")] == pytest.approx(
        [2.5, 1.25, 0.625]
    )
    # Each pair of trades grows by 1 + 0.1 s - 0.02 s^2; ten pairs.
    wanted = {"full": (3.2473, 25.0), "half": (2.4501, 12.5), "quarter": (1.7031, 6.25)}
    for name, (final, fall) in {**wanted, "used": (2.1589, 10.0)}.items():
        assert rows[name]["final"] == pytest.approx(final, abs=5e-5)
        assert rows[name]["worst_fall_pct"] == pytest.approx(fall)
        assert rows[name]["worst_trade_pct"] == pytest.approx(fall)
    text = str(reading)
    assert "2.50" in text and "3.2473" in text and "25.00%" in text
    assert "A size above 1.00 needs borrowed money, and its interest is not counted." in text


def test_trades_without_skill_have_no_size_at_the_low_end() -> None:
    reading = bet_size(planted(np.random.default_rng(0).normal(0, 0.02, 200)))
    rows = {row["name"]: row for row in reading.data["rows"]}
    assert reading.data["mean_pct"] == pytest.approx(0.03, abs=0.005)
    assert reading.data["low_pct"] == pytest.approx(-0.25, abs=0.02)
    assert rows["full"]["size"] == pytest.approx(0.82, abs=0.01)
    assert rows["low"]["size"] == 0.0 and rows["low"]["final"] == 1.0
    said = "At the low end of the range there is no edge, so the size there is 0."
    assert said in str(reading)


def test_an_edge_has_a_smaller_size_at_the_low_end() -> None:
    reading = bet_size(planted(np.random.default_rng(1).normal(0.01, 0.03, 200)))
    rows = {row["name"]: row for row in reading.data["rows"]}
    assert rows["full"]["size"] == pytest.approx(8.9, abs=0.1)
    assert rows["low"]["size"] == pytest.approx(6.2, abs=0.1)


@pytest.mark.parametrize("seed", range(5))
def test_no_nearby_size_grows_faster(seed: int) -> None:
    returns = np.random.default_rng(seed).normal(0.01, 0.05, 80)
    full = growth_optimal(returns)
    assert full > 0
    best = outcome(returns, full)["final"]
    assert best >= outcome(returns, 0.9 * full)["final"]
    assert best >= outcome(returns, 1.1 * full)["final"]


def test_trades_that_all_lose_give_no_size_and_no_losing_trade_gives_no_limit() -> None:
    lost = bet_size(planted([-0.02, -0.01, -0.03, -0.02]))
    assert {r["name"]: r["size"] for r in lost.data["rows"]}["full"] == 0.0
    won = bet_size(planted([0.02, 0.01, 0.03]))
    assert (
        "No trade lost, so these trades give no limit for the size. That is a sign of too few "
        "trades, not of safety." in str(won)
    )
    assert "rows" not in won.data


def test_a_size_that_loses_the_whole_account_ends_at_nothing() -> None:
    found = outcome(np.array([0.5, -0.6, 0.5]), 2.0)
    assert (found["final"], found["worst_fall_pct"]) == (0.0, 100.0)
    assert found["worst_trade_pct"] == pytest.approx(120.0)


@pytest.mark.parametrize("count", [0, 2])
def test_too_few_trades_are_one_sentence(count: int) -> None:
    run = planted(IN_TURN[:count]) if count else backtest(wide(10), [])
    text = str(bet_size(run))
    assert "\n" not in text and "at least 3 trades" in text
    assert len(read_rows()) == 1


def test_a_range_that_cannot_be_computed_leaves_its_row_out(monkeypatch) -> None:
    from alpha_core import DataError

    def unstable(*_: object, **__: object) -> None:
        raise DataError("BCa adjustment unstable")

    run = planted(IN_TURN)
    monkeypatch.setattr("alpha_terminal.sizing.kelly.block_bootstrap_ci", unstable)
    reading = bet_size(run)
    assert "low" not in {row["name"] for row in reading.data["rows"]}
    assert "The range of the mean trade could not be computed" in str(reading)


def test_a_real_run_uses_the_whole_account_and_pays_its_cost(walk400) -> None:
    script = "trades = [{'entry_i': i, 'exit_i': i + 6} for i in range(20, 380, 12)]"
    reading = bet_size(backtest(walk400, script, pct=0.1))
    rows = {row["name"]: row for row in reading.data["rows"]}
    assert rows["used"]["size"] == pytest.approx(1.0, rel=1e-9)
    text = str(reading)
    assert text.startswith("Run 1: TEST 1d, 2010-01-01 to 2011-02-04, commission 0.1% a side.")
    assert "Some trades overlap" not in text and "This is not a stop size" in text


def test_a_walk_forward_says_whose_trades_these_are(walk400) -> None:
    script = (
        "hold = int(params.get('hold', 5))\n"
        "trades = [{'entry_i': i, 'exit_i': i + hold} for i in range(20, len(df) - hold, 12)]"
    )
    AlphaEngine().walkforward(script, walk400, {"hold": "3,5"}, folds=2, options={})
    text = str(bet_size(1))
    assert "These are the trades of its best settings, chosen on the same bars" in text
    assert "used in this run" in text


def test_trades_that_overlap_are_said(walk400) -> None:
    script = "trades = [{'entry_i': i, 'exit_i': i + 30, 'qty': 100} for i in range(20, 340, 12)]"
    text = str(bet_size(backtest(walk400, script)))
    assert "Some trades overlap. This treats them as one after the other." in text
    assert "not after costs" in text


def test_what_cannot_be_read_is_one_sentence(walk400) -> None:
    assert str(bet_size(1)).startswith("No run is recorded yet")
    with pytest.raises(Exception, match="boom"):
        backtest(walk400, "raise ValueError('boom')")
    assert str(bet_size(1)) == "Run 1 ended with an error, so it has no trades to read."
    planted(IN_TURN)
    record_look(read_rows()[1], "test", {})
    assert str(bet_size(3)) == "Run 3 keeps no trades. Use the number of a backtest."


def test_a_look_adds_one_row_and_no_try_and_leaves_the_run_as_it_was() -> None:
    run = planted(np.random.default_rng(1).normal(0.01, 0.03, 200))
    first = ledger_path().read_text().splitlines()[0]
    text = str(bet_size(run))
    rows = read_rows()
    assert [(r["kind"], r["variants"]) for r in rows[1:]] == [("look", 0)]
    assert (rows[1]["look"], rows[1]["options"]) == ("bet_size", {"run": 1})
    assert ledger_path().read_text().splitlines()[0] == first
    assert len(text) < 2000 and text.endswith(SURVIVORS)
    assert not {word.strip(".,:;()").lower() for word in text.split()} & set(FORBIDDEN_WORDS)
    assert "it adds no try" in text


def test_a_later_trade_moves_nothing_before_it() -> None:
    returns = np.random.default_rng(2).normal(0.01, 0.03, 40)
    planted(returns)
    planted([*returns, -0.3])
    first, second = (bet_size(run).data["returns"] for run in (1, 2))
    assert second[:-1] == pytest.approx(first, abs=1e-15)


def test_trades_the_run_held_with_nothing_are_not_counted(walk400) -> None:
    # The first trade takes the whole account, so the one that starts beside it holds no money.
    alone = "trades = [{'entry_i': i, 'exit_i': i + 6} for i in range(20, 380, 12)]"
    beside = alone + "\ntrades += [{'entry_i': i + 2, 'exit_i': i + 4} for i in range(20, 380, 12)]"
    first, second = bet_size(backtest(walk400, alone)), bet_size(backtest(walk400, beside))
    assert (second.data["trades"], second.data["empty"], first.data["empty"]) == (30, 30, 0)
    assert second.data["rows"] == first.data["rows"]
    assert second.data["low_pct"] == first.data["low_pct"]
    said = "30 more trades started while all the money was in use and held none"
    assert said in str(second) and "held none" not in str(first)
    assert "Some trades overlap" not in str(second)


def in_turn_overlapping(**extra) -> list[dict]:
    exits = [110.0, 95.0, 100.0] * 4
    return [
        {"entry_i": 2 * k, "exit_i": 2 * k + 3, "entry": 100.0, "exit": price} | extra
        for k, price in enumerate(exits)
    ]


def test_break_even_trades_that_overlap_are_counted() -> None:
    # Each holds 1,000 of 100,000, so the account is never fully in use.
    reading = bet_size(backtest(wide(30), in_turn_overlapping(qty=10)))
    assert (reading.data["trades"], reading.data["empty"]) == (12, 0)
    assert reading.data["mean_pct"] == pytest.approx(5 / 3)
    apart = bet_size(planted([0.1, -0.05, 0.0] * 4, qty=10))
    assert reading.data["low_pct"] == pytest.approx(apart.data["low_pct"])
    assert "held none" not in str(reading) and "Some trades overlap" in str(reading)


def test_break_even_trades_on_borrowed_money_are_counted() -> None:
    # Each holds 80% of the start, so two at a time hold more than the account has.
    reading = bet_size(backtest(wide(30), in_turn_overlapping(qty=800)))
    assert (reading.data["trades"], reading.data["empty"]) == (12, 0)


@pytest.mark.parametrize("pct", [0.0, 0.1])
def test_a_trade_beside_two_that_fill_the_account_held_nothing(pct: float) -> None:
    # The second takes what the first and its commission leave, so the third holds no money.
    first = {"entry_i": 2, "exit_i": 20, "exit": 110.0, "qty": 400}
    rest = [(4, 20, 95.0), (6, 8, 103.0), (22, 24, 102.0)]
    trades = [first, *({"entry_i": i, "exit_i": j, "exit": price} for i, j, price in rest)]
    reading = bet_size(backtest(wide(30), trades, pct))
    assert (reading.data["trades"], reading.data["empty"]) == (3, 1)


def test_a_trade_that_ends_flat_on_its_own_is_a_trade() -> None:
    reading = bet_size(planted([0.1, 0.0, -0.05, 0.02]))
    assert (reading.data["trades"], reading.data["empty"]) == (4, 0)


def test_trades_that_share_one_bar_overlap() -> None:
    script = "trades = [{'entry_i': i, 'exit_i': i, 'exit': 90 + i, 'qty': 5} for i in (4, 4, 6)]"
    assert "Some trades overlap" in str(bet_size(backtest(wide(12), script)))
    script = "trades = [{'entry_i': i, 'exit_i': i + 2, 'exit': 90 + i} for i in (2, 4, 6)]"
    assert "Some trades overlap" not in str(bet_size(backtest(wide(12), script)))


def test_the_commission_is_shown_as_it_was_typed() -> None:
    run = backtest(wide(12), "trades = [{'entry_i': i, 'exit_i': i + 1} for i in (2, 4, 6)]", 0.125)
    assert "commission 0.125% a side" in str(bet_size(run))


def test_a_trade_inside_a_long_one_does_not_end_it() -> None:
    spans = ((2, 20), (4, 6), (8, 10))
    trades = [{"entry_i": i, "exit_i": j, "exit": 95.0, "qty": 5} for i, j in spans]
    times = [{"entry_ts": i, "exit_ts": j} for i, j in spans]
    assert _during(times) == [False, True, True]
    assert "Some trades overlap" in str(bet_size(backtest(wide(30), trades)))


def test_a_flat_trade_is_no_losing_trade() -> None:
    assert "No trade lost" in str(bet_size(planted([0.02, 0.0, 0.01])))


def test_what_rounding_leaves_does_not_set_the_size_used() -> None:
    # After a gain of 13% rounding leaves a trace of cash, so the trades beside the open one hold
    # about 0. They outnumber the three real ones.
    script = (
        "trades = [{'entry_i': 2, 'exit_i': 4, 'exit': 100 * 1.13}, "
        "{'entry_i': 4, 'exit_i': 50, 'exit': 95.0}, "
        "{'entry_i': 52, 'exit_i': 54, 'exit': 101.0}] + "
        "[{'entry_i': 4 + k, 'exit_i': 5 + k, 'exit': 101.0} for k in range(1, 40, 3)]"
    )
    reading = bet_size(backtest(wide(60), script))
    assert (reading.data["trades"], reading.data["empty"]) == (3, 13)
    assert reading.data["rows"][0]["size"] == pytest.approx(1.0)


def test_the_worst_fall_is_named_by_how_it_is_measured() -> None:
    frame = wide(8)
    frame.loc[1, "close"] = 80.0
    prices = ((1, 110.0), (3, 90.0), (5, 105.0))
    trades = [{"entry_i": i, "exit_i": i + 1, "exit": price} for i, price in prices]
    reading = bet_size(backtest(frame, trades))
    used = reading.data["rows"][0]
    assert (used["name"], used["worst_fall_pct"]) == ("used", pytest.approx(10.0))
    assert reading.data["day_by_day_fall_pct"] == pytest.approx(20.0)
    assert "worst fall, trade to trade" in str(reading)
    assert "\nDay by day this run fell 20.00% at worst.\n" in str(reading)


@pytest.mark.parametrize("pct", [0.0, 0.1])
def test_an_older_result_without_sizes_counts_the_same_trades(pct: float) -> None:
    first = {"entry_i": 2, "exit_i": 20, "exit": 110.0, "qty": 400}
    rest = [(4, 20, 95.0), (6, 8, 103.0), (22, 24, 102.0), (26, 28, 100.0)]
    trades = [first, *({"entry_i": i, "exit_i": j, "exit": price} for i, j, price in rest)]
    backtest(wide(30), trades, pct)
    result = load_run(1).result
    bare = [{k: v for k, v in t.items() if k != "qty"} for t in result["trades"]]
    held, empty = held_trades({**result, "trades": bare}, pct / 100)
    assert (len(held), empty) == (4, 1)
    assert [t["entry_ts"] for t in held] == [
        t["entry_ts"] for t in held_trades(result, pct / 100)[0]
    ]
