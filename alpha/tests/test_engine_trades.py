"""Our engine's own accounting of trades: same-bar trades, zero trades, fills and leverage.

Each case runs the engine through its public `run` (and their `walkforward` through ours) on a
small frame whose numbers can be worked by hand, so the expected values come from the plain
formula written in the test and not from the engine's own arithmetic. These cases pass
`commission_pct: 0`, so the default cost does not move their values (costs: test_engine_costs.py).
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest
from alpha_terminal.engine.runner import AlphaEngine

NO_COST = {"commission_pct": 0}
CAPITAL = 100_000.0


def f10(**bar_changes: dict) -> pd.DataFrame:
    """10 daily bars from 2020-01-01: open 100+i, low/high 2 either side, close open+1."""
    open_ = [100.0 + i for i in range(10)]
    frame = pd.DataFrame(
        {
            "ts": [1577836800 + i * 86400 for i in range(10)],
            "open": open_,
            "high": [o + 2 for o in open_],
            "low": [o - 2 for o in open_],
            "close": [o + 1 for o in open_],
            "volume": [1000.0] * 10,
        }
    )
    for bar, changes in bar_changes.items():
        for column, value in changes.items():
            frame.loc[int(bar.removeprefix("bar")), column] = value
    return frame


def run(trades: list[dict], frame: pd.DataFrame | None = None, options: dict | None = None):
    script = f"trades = {trades!r}"
    return AlphaEngine().run(
        script,
        f10() if frame is None else frame,
        "T",
        "1d",
        NO_COST if options is None else options,
    )


def test_a_same_bar_trade_books_its_real_result() -> None:
    result = run([{"entry_i": 2, "exit_i": 2, "exit": 103.0}])
    qty = 100000 / 102  # the whole account at the bar's open of 102
    trade = result.trades[0]
    assert trade.qty == pytest.approx(qty, rel=1e-12)
    assert trade.pnl == pytest.approx((103 - 102) * qty, rel=1e-12)
    assert result.final_equity == pytest.approx(100980.39215686274, rel=1e-12)
    assert result.equity_curve[1][1] == CAPITAL
    assert result.equity_curve[2][1] == pytest.approx(100980.39215686274, rel=1e-12)
    assert result.stats["alphaSameBarTrades"] == 1
    assert result.stats["winningTrades"] == 1


def test_a_trade_after_a_same_bar_trade_is_sized_from_its_result() -> None:
    result = run([{"entry_i": 2, "exit_i": 2, "exit": 103.0}, {"entry_i": 4, "exit_i": 6}])
    second = result.trades[1]
    assert second.qty == pytest.approx(100980.39215686274 / 104, rel=1e-12)
    assert second.pnl == pytest.approx(2 * second.qty, rel=1e-12)
    assert result.final_equity == pytest.approx(102922.32277526395, rel=1e-12)


def test_a_trade_of_zero_profit_is_flat_and_not_a_loss() -> None:
    result = run([{"entry_i": 2, "exit_i": 4, "entry": 103.0, "exit": 103.0}])
    stats = result.stats
    assert result.trades[0].pnl == 0.0
    assert stats["losingTrades"] == 0
    assert stats["alphaFlatTrades"] == 1
    assert stats["winRate"] == 0.0
    assert stats["maxConsecLosses"] == 0
    assert stats["profitFactor"] == 0.0


def test_a_flat_trade_ends_both_streaks() -> None:
    trades = [
        {"entry_i": 2, "exit_i": 3, "entry": 102.0, "exit": 104.0, "qty": 10},
        {"entry_i": 3, "exit_i": 4, "entry": 103.0, "exit": 103.0, "qty": 10},
        {"entry_i": 4, "exit_i": 5, "entry": 105.0, "exit": 104.0, "qty": 10},
        {"entry_i": 5, "exit_i": 6, "entry": 106.0, "exit": 105.0, "qty": 10},
    ]
    stats = run(trades).stats
    assert stats["winningTrades"] == 1
    assert stats["losingTrades"] == 2
    assert stats["alphaFlatTrades"] == 1
    assert stats["maxConsecWins"] == 1
    assert stats["maxConsecLosses"] == 2
    assert stats["grossLoss"] == -20.0
    assert stats["avgLoss"] == -10.0
    assert stats["largestLoss"] == -10.0


def test_a_fill_below_its_bar_is_booked_as_given_and_flagged() -> None:
    result = run([{"entry_i": 2, "exit_i": 5, "entry": 50.0}])
    trade = result.trades[0]
    qty = 100000 / 50
    assert trade.entry_price == 50.0
    assert trade.pnl == pytest.approx((105 - 50) * qty, rel=1e-12)
    assert result.stats["alphaFillsOutsideBar"] == 1
    assert (
        "1 fill(s) lie outside their bar's low to high, the first at 50.0 on bar 2 "
        "(2020-01-03 00:00 UTC), outside 100.0 to 104.0. Such fills could not have happened, "
        "so this run's numbers are not reliable."
    ) in result.stats["alphaNotes"]


def test_an_exit_fill_above_its_bar_is_flagged() -> None:
    result = run([{"entry_i": 2, "exit_i": 5, "exit": 200.0}])
    assert result.stats["alphaFillsOutsideBar"] == 1
    assert "at 200.0 on bar 5" in result.stats["alphaNotes"]
    assert "outside 103.0 to 107.0" in result.stats["alphaNotes"]


def test_a_fill_at_the_high_is_inside_the_bar() -> None:
    result = run([{"entry_i": 2, "exit_i": 5, "entry": 104.0}])
    assert result.stats["alphaFillsOutsideBar"] == 0
    assert "lie outside" not in result.stats["alphaNotes"]


def test_a_position_above_equity_is_flagged_and_still_run() -> None:
    result = run([{"entry_i": 2, "exit_i": 5, "qty": 5000}])
    assert result.stats["alphaGrossLeverageMax"] == pytest.approx(
        5000 * 103 / (100000 + (103 - 102) * 5000), rel=1e-12
    )
    assert result.stats["alphaLeverageFlag"] == 1
    assert "4.90 times equity on 2020-01-03" in result.stats["alphaNotes"]


def test_the_full_account_is_not_leveraged_and_an_all_winner_run_has_a_capped_factor() -> None:
    result = run([{"entry_i": 2, "exit_i": 5}])
    stats = result.stats
    assert stats["alphaGrossLeverageMax"] == pytest.approx(1.0, rel=1e-12)
    assert stats["alphaLeverageFlag"] == 0
    assert stats["profitFactor"] == 999.0
    assert isinstance(stats["profitFactor"], float)
    assert stats["alphaProfitFactorCapped"] == 1
    assert "No losing trade" in stats["alphaNotes"]


def test_an_all_winner_run_is_valid_json() -> None:
    result = run([{"entry_i": 2, "exit_i": 5}])
    json.dumps(result.to_json(), allow_nan=False)
    assert isinstance(result.stats["profitFactor"], float)


def test_a_run_without_trades_has_no_leverage() -> None:
    stats = run([]).stats
    assert stats["alphaGrossLeverageMax"] == 0.0
    assert stats["alphaLeverageFlag"] == 0
    assert stats["alphaProfitFactorCapped"] == 0


def test_walk_forward_through_our_engine_gives_finite_train_metrics() -> None:
    script = 'k = int(params.get("k", 2))\ntrades = [{"entry_i": 0, "exit_i": k}]'
    answer = AlphaEngine().walkforward(
        script, f10(), {"k": "1,2"}, folds=1, train=0.6, metric="profitFactor", options=NO_COST
    )
    assert answer["folds"]
    for fold in answer["folds"]:
        assert isinstance(fold["trainMetric"], int | float)
        assert math.isfinite(fold["trainMetric"])


def test_a_bar_whose_open_is_outside_its_range_says_to_check_the_data() -> None:
    result = run([{"entry_i": 3, "exit_i": 5}], f10(bar3={"open": 120.0}))
    assert result.stats["alphaFillsOutsideBar"] == 1
    assert "check the data." in result.stats["alphaNotes"]


def test_the_equity_curve_up_to_a_bar_does_not_move_when_later_bars_change() -> None:
    # A same-bar trade, a trade open across the cut and a trade entered after it: the account's
    # sizing and equity up to bar `cut` may use only what was known by the close of bar `cut`.
    trades = [
        {"entry_i": 2, "exit_i": 2, "exit": 103.0},
        {"entry_i": 3, "exit_i": 4},
        {"entry_i": 4, "exit_i": 7},
        {"entry_i": 8, "exit_i": 8},
    ]
    cut = 5
    later = {
        f"bar{i}": {"open": 300.0 + i, "high": 400.0, "low": 200.0, "close": 250.0 + i}
        for i in range(cut + 1, 10)
    }
    before = run(trades)
    after = run(trades, f10(**later))
    assert after.equity_curve[: cut + 1] == before.equity_curve[: cut + 1]
    assert after.equity_curve[cut + 1 :] != before.equity_curve[cut + 1 :]
    # the three trades entered by the cut keep their size and entry price
    for kept, changed in zip(before.trades[:3], after.trades[:3], strict=True):
        assert changed.qty == kept.qty
        assert changed.entry_price == kept.entry_price
