"""Holding the market and the same trades on random dates, beside every plain backtest.

Seams: the functions of `engine.benchmarks` with hand-made bars, the engine's `run`, and the built
app's backtest route. The golden figures were read from the engine before the comparison existed.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import benchmarks
from alpha_terminal.engine.accounting import account
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import annual_return
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient

HOLD_KEYS = {"alphaHoldReturnPerYearPct", "alphaHoldSharpe", "alphaHoldMaxDrawdownPct"}
PARTS = [
    f"{part}{name}"
    for name in ("ReturnPerYearPct", "Sharpe", "MaxDrawdownPct")
    for part in ("Earlier", "Recent")
]
RANDOM_KEYS = {
    "alphaRandomDraws",
    "alphaRandomReturnPerYearPct",
    "alphaRandomLowPct",
    "alphaRandomHighPct",
    "alphaRandomBeatPct",
}
EVERY_20_BARS = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(10, 390, 20)]'
GOLDEN = {
    "grossProfit": 6364.063493172708,
    "grossLoss": -21994.99722076539,
    "totalTrades": 19,
    "winningTrades": 7,
    "losingTrades": 12,
    "winRate": 36.84210526315789,
    "profitFactor": 0.28934140928940066,
    "maxDrawdown": 16579.373942441845,
    "maxDrawdownPct": 16.482899371763843,
    "sharpeRatio": -1.6976391273436577,
    "avgTrade": -822.6807225048778,
    "avgWin": 909.1519275961011,
    "avgLoss": -1832.9164350637823,
    "largestWin": 2357.59169628494,
    "largestLoss": -3412.6640385200703,
    "maxConsecWins": 3,
    "maxConsecLosses": 4,
    "var95": 0.00844376681757364,
    "var99": 0.017003656302996658,
    "cvar95": 0.014696765375701623,
    "cvar99": 0.023580969010927783,
    "sortino": -1.2439736641710468,
    "calmar": -0.8721699413004572,
    "annualizedReturn": -14.375889377532614,
    "annualizedVol": 8.927909198078137,
    "exposurePct": 24,
    "avgBarsHeld": 5.0,
}
GOLDEN_HOLD = (65322.83228082174, 30424091.728948105)  # the end, and the sum of the account


def bars(opens: np.ndarray, closes: np.ndarray, step: float = 86400.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": (1262304000 + np.arange(len(opens)) * step).astype("int64"),
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": 1e3,
        }
    )


def walk(seed: int = 11, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    path = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n + 1)))
    return bars(path[:-1], path[1:])


def booked(df: pd.DataFrame, raw: list[dict], cost: float = 0.0):
    """Trades normalized and booked as the engine does it, and their account."""
    with call("run"):
        trades = AlphaEngine()._normalize(raw, df)
    return trades, account(trades, df, 100_000.0, cost)


def compared(df: pd.DataFrame, spans: list[tuple[int, int]], cost: float = 0.0):
    out = AlphaEngine().run(
        f"trades = [{{'entry_i': a, 'exit_i': b}} for a, b in {spans}]",
        df,
        "T",
        "1d",
        {"commission_pct": cost * 100},
    )
    return {k: v for k, v in out.stats.items() if k != "alphaRunId"}


def test_the_comparison_leaves_the_strategys_own_figures_alone(walk400: pd.DataFrame) -> None:
    stats = AlphaEngine().run(EVERY_20_BARS, walk400, "T", "1d", {"extended_stats": True}).stats
    own = {k: v for k, v in stats.items() if not k.startswith("alpha")}
    own |= own.pop("extended")
    assert own == pytest.approx(GOLDEN, rel=1e-12)


def test_a_script_that_holds_has_the_parts_of_holding(walk400: pd.DataFrame) -> None:
    script = (
        """trades = [{"entry_i": 0, "exit_i": len(df) - 1, "exit": float(df["close"].iloc[-1])}]"""
    )
    stats = AlphaEngine().run(script, walk400, "T", "1d").stats
    own = [stats[f"alpha{part}"] for part in PARTS]
    assert all(own)
    assert [stats[f"alphaHold{part}"] for part in PARTS] == pytest.approx(own, rel=1e-12)
    assert stats["alphaNotes"].count("Split reading") == 1


def test_later_bars_do_not_move_the_parts_of_holding(walk400: pd.DataFrame) -> None:
    ends = {"to": f"{pd.Timestamp(walk400['ts'].iloc[299], unit='s'):%Y-%m-%d}"}
    changed = walk400.copy()
    changed.loc[300:, ["open", "high", "low", "close"]] *= 3
    script = 'trades = [{"entry_i": 10, "exit_i": 200}]'
    first, *others = (
        AlphaEngine().run(script, bars, "T", "1d", ends).stats
        for bars in (walk400.iloc[:300], walk400, changed)
    )
    keys = [f"alpha{whose}{part}" for whose in ("", "Hold") for part in PARTS]
    for other in others:
        assert other["alphaBarCount"] == 300
        assert [other[key] for key in keys] == [first[key] for key in keys]


def test_one_bar_has_no_parts_of_holding(walk400: pd.DataFrame) -> None:
    stats = AlphaEngine().run("trades = []", walk400.iloc[:1], "T", "1d").stats
    assert not [key for key in stats if key.startswith(("alphaHoldEarlier", "alphaHoldRecent"))]


def test_flat_prices_with_no_cost_give_zero_everywhere() -> None:
    flat = np.full(100, 100.0)
    stats = compared(bars(flat, flat), [(1, 5), (10, 10), (20, 30)])
    assert [stats[k] for k in sorted(HOLD_KEYS)] == [0.0, 0.0, 0.0]
    assert stats["alphaRandomDraws"] == 1000
    for key in ("ReturnPerYearPct", "LowPct", "HighPct", "BeatPct"):
        assert stats[f"alphaRandom{key}"] == 0.0


def test_holding_a_doubling_year_pays_the_engines_own_commission() -> None:
    step = 365.25 * 86400 / 4
    price = np.array([100.0, 120.0, 150.0, 170.0, 200.0])
    held = benchmarks.hold(bars(price, price, step), 100_000.0, 0.001)
    # The engine sizes the whole account at the price and charges each side's fee on top.
    assert held.final_equity / 100_000.0 - 1 == pytest.approx(2 * (1 - 0.001) - 0.001 - 1, abs=1e-9)


def paying(closes: list[float], dividend: list[float], opens: list[float] | None = None):
    df = bars(np.array(opens or closes), np.array(closes))
    return df.assign(dividend=dividend)


@pytest.mark.parametrize(
    ("dividend", "end"),
    [
        ([0.0, 0.0, 10.0, 0.0], 1_100.0),  # 10 shares become 11
        ([0.0, 0.0, 10.0, 10.0], 1_210.0),  # and 12.1; kept as cash it would be 1,200
        ([10.0, 0.0, 0.0, 0.0], 1_000.0),  # it belongs to those who held before
    ],
)
def test_holding_puts_each_dividend_back_into_the_fund(dividend: list[float], end: float) -> None:
    held = benchmarks.hold(paying([100.0] * 4, dividend), 1_000.0, 0.0)
    assert held.final_equity == pytest.approx(end, rel=1e-12)


def test_the_shares_bought_with_a_dividend_fall_with_the_fund() -> None:
    df = paying([100.0, 100.0, 50.0, 50.0], [0.0, 10.0, 0.0, 0.0])
    held = benchmarks.hold(df, 1_000.0, 0.0)
    assert held.final_equity == pytest.approx(550.0)  # kept as cash: 600, and a fall of 45.5%
    fall = benchmarks.curve_figures(held.equity_curve, 1_000.0, held.final_equity)[2]
    assert fall == pytest.approx(50.0)


def test_a_dividend_buys_at_the_open_and_pays_commission_only_when_sold() -> None:
    df = paying([100.0, 100.0, 60.0], [0.0, 0.0, 10.0], opens=[100.0, 100.0, 50.0])
    # 10 shares become 12 at the open of 50. Bought for 1,000 and sold for 720, at 1% a side.
    held = benchmarks.hold(df, 1_000.0, 0.01)
    assert held.final_equity == pytest.approx(720 - 10 - 7.2)


def test_a_cash_rate_adds_nothing_to_holding_that_puts_its_dividends_back() -> None:
    df = paying([100.0] * 4, [0.0, 0.0, 10.0, 0.0])
    assert benchmarks.hold(df.assign(cash_rate=5.0), 1_000.0, 0.0) == benchmarks.hold(
        df, 1_000.0, 0.0
    )


def test_a_later_dividend_moves_no_earlier_day_of_holding() -> None:
    first, second = (
        benchmarks.hold(paying([100.0] * 4, [0.0, 10.0, 0.0, late]), 1_000.0, 0.0)
        for late in (0.0, 30.0)
    )
    assert first.equity_curve[:3] == second.equity_curve[:3]
    assert first.final_equity < second.final_equity


def test_holding_without_dividends_is_the_same_to_the_last_digit(walk400: pd.DataFrame) -> None:
    held = benchmarks.hold(walk400, 100_000.0, 0.001)
    # Read from the engine before holding put its dividends back.
    assert (held.final_equity, sum(e for _, e in held.equity_curve)) == GOLDEN_HOLD


def test_the_best_20_days_beat_the_random_dates_and_random_days_do_not() -> None:
    df = walk()
    moves = df["open"].to_numpy()[1:] / df["open"].to_numpy()[:-1]
    best = np.sort(np.argsort(moves)[-20:])
    lucky = compared(df, [(int(i), int(i) + 1) for i in best])
    assert lucky["alphaRandomBeatPct"] >= 99
    chosen = np.sort(np.random.default_rng(3).choice(len(moves), 20, replace=False))
    ordinary = compared(df, [(int(i), int(i) + 1) for i in chosen])
    assert 1 < ordinary["alphaRandomBeatPct"] < 99
    assert ordinary["alphaRandomLowPct"] < ordinary["alphaRandomReturnPerYearPct"]
    assert ordinary["alphaRandomReturnPerYearPct"] < ordinary["alphaRandomHighPct"]


def test_every_placement_keeps_the_lengths_apart_and_inside_the_bars() -> None:
    holding = np.array([3, 0, 5, 1, 0])
    starts = benchmarks.placements(holding, 14, 2000, np.random.default_rng(1))
    assert starts.shape == (2000, 5)
    order = np.argsort(starts, axis=1)
    first = np.take_along_axis(starts, order, axis=1)
    ends = first + np.maximum(holding, 1)[order]
    assert (first[:, 0] >= 0).all()
    assert (first[:, 1:] >= ends[:, :-1]).all()
    # Bar 13 stays free in every draw: a chain that stands last must leave at an open.
    assert (ends <= 13).all()
    assert len(set(map(tuple, order.tolist()))) > 1


def test_every_order_with_every_share_of_the_free_bars_has_the_same_chance() -> None:
    starts = benchmarks.placements(np.array([2, 1]), 5, 3000, np.random.default_rng(1))
    # 1 free bar in 3 gaps, for each of the 2 orders.
    seen = Counter(map(tuple, starts.tolist()))
    assert set(seen) == {(0, 2), (0, 3), (1, 3), (1, 0), (2, 0), (2, 1)}
    assert all(400 <= count <= 600 for count in seen.values())


def test_trades_that_fill_all_bars_are_compared_in_their_other_order() -> None:
    price = np.array([100.0, 110.0, 121.0, 110.0, 100.0])
    raw = [{"entry_i": 0, "exit_i": 2}, {"entry_i": 2, "exit_i": 4, "dir": "short"}]
    found, said = beside(bars(price, price), raw)
    # Short first keeps 0.79 of the account, and the long trade then 100/121 of that.
    assert found["alphaRandomLowPct"] == pytest.approx(annual_return(1.0, 0.652893, 5, 365.25))
    assert found["alphaRandomHighPct"] == pytest.approx(annual_return(1.0, 1.42, 5, 365.25))
    assert 45 <= found["alphaRandomBeatPct"] <= 55
    assert "not computed" not in said


def test_orders_that_make_the_same_return_beat_nothing() -> None:
    # Equal lengths fill all bars, so each order is the same set of trades: rounding is no edge.
    spans = [{"entry_i": i, "exit_i": i + 10} for i in range(0, 490, 10)]
    found, _ = beside(walk(n=491), spans, 0.001)
    assert found["alphaRandomLowPct"] == pytest.approx(found["alphaRandomHighPct"])
    assert found["alphaRandomBeatPct"] == 0.0


def test_a_chain_that_stands_last_has_an_open_to_leave_at() -> None:
    # Together the two fill the 9 bars, and the held one cannot stand on the last.
    raw = [{"entry_i": 0, "exit_i": 8, "qty": 100}, {"entry_i": 8, "exit_i": 8, "qty": 100}]
    price = 100.0 + np.arange(9)
    found, said = beside(bars(price, price), raw)
    assert said == "Random dates: not computed, because the trades fill all the bars."
    assert not RANDOM_KEYS & set(found)


def turning(df: pd.DataFrame, above: str, below: str) -> list[dict]:
    """Always in the market: `above` its 20-day average one direction, below it the other."""
    close = df["close"]
    over = (close > close.rolling(20).mean()).to_numpy()[19:-2]
    turns = np.r_[0, np.flatnonzero(over[1:] != over[:-1]) + 1]
    entries = turns + 20  # the close of bar t is traded at the open of bar t + 1
    return [
        {"entry_i": int(a), "exit_i": int(b), "dir": above if over[turn] else below}
        for turn, a, b in zip(turns, entries, np.r_[entries[1:], len(df) - 1], strict=True)
    ]


@pytest.mark.parametrize("sides", [("long", "short"), ("short", "long")])
def test_a_rule_without_an_edge_beats_about_half_of_the_random_dates(sides) -> None:
    beaten = []
    for seed in range(40):
        df = walk(seed, 900)
        beaten.append(beside(df, turning(df, *sides), 0.001)[0]["alphaRandomBeatPct"])
    assert 30 < np.mean(beaten) < 70


def test_a_planted_trend_is_seen_and_so_is_its_opposite() -> None:
    drift = np.where(np.arange(901) // 60 % 2 == 0, 0.004, -0.004)
    path = 100 * np.exp(np.cumsum(drift + np.random.default_rng(1).normal(0, 0.013, 901)))
    df = bars(path[:-1], path[1:])
    right, _ = beside(df, turning(df, "long", "short"), 0.001)
    wrong, _ = beside(df, turning(df, "short", "long"), 0.001)
    assert right["alphaRandomBeatPct"] > 95
    assert wrong["alphaRandomBeatPct"] < 5


def test_later_bars_do_not_move_the_random_dates(walk400: pd.DataFrame) -> None:
    ends = {"to": f"{pd.Timestamp(walk400['ts'].iloc[299], unit='s'):%Y-%m-%d}"}
    changed = walk400.copy()
    changed.loc[300:, ["open", "high", "low", "close"]] *= 3
    script = f"trades = {turning(walk400.iloc[:300], 'long', 'short')}"
    first, *others = (
        AlphaEngine().run(script, df, "T", "1d", ends).stats
        for df in (walk400.iloc[:300], walk400, changed)
    )
    for other in others:
        assert {k: other[k] for k in RANDOM_KEYS} == {k: first[k] for k in RANDOM_KEYS}


def test_a_last_same_bar_trade_may_sit_on_the_last_bar() -> None:
    starts = benchmarks.placements(np.array([0]), 3, 200, np.random.default_rng(1))
    assert set(starts.ravel().tolist()) == {0, 1, 2}


def test_two_calls_give_equal_figures() -> None:
    df = walk()
    first, second = (compared(df, [(5, 9), (30, 31)], 0.001) for _ in range(2))
    # The second call also says that the same test was made before.
    notes, repeated = second["alphaNotes"].split("; The same script, settings and market ")
    assert repeated.startswith("were tested before: run 1 on ")
    assert second.pop("alphaRepeatOfRun") == 1
    assert {**second, "alphaNotes": notes} == first


def test_the_note_says_the_comparison_in_plain_words() -> None:
    stats = compared(walk(), [(5, 9), (30, 31)], 0.001)
    assert (
        "Random dates: the same trades in a random order on random dates made "
        f"{stats['alphaRandomReturnPerYearPct']:.1f}% a year (middle), from "
        f"{stats['alphaRandomLowPct']:.1f}% to {stats['alphaRandomHighPct']:.1f}%; the strategy "
        f"beat {stats['alphaRandomBeatPct']:.0f}% of them. Holding the market made "
        f"{stats['alphaHoldReturnPerYearPct']:.1f}% a year: "
        f"{stats['alphaHoldEarlierReturnPerYearPct']:.1f}% in the earlier part and "
        f"{stats['alphaHoldRecentReturnPerYearPct']:.1f}% in the recent part."
    ) in stats["alphaNotes"]


@pytest.mark.parametrize(
    ("spans", "why"),
    [
        ([], "Random dates: not computed, because there are no trades."),
        ([(0, 499)], "Random dates: not computed, because the trades fill all the bars."),
    ],
)
def test_when_random_dates_cannot_be_done_the_result_says_why(spans, why) -> None:
    stats = compared(walk(), spans)
    assert why in stats["alphaNotes"]
    assert not RANDOM_KEYS & set(stats)
    assert set(stats) >= HOLD_KEYS


def test_trades_that_do_not_fit_are_said_not_placed() -> None:
    with pytest.raises(benchmarks.NoPlacement, match="do not fit"):
        benchmarks.placements(np.array([5, 5]), 10, 10, np.random.default_rng(1))


def test_the_sizes_are_shares_of_the_account_at_each_entry() -> None:
    df = walk()
    raw = [{"entry_i": 1, "exit_i": 4, "qty": 100.0}, {"entry_i": 9, "exit_i": 12}]
    trades, _ = booked(df, raw, 0.001)
    first = 100.0 * trades[0].entry_price / 100_000.0
    assert benchmarks.shares(trades, 100_000.0) == pytest.approx([first, 1.0])


def beside(df: pd.DataFrame, raw: list[dict], cost: float = 0.0) -> tuple[dict, str]:
    """The comparison of these trades, drawn from one fixed seed text."""
    trades, acct = booked(df, raw, cost)
    found, said = benchmarks.compare(trades, df, acct, 100_000.0, cost, "seed")
    return found, " ".join(said)


@pytest.mark.parametrize("cost", [0.0, 0.001])
def test_trades_that_held_no_money_are_left_out(cost: float) -> None:
    df = walk(n=1300)
    every_10 = [{"entry_i": i, "exit_i": i + 25} for i in range(20, 1270, 10)]
    found, said = beside(df, every_10, cost)
    # The whole account is in the trade of bar 20 up to bar 45, so the next one with money is at 50.
    alone, said_alone = beside(df, every_10[::3], cost)
    assert len(every_10) == 125
    assert "83 trades held no money and are left out here." in said
    assert "held no money" not in said_alone
    assert {k: found[k] for k in RANDOM_KEYS} == pytest.approx({k: alone[k] for k in RANDOM_KEYS})


def test_one_trade_without_money_is_said_in_the_singular() -> None:
    _, said = beside(walk(), [{"entry_i": 2, "exit_i": 9}, {"entry_i": 4, "exit_i": 6}])
    assert "1 trade held no money and is left out here." in said


def test_no_trade_with_money_has_no_random_dates() -> None:
    found, said = beside(walk(), [{"entry_i": 2, "exit_i": 9, "qty": 0}])
    assert said == "Random dates: not computed, because no trade held money."
    assert not RANDOM_KEYS & set(found)


def test_trades_that_overlap_move_as_one_block() -> None:
    price = 100.0 + np.arange(9)
    raw = [{"entry_i": 1, "exit_i": 5, "qty": 100}, {"entry_i": 3, "exit_i": 8, "qty": 100}]
    found, said = beside(bars(price, price), raw)
    per_year = 365.25
    # A earns 400 and B 500. The block of 7 bars can start at bar 0 or at bar 1, its own place.
    own = annual_return(1.0, 1.009, 9, per_year)
    first = annual_return(1.0, 1 + 0.101 * 4 / 100 + 0.103 * 5 / 102, 9, per_year)
    assert found["alphaReturnPerYearPct"] == pytest.approx(own)
    assert found["alphaRandomLowPct"] == pytest.approx(own)
    assert found["alphaRandomHighPct"] == pytest.approx(first)
    assert found["alphaRandomBeatPct"] == 0.0
    assert "not computed" not in said


def test_a_block_that_fills_all_bars_has_no_figure() -> None:
    price = 100.0 + np.arange(9)
    raw = [{"entry_i": 0, "exit_i": 5, "qty": 100}, {"entry_i": 3, "exit_i": 8, "qty": 100}]
    found, said = beside(bars(price, price), raw)
    assert said == "Random dates: not computed, because the trades fill all the bars."
    assert not RANDOM_KEYS & set(found)


def test_a_trade_that_enters_on_the_bar_of_a_same_bar_trade_overlaps_it() -> None:
    price = 100.0 + np.arange(9)
    raw = [{"entry_i": 0, "exit_i": 0, "qty": 100}, {"entry_i": 0, "exit_i": 8, "qty": 100}]
    found, said = beside(bars(price, price), raw)
    assert said == "Random dates: not computed, because the trades fill all the bars."
    assert not RANDOM_KEYS & set(found)


def test_a_trade_inside_one_bar_leaves_at_the_price_it_was_booked_at() -> None:
    rising = bars(np.full(20, 100.0), np.full(20, 110.0))
    flat, _ = beside(rising, [{"entry_i": 5, "exit_i": 5}])
    assert flat["alphaReturnPerYearPct"] == flat["alphaRandomHighPct"] == 0.0
    assert flat["alphaRandomBeatPct"] == 0.0
    gained, _ = beside(rising, [{"entry_i": 5, "exit_i": 5, "exit": 110}])
    up = annual_return(1.0, 1.1, 20, 365.25)
    for key in ("alphaReturnPerYearPct", "alphaRandomLowPct", "alphaDatesReturnPerYearPct"):
        assert gained[key] == pytest.approx(up)


@pytest.mark.parametrize("seed", range(20))
def test_the_strategy_beats_the_draws_below_its_own_return(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[float] = []

    def kept(*args) -> float:
        drawn.append(annual_return(*args))
        return drawn[-1]

    monkeypatch.setattr(benchmarks, "annual_return", kept)
    rng = np.random.default_rng(seed)
    entries = np.sort(rng.integers(0, 280, 25))
    raw = [
        {"entry_i": int(i), "exit_i": int(i + rng.integers(0, 15)), "qty": 50 + 10 * k}
        | ({"dir": "short"} if k % 3 == 0 else {})
        for k, i in enumerate(entries)
    ]
    found, _ = beside(walk(seed, 300), raw, 0.0005)
    assert len(drawn) == 1000
    below = (np.array(drawn) < found["alphaReturnPerYearPct"]).mean() * 100
    assert found["alphaRandomBeatPct"] == pytest.approx(below)
    assert "alphaDatesReturnPerYearPct" not in found


def test_prices_of_the_scripts_own_are_named() -> None:
    df = walk()
    spans = [{"entry_i": i, "exit_i": i + 3} for i in range(5, 480, 9)]
    at_highs = [{**t, "exit": float(df["high"].iloc[t["exit_i"]])} for t in spans]
    at_opens, plain_words = beside(df, spans, 0.001)
    found, said = beside(df, at_highs, 0.001)
    booked_at_highs = booked(df, at_highs, 0.001)[1]
    own = annual_return(100_000.0, booked_at_highs.final_equity, len(df), 365.25)
    assert found["alphaReturnPerYearPct"] == pytest.approx(own)
    dates = found["alphaDatesReturnPerYearPct"]
    assert dates == pytest.approx(at_opens["alphaReturnPerYearPct"])
    assert dates < own - 5
    for key in RANDOM_KEYS:
        assert found[key] == pytest.approx(at_opens[key])
    assert (
        f"%. Its own dates with the same fills made {dates:.1f}% a year and beat "
        f"{found['alphaRandomBeatPct']:.0f}% of them; the run also has prices of its own. Holding"
    ) in said
    assert "the strategy beat" not in said
    assert "alphaDatesReturnPerYearPct" not in at_opens
    assert "own" not in plain_words


def test_an_entry_price_of_the_scripts_own_is_named() -> None:
    df = walk()
    spans = [{"entry_i": i, "exit_i": i + 3} for i in range(5, 480, 9)]
    at_lows = [{**t, "entry": float(df["low"].iloc[t["entry_i"]])} for t in spans]
    at_opens, _ = beside(df, spans)
    found, said = beside(df, at_lows)
    dates = found["alphaDatesReturnPerYearPct"]
    assert dates == pytest.approx(at_opens["alphaReturnPerYearPct"])
    assert dates < found["alphaReturnPerYearPct"]
    assert "the run also has prices of its own" in said


def test_ten_years_and_500_trades_take_at_most_2_seconds() -> None:
    df = walk(n=3653)
    trades, acct = booked(df, [{"entry_i": i, "exit_i": i + 3} for i in range(0, 3500, 7)], 0.001)
    assert len(trades) == 500
    started = time.perf_counter()
    found, _ = benchmarks.compare(trades, df, acct, 100_000.0, 0.001, "seed")
    assert time.perf_counter() - started < 2.0
    assert set(found) >= HOLD_KEYS | RANDOM_KEYS


class Bars:
    name = "lse"

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        return self.frame


def test_one_backtest_answer_holds_every_new_key_and_writes_one_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, walk400: pd.DataFrame
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    app = build_app()
    app.state.registry.register(Bars(walk400))
    client = TestClient(app, base_url="http://127.0.0.1")
    body = {
        "provider": "lse",
        "engine": "python",
        "symbol": "AAA",
        "timeframe": "1d",
        "limit": 0,
        "script": EVERY_20_BARS,
        "options": {},
    }
    stats = client.post("/api/backtest", json=body).json()["stats"]
    assert HOLD_KEYS | RANDOM_KEYS | {"alphaReturnPerYearPct"} <= set(stats)
    # These bars carry no dividends and no cash rate.
    assert not {"alphaDividends", "alphaCashInterest"} & set(stats)
    [row] = read_rows()
    assert row["readings"]["alphaRandomDraws"] == 1000
