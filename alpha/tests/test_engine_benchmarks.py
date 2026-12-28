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
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient

HOLD_KEYS = {"alphaHoldReturnPerYearPct", "alphaHoldSharpe", "alphaHoldMaxDrawdownPct"}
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
    ends = starts + np.maximum(holding, 1)
    assert (starts[:, 0] >= 0).all()
    assert (starts[:, 1:] >= ends[:, :-1]).all()
    assert (starts + holding <= 13).all()
    # 14 bars, 11 occupied or needed: 3 spare over 6 gaps is C(8, 3) = 56 placements, all drawn.
    seen = Counter(map(tuple, starts.tolist()))
    assert len(seen) == 56


def test_a_last_same_bar_trade_may_sit_on_the_last_bar() -> None:
    starts = benchmarks.placements(np.array([0]), 3, 200, np.random.default_rng(1))
    assert set(starts.ravel().tolist()) == {0, 1, 2}


def test_two_calls_give_equal_figures() -> None:
    df = walk()
    first, second = (compared(df, [(5, 9), (30, 31)], 0.001) for _ in range(2))
    # The second call also says that the same test was made before.
    notes, repeated = second["alphaNotes"].split("; The same script, settings and market ")
    assert repeated.startswith("were tested before: run 1 on ")
    assert {**second, "alphaNotes": notes} == first


def test_the_note_says_the_comparison_in_plain_words() -> None:
    stats = compared(walk(), [(5, 9), (30, 31)], 0.001)
    assert (
        "Random dates: the same trades placed on random dates made "
        f"{stats['alphaRandomReturnPerYearPct']:.1f}% a year (middle), from "
        f"{stats['alphaRandomLowPct']:.1f}% to {stats['alphaRandomHighPct']:.1f}%; the strategy "
        f"beat {stats['alphaRandomBeatPct']:.0f}% of them. Holding the market made "
        f"{stats['alphaHoldReturnPerYearPct']:.1f}% a year."
    ) in stats["alphaNotes"]


@pytest.mark.parametrize(
    ("spans", "why"),
    [
        ([], "Random dates: not computed, because there are no trades."),
        ([(1, 8), (4, 9)], "Random dates: not computed, because some trades overlap."),
        ([(2, 2), (2, 6)], "Random dates: not computed, because some trades overlap."),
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
