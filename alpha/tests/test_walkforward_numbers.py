"""The numbers of a walk-forward belong together, on the answer, in the ledger row and on the page.

The expected numbers come from plain runs of one variant alone, cut and joined here by the folds
of the answer, so the walk-forward does not grade itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.can_it_see import can_it_see
from alpha_terminal.engine import checks
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.page import idea_document

PER_YEAR = 365.25  # daily bars with no gaps
NO_COST = {"commission_pct": 0}
HINDSIGHT = "best variant over all bars, chosen with hindsight"
CROSS = (
    "# run: TEST 1d\n"
    'fast = df.close.rolling(int(params["fast"])).mean()\n'
    'slow = df.close.rolling(int(params["slow"])).mean()\n'
    "trades = []; e = None\n"
    "for i in range(60, len(df) - 1):\n"
    "    if e is None and fast[i] > slow[i]: e = i + 1\n"
    "    elif e is not None and fast[i] < slow[i]:\n"
    '        trades.append({"entry_i": e, "exit_i": i + 1}); e = None\n'
)
GRID = {"fast": "2,3,5,8,10,15", "slow": "20,25,30,40,50,60"}


@pytest.fixture(autouse=True)
def _own_state(state: Path) -> None:
    """Every case writes ledger rows, so each has its own state folder."""


def walk(seed: int, n: int = 500) -> pd.DataFrame:
    """Daily bars of a random walk; each open is the close before, so there is no gap at night."""
    path = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n + 1)))
    open_, close = path[:-1], path[1:]
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(n) * 86400,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": 1e3,
        }
    )


def returns_alone(frame: pd.DataFrame, params: dict) -> np.ndarray:
    curve = AlphaEngine().run(CROSS, frame, "", "", {"params": params, **NO_COST}).equity_curve
    equity = np.array([e for _, e in curve])
    return np.diff(equity) / equity[:-1]


def texts(row: dict) -> list[str]:
    return [b["text"] for b in idea_document("idea", [row]) if "text" in b]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_printed_range_is_that_of_the_joined_test_returns(seed: int) -> None:
    frame = walk(seed)
    got = AlphaEngine().walkforward(CROSS, frame, GRID, folds=4, options=NO_COST)
    (row,) = read_rows()
    assert got["alphaVariants"] == 36
    joined = np.concatenate(
        [
            returns_alone(frame, f["bestParams"])[f["testStart"] - 1 : f["testEnd"]]
            for f in got["folds"]
        ]
    )
    low, high = checks.sharpe_interval(joined, PER_YEAR)  # type: ignore[misc]
    assert (got["alphaSharpeLow"], got["alphaSharpeHigh"]) == pytest.approx((low, high), rel=1e-9)
    shown = texts(row)
    line = (
        f"Sharpe range: {low:.2f} to {high:.2f} a year. This is a 95% range, made by drawing "
        "the days of this test again many times, in blocks."
    )
    assert shown[shown.index(line) - 1].startswith(
        f"Out-of-sample Sharpe {got['alphaOosSharpe']:.2f} a year"
    )
    assert ("Cannot be told apart from no edge." in shown) == (low <= 0 <= high)


def test_a_look_at_the_best_settings_reads_the_range_of_their_own_returns() -> None:
    frame = walk(2)
    got = AlphaEngine().walkforward(CROSS, frame, GRID, folds=4, options=NO_COST)
    best = max(got["alpha"]["variants"], key=lambda v: v["perBarSharpe"])
    low, high = checks.sharpe_interval(  # type: ignore[misc]
        returns_alone(frame, best["params"]), PER_YEAR
    )
    assert (low, high) != pytest.approx((got["alphaSharpeLow"], got["alphaSharpeHigh"]))
    text = str(can_it_see(1))
    assert f"Sharpe {best['sharpe']:.2f} a year." in text
    assert f"Its 95% range: {low:.2f} to {high:.2f}." in text


def test_the_cost_total_is_that_of_the_best_variant(f10) -> None:
    script = (
        'if params["k"] == 1:\n'
        '    trades = [{"entry_i": 0, "exit_i": 9, "dir": "short"}]\n'
        "else:\n"
        '    trades = [{"entry_i": 0, "exit_i": 4}, {"entry_i": 5, "exit_i": 9}]'
    )
    engine = AlphaEngine()
    got = engine.walkforward(script, f10(), {"k": "1,2"}, folds=2, train=0.6)
    (row,) = read_rows()
    first, second = (
        engine.run(script, f10(), "", "", {"params": {"k": k}}).stats["alphaCostTotal"]
        for k in (1, 2)
    )
    assert got["alphaBestParams"] == "k=2"
    assert second > first > 0
    assert row["costs"]["total"] == got["alphaCostTotal"] == pytest.approx(second, rel=1e-12)
    assert (row["costs"]["pct"], row["costs"]["from"]) == (0.1, "default")


def test_a_folds_test_profit_is_that_of_fresh_money_on_the_same_bars() -> None:
    held = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "exit": df.close.iloc[-1]}]'
    frame, engine = walk(5, 100), AlphaEngine()
    got = engine.walkforward(held, frame, {"k": "1"}, folds=4, train=0.5, options=NO_COST)
    assert [(f["testStart"], f["testEnd"]) for f in got["folds"]] == [
        (52, 63),
        (64, 75),
        (76, 87),
        (88, 99),
    ]
    for fold in got["folds"]:
        for side, shown in (("train", "trainNetProfit"), ("test", "oosNetProfit")):
            part = frame.iloc[fold[f"{side}Start"] : fold[f"{side}End"] + 1]
            fresh = engine.run(held, part.reset_index(drop=True), "", "", NO_COST)
            assert fold[shown] == pytest.approx(fresh.net_profit, rel=1e-9)
    assert got["totalOosNetProfit"] == pytest.approx(sum(f["oosNetProfit"] for f in got["folds"]))


def test_a_slice_that_starts_with_no_money_left_has_no_profit(f10) -> None:
    ruined = 'trades = [{"entry_i": 0, "exit_i": 9, "dir": "short", "qty": 20000}]'
    got = AlphaEngine().walkforward(ruined, f10(), {"k": "1"}, folds=2, train=0.6, options=NO_COST)
    # 20,000 units short from 100: the equity is 0 on bar 4 and below 0 after it.
    first, last = got["folds"]
    assert (first["trainStart"], first["testStart"], last["trainStart"]) == (3, 6, 5)
    assert first["trainNetProfit"] == pytest.approx(100000.0 * (-20000.0 / 40000.0 - 1))
    assert first["oosNetProfit"] == last["trainNetProfit"] == last["oosNetProfit"] == 0.0


def test_the_page_names_the_series_of_a_walk_forwards_other_numbers() -> None:
    AlphaEngine().walkforward(CROSS, walk(2), GRID, folds=4)
    (row,) = read_rows()
    shown = texts(row)
    (deflated,) = [t for t in shown if t.startswith("Deflated Sharpe")]
    assert ": the chance the best variant's Sharpe over all bars beats the best of 36 " in deflated
    assert f"Equity line after costs ({HINDSIGHT}), from 100,000 at the start:" in shown
    assert f"Checks ({HINDSIGHT})" in shown
    assert "Checks" not in shown


def test_the_page_of_a_plain_run_keeps_its_words() -> None:
    AlphaEngine().run(CROSS, walk(2), "TEST", "1d", {"params": {"fast": 5, "slow": 20}})
    (row,) = read_rows()
    shown = texts(row)
    assert any(": the chance this Sharpe beats the best of " in t for t in shown)
    assert "Equity line after costs, from 100,000 at the start:" in shown
    assert "Checks" in shown
    assert not [t for t in shown if "hindsight" in t]
