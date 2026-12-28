"""The luck number of a ranking reads the return less all markets, and a test shows two of them.

Every market here is made up, and so is each row of the edge hunt. A rising market lifts every
random ranking, so the noise case also reads the old way and shows that it can see that fault.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.research import panel_stats
from scipy.optimize import brentq

from alpha_validation.dsr import probabilistic_sharpe_ratio

entry = importlib.import_module("alpha_terminal.research.panel_test")
DAYS, STOCKS = 1200, 60
HELD = "trades = [{'entry_i': i, 'exit_i': i + 5} for i in range(1, len(df) - 6, 10)]"
OTHER = "trades = [{'entry_i': i, 'exit_i': i + 3} for i in range(2, len(df) - 6, 9)]"
HUNT_SENTENCE = "The edge hunt also tried"


@pytest.fixture(autouse=True)
def own_state(state: Path) -> None:
    """Each test has an empty ledger."""


def panel_of(moves: np.ndarray) -> SimpleNamespace:
    """A panel whose open of day t+1 is that of day t times 1 + the move of day t+1."""
    index = pd.date_range("2018-01-01", periods=len(moves), freq="D")
    names = [f"M{i:02d}" for i in range(moves.shape[1])]
    opens = pd.DataFrame(100 * np.cumprod(1 + moves, axis=0), index=index, columns=names)
    return SimpleNamespace(
        open=opens, high=opens * 1.01, low=opens * 0.99, close=opens, volume=opens * 0 + 1000
    )


def rising(rng: np.random.Generator) -> np.ndarray:
    common = rng.standard_t(5, (DAYS, 1)) * 0.0085 + 0.0015
    return common + rng.standard_t(5, (DAYS, STOCKS)) * 0.0155


def ranking(values: np.ndarray, panel: SimpleNamespace) -> pd.DataFrame:
    return pd.DataFrame(values, index=panel.close.index, columns=panel.close.columns)


def hunt_row(sharpes: list[float], market: str = "PANEL:etf|1d", **more: object) -> None:
    append_row(
        {
            "kind": "hunt",
            "market": market,
            "symbols": ["QQQ", "SPY"],
            "labels": [],
            "options": {"horizon": 1},
            "variants": len(sharpes),
            "variant_sharpes": sharpes,
            "look_key": "a hunt of its own",
            **more,
        }
    )


def ideas(count: int = 300) -> list[float]:
    return (np.random.default_rng(5).standard_normal(count) * 0.05).tolist()


def bars(step: int = 86400, count: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, count)))
    open_ = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1577836800 + np.arange(count) * step,
            "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close,
            "volume": 1e3,
        }
    )


def test_the_sharpe_of_the_top_third_less_all_markets() -> None:
    table = pd.DataFrame(
        {"top": [0.03, 0.01, 0.02, 0.04], "all": [0.01] * 4, "turnover": [1.0] * 4}
    ).assign(ic=0.0, mid=0.0, bottom=0.0)
    net = panel_stats.with_costs(table, 0.10)
    assert net["spread_net"].tolist() == pytest.approx([0.018, -0.002, 0.008, 0.028])
    found = panel_stats.summarise(net, 25.0)
    assert found["spread_sharpe"] == pytest.approx(1.0070, abs=1e-4)
    assert found["spread_sharpe_year"] == pytest.approx(5.0350, abs=5e-4)
    # The top third's own: mean 2.3% over the same deviation, 1.2910%.
    assert found["period_sharpe"] == pytest.approx(1.7816, abs=1e-4)
    same = panel_stats.summarise(net.assign(spread_net=0.01), 25.0)
    assert (same["spread_sharpe"], same["spread_sharpe_year"]) == (None, 0.0)


def test_random_rankings_of_a_rising_market_are_not_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    panel = panel_of(rising(rng))
    fwd = panel_stats.forward_returns(panel.open, 5)
    judged, own_return = [], []
    for i in range(20):
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / f"empty{i}"))
        factor = ranking(rng.standard_normal((DAYS, STOCKS)), panel)
        readings = entry.panel_test(factor, name="random", horizon=5, panel=panel)["readings"]
        judged.append(readings["alphaDeflatedSharpe"])
        rows = panel_stats.rebalance_rows(factor, 5)
        net = panel_stats.with_costs(panel_stats.period_table(factor, fwd, rows)[0], 0.10)
        own_return.append(probabilistic_sharpe_ratio(net["top_net"].to_numpy()))
    assert max(judged) <= 0.95
    assert sum(value > 0.95 for value in own_return) > 10  # the fault, seen by this same market


def test_a_planted_edge_is_seen_and_the_row_holds_what_is_judged() -> None:
    rng = np.random.default_rng(0)
    moves, values = rising(rng), rng.standard_normal((DAYS, STOCKS))
    for t in range(0, DAYS - 2, 5):  # bought at the open of day t+1, so the move of day t+2 is held
        moves[t + 2, np.argsort(values[t])[-STOCKS // 3 :]] += 0.004
    panel = panel_of(moves)
    readings = entry.panel_test(ranking(values, panel), name="planted", panel=panel)["readings"]
    assert readings["alphaDeflatedSharpe"] > 0.95
    assert (
        "The luck number reads the top third after costs less all markets, not the top third's own "
        "return: a rising market is no skill." in readings["alphaNotes"]
    )
    (row,) = read_rows()
    per_year = math.sqrt(readings["alphaPanelPeriodsPerYear"])
    assert row["variant_sharpes"][0] * per_year == pytest.approx(readings["alphaPanelSpreadSharpe"])
    assert row["readings"]["sharpeRatio"] == readings["alphaPanelSharpe"]
    assert readings["alphaPanelSharpe"] != pytest.approx(readings["alphaPanelSpreadSharpe"])


def test_a_test_shows_its_own_tries_and_all_tries_with_those_of_the_hunt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def second_of_two() -> dict:
        AlphaEngine().run(OTHER, bars(), "SPY", "1d")
        return AlphaEngine().run(HELD, bars(), "SPY", "1d").stats

    alone = second_of_two()
    assert alone["alphaOwnTrialCount"] == alone["alphaTrialCount"] == 2
    assert alone["alphaOwnDeflatedSharpe"] == alone["alphaDeflatedSharpe"]
    assert HUNT_SENTENCE not in alone["alphaNotes"]

    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "hunted"))
    hunt_row(ideas())
    stats = second_of_two()
    assert (stats["alphaOwnTrialCount"], stats["alphaTrialCount"]) == (2, 302)
    own, every = stats["alphaOwnDeflatedSharpe"], stats["alphaDeflatedSharpe"]
    assert own == pytest.approx(alone["alphaDeflatedSharpe"], abs=1e-12)
    assert every < own
    assert stats["alphaExpectedMaxSharpe"] > alone["alphaExpectedMaxSharpe"]
    assert (
        f"Against your own 2 tries the luck number is {own:.2f}. The edge hunt also tried 300 "
        f"ideas on a group that holds SPY; against all 302 it is {every:.2f}."
        in stats["alphaNotes"]
    )
    assert stats["alphaNotes"].count(HUNT_SENTENCE) == 1


@pytest.mark.parametrize(("symbol", "frame", "step"), [("IWM", "1d", 86400), ("SPY", "1h", 3600)])
def test_a_market_the_hunt_did_not_read_has_no_note(symbol: str, frame: str, step: int) -> None:
    hunt_row(ideas())
    stats = AlphaEngine().run(HELD, bars(step), symbol, frame).stats
    assert (stats["alphaOwnTrialCount"], stats["alphaTrialCount"]) == (1, 1)
    assert stats["alphaOwnDeflatedSharpe"] == stats["alphaDeflatedSharpe"]
    assert HUNT_SENTENCE not in stats["alphaNotes"]


def test_the_long_history_is_the_same_market_to_the_hunt() -> None:
    hunt_row(ideas(), symbols=["SPY_LONG"])
    assert AlphaEngine().run(HELD, bars(), "SPY", "1d").stats["alphaTrialCount"] == 301


def test_own_tries_without_a_known_spread_are_named_as_own() -> None:
    append_row({"kind": "setup_lab", "market": "SPY|1d", "variants": 2, "look_key": "a setup"})
    hunt_row(ideas())
    notes = AlphaEngine().run(HELD, bars(), "SPY", "1d").stats["alphaNotes"]
    assert "Your own 3 tries at this market could not be used in the deflated Sharpe" in notes
    assert "The 303 tries" not in notes


def test_the_sharpes_of_the_hunt_are_brought_to_the_length_of_the_ranking() -> None:
    moves = np.random.default_rng(2).standard_normal((800, 30)) * 0.01
    order = np.tile(np.arange(30.0), (800, 1))  # the last ten markets are always the top third

    def lifted(drift: float) -> SimpleNamespace:
        return panel_of(moves + np.where(order >= 20, drift, 0.0))

    def a_year(drift: float) -> float:
        panel = lifted(drift)
        rows = panel_stats.rebalance_rows(ranking(order, panel), 20)
        fwd = panel_stats.forward_returns(panel.open, 20)
        table = panel_stats.period_table(ranking(order, panel), fwd, rows)[0]
        spread = panel_stats.with_costs(table, 0.10)["spread_net"]
        return float(spread.mean() / spread.std(ddof=1)) * math.sqrt(365.25 / 20)

    panel = lifted(brentq(lambda drift: a_year(drift) - 1.0, -0.01, 0.01, xtol=1e-15))
    hunt_row([1.0 / math.sqrt(365.25)] * 50, market="PANEL:stock|1d", symbols=["M00"])
    result = entry.panel_test(ranking(order, panel), name="one unit", horizon=20, panel=panel)
    readings = result["readings"]
    assert readings["alphaPanelSpreadSharpe"] == pytest.approx(1.0, abs=1e-9)
    assert readings["alphaExpectedMaxSharpe"] == pytest.approx(0.0, abs=1e-9)
    assert (readings["alphaOwnTrialCount"], readings["alphaTrialCount"]) == (1, 51)
    assert "Against your own 1 try the luck number is" in result["text"]
    assert "The edge hunt also tried 50 ideas on this group; against all 51" in result["text"]


def test_a_ranking_without_a_reading_still_counts_both_ways() -> None:
    panel = panel_of(np.random.default_rng(3).standard_normal((30, 25)) * 0.01)
    hunt_row(ideas(), market="PANEL:stock|1d")
    nothing = ranking(np.full((30, 25), np.nan), panel)
    readings = entry.panel_test(nothing, name="empty", panel=panel)["readings"]
    assert (readings["alphaOwnTrialCount"], readings["alphaTrialCount"]) == (1, 301)
    assert readings["alphaOwnDeflatedSharpe"] is None and readings["alphaDeflatedSharpe"] is None


def test_a_run_without_a_luck_number_says_so_beside_the_hunt() -> None:
    hunt_row(ideas())
    stats = AlphaEngine().run("trades = []", bars(), "SPY", "1d").stats
    assert stats["alphaOwnDeflatedSharpe"] is None and stats["alphaDeflatedSharpe"] is None
    assert (
        "Against your own 1 try the luck number is not defined. The edge hunt also tried 300 ideas "
        "on a group that holds SPY; against all 301 it is not defined." in stats["alphaNotes"]
    )
