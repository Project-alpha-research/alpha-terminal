"""One rule says when returns vary, so a series has a Sharpe everywhere or nowhere.

The series is an account that grows by 0.1% a bar: its returns are equal but for rounding, so their
deviation is above 0 and means nothing.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import versions
from alpha_terminal.engine import checks
from alpha_terminal.engine.paired import sharpe_difference
from alpha_terminal.engine.run_store import result_payload
from alpha_terminal.engine.split import UNDEFINED, split_reading
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import SHARPE_FLAT, honest_stats
from alpha_terminal.engine.walkforward import Variant, returns_of, walk_forward
from alpha_terminal.follow_rival import _sharpe as rival_sharpe
from alpha_terminal.luck.figures import year_figures
from alpha_terminal.reports.numbers import lo_sharpe
from alpha_terminal.research import pair_trade, panel_stats
from alpha_terminal.research.pair_book import PairBook, Prices

from alpha_core import DataError

EQUITY = 100.0 * 1.001 ** np.arange(100)
DUST = returns_of(EQUITY)
TS = np.arange(100) * 86400


def test_the_series_varies_by_rounding_only() -> None:
    assert np.ptp(DUST) > 0
    assert 0 < np.std(DUST, ddof=1) < 1e-12


def test_a_backtest_has_no_sharpe() -> None:
    curve = np.column_stack([TS, EQUITY]).tolist()
    with call("look") as state:
        stats = honest_stats([], curve, 100.0, float(EQUITY[-1]), 0, False)
    assert stats["sharpeRatio"] == 0.0
    assert state.per_bar_sharpe is None
    assert SHARPE_FLAT in state.notes


def test_the_split_reading_has_none_in_either_part() -> None:
    figures, sentences = split_reading(np.column_stack([TS, EQUITY]).tolist(), [])
    assert (figures["alphaEarlierSharpe"], figures["alphaRecentSharpe"]) == (0.0, 0.0)
    assert UNDEFINED in sentences


def test_a_walk_forward_variant_has_zero() -> None:
    variant = Variant({}, EQUITY, DUST, [], 0.0, "")
    found = walk_forward([variant], [(0, 49, 50, 99)], 252.0)
    assert found["folds"][0]["trainMetric"] == 0.0
    assert found["alphaOosSharpe"] == 0.0


def test_the_checks_have_no_sharpe_and_no_range() -> None:
    with pytest.raises(DataError, match="do not vary"):
        checks.moments(DUST)
    assert checks.sharpe_interval(DUST, 252.0) is None


def test_a_panel_has_no_sharpe() -> None:
    table = pd.DataFrame({"top": DUST, "all": 0.0, "ic": 0.0, "mid": 0.0, "bottom": 0.0})
    costed = panel_stats.with_costs(table.assign(turnover=0.0, n=20), 0.10)
    found = panel_stats.summarise(costed, 252.0)
    assert (found["period_sharpe"], found["spread_sharpe"]) == (None, None)
    assert found["sharpe"] == 0.0


def test_the_later_readings_have_none_either() -> None:
    assert year_figures(DUST, 252.0)[1] is None
    assert lo_sharpe(DUST, 252.0) is None
    assert rival_sharpe(DUST, 252.0) == "not defined"
    moving = pd.Series(np.tile([0.01, -0.01, 0.02], 33))
    assert sharpe_difference(moving, pd.Series(DUST), 252.0, "seed") is None


def test_a_pair_has_none_for_the_page_and_the_ledger() -> None:
    prices = Prices(EQUITY, EQUITY, EQUITY, EQUITY, day=np.arange(100))
    book = PairBook(trades=[], levels=[], starts=[], equity=EQUITY / 100.0, farthest=0.0)
    found = pair_trade._figures(book, prices, TS, 100.0)
    assert (found["sharpe"], found["per_bar"]) == (None, None)


def test_the_average_of_all_versions_has_none() -> None:
    run = SimpleNamespace(bars=pd.DataFrame({"ts": TS}), capital=100.0)
    assert versions._average(run, EQUITY).sharpe is None


@pytest.mark.parametrize("equity", [[100.0, 110.0, -5.0, 3.0], [100.0, 110.0, 0.0]])
def test_the_stored_returns_end_where_the_readings_end(equity: list[float]) -> None:
    curve = [[k * 86400.0, value] for k, value in enumerate(equity)]
    with call("look") as state:
        honest_stats([], curve, 100.0, equity[-1], 0, False)
    kept = result_payload([t for t, _ in curve], equity, [], 100.0, 365.25)
    assert kept["returns"] == state.returns.tolist()
    assert len(kept["returns"]) == 2
    assert "Equity reached zero or below on 1970-01-03." in " ".join(state.notes)
