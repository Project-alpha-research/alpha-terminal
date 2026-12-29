"""The flat cost every run pays unless the caller says otherwise, and the one detail line.

The expected cost is written out in each test from the plain formula (a percentage of the traded
value, on each side), so it does not repeat the engine's code.
"""

from __future__ import annotations

import pytest
from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.runner import PythonRunner
from test_engine_differential import DIFF_SCRIPT, daily_3y, same

ONE = 'trades = [{"entry_i": 2, "exit_i": 5, "qty": 100}]'
T2 = 'trades = [{"entry_i": 2, "exit_i": 5, "qty": 100}, {"entry_i": 6, "exit_i": 8, "qty": 100}]'
WALK = 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k, "qty": 100}]'
FREE = (105 - 102) * 100
LINE = (
    "ALPHA's engine, version {v}; bars 2020-01-01 00:00 to 2020-01-10 00:00 (10); "
    "costs {c} a side, {s}"
)


@pytest.fixture
def one(f10):
    def go(options: dict):
        return AlphaEngine().run(ONE, f10(), "T", "1d", options)

    return go


def test_a_run_with_no_option_pays_the_default_on_each_side(one) -> None:
    result = one({})
    fee = (102 * 100 + 105 * 100) * 0.10 / 100
    stats = result.stats
    assert result.trades[0].pnl == pytest.approx(FREE - fee, rel=1e-12)
    assert stats["alphaCostTotal"] == pytest.approx(fee, rel=1e-12)
    assert stats["alphaCostPct"] == 0.1
    assert stats["alphaCostFrom"] == "default"
    assert stats["alphaCostsOn"] == 1
    assert "the default" in stats["alphaNotes"]
    assert "Ask for another cost to change it." in stats["alphaNotes"]


def test_a_value_the_caller_sends_is_used_as_given(one) -> None:
    result = one({"commission_pct": 0.25})
    assert result.trades[0].pnl == pytest.approx(FREE - (102 * 100 + 105 * 100) * 0.25 / 100)
    assert result.stats["alphaCostFrom"] == "caller"
    assert "0.25% of traded value a side, as sent" in result.stats["alphaNotes"]


def test_an_explicit_zero_is_allowed_and_says_it_is_not_after_costs(one) -> None:
    result = one({"commission_pct": 0})
    assert result.trades[0].pnl == pytest.approx(FREE, rel=1e-12)
    assert result.stats["alphaCostsOn"] == 0
    assert result.stats["alphaCostTotal"] == 0.0
    assert "not after costs" in result.stats["alphaNotes"]


def test_with_no_cost_their_engine_and_ours_give_the_same_numbers() -> None:
    options = {"commission_pct": 0, "from": "2020-01-01", "to": "2022-12-31"}
    theirs = PythonRunner().run(DIFF_SCRIPT, daily_3y(), "T", "1d", options=options)
    ours = AlphaEngine().run(DIFF_SCRIPT, daily_3y(), "T", "1d", options=options)
    same({k: ours.stats[k] for k in theirs.stats}, theirs.stats, "stats")
    same(ours.final_equity, theirs.final_equity, "final_equity")
    same(ours.equity_curve, theirs.equity_curve, "equity_curve")


def test_monte_carlo_and_walk_forward_report_the_default_at_their_top_level(f10) -> None:
    engine = AlphaEngine()
    mc = engine.montecarlo(T2, f10(), runs=20, seed=1)
    wf = engine.walkforward(WALK, f10(), {"k": "1,2"}, folds=1, train=0.6)
    for answer in (mc, wf):
        assert answer["alphaCostPct"] == 0.1
        assert answer["alphaCostFrom"] == "default"
        assert answer["alphaCostsOn"] == 1
        assert answer["alphaCostTotal"] > 0


@pytest.mark.parametrize("bad", [-1, "abc", float("nan"), float("inf")])
def test_a_value_that_is_not_a_percentage_gives_the_default_and_says_so(one, bad) -> None:
    stats = one({"commission_pct": bad}).stats
    assert stats["alphaCostPct"] == 0.1
    assert stats["alphaCostFrom"] == "default"
    assert (
        f"The option commission_pct was {bad!r}, not a percentage of 0 or more"
        in (stats["alphaNotes"])
    )


def test_the_default_is_a_tenth_of_a_percent() -> None:
    assert DEFAULT_COMMISSION_PCT == 0.1


def test_every_result_carries_one_detail_line(one, f10) -> None:
    v = ENGINE_VERSION
    assert one({}).stats["alphaDetail"] == LINE.format(v=v, c="0.10%", s="the default")
    assert (
        one({"commission_pct": 0.25}).stats["alphaDetail"].endswith("costs 0.25% a side, as sent")
    )
    zero = one({"commission_pct": 0}).stats
    assert zero["alphaDetail"].endswith("costs 0% a side, as sent")
    assert "not after costs" in zero["alphaNotes"]
    engine = AlphaEngine()
    line = LINE.format(v=v, c="0.10%", s="the default")
    assert engine.montecarlo(T2, f10(), runs=20, seed=1)["alphaDetail"] == line
    wf = engine.walkforward(WALK, f10(), {"k": "1,2"}, folds=1, train=0.6)
    assert wf["alphaDetail"] == line
