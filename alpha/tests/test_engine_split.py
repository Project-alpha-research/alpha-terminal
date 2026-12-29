"""The split reading: how a run did in its earlier part beside its most recent part.

Expected values are plain formulas written here, not the carried metrics the engine calls, so a
slip in the engine's use of those functions shows up. The reading carries no threshold and no
verdict, so these cases check numbers, dates, the notes' words and the per-call state.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import alpha_terminal.engine
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import state
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.split import SPLIT_KEYS, split_reading
from lse_terminal.backtest.contract import BacktestError, Trade

BASE = 1577836800  # 2020-01-01 UTC
DAY = 86400
YEAR = 31_557_600  # seconds in 365.25 days
U = [100.0, 102.0, 101.0, 103.0, 104.0, 106.0, 105.0, 107.0, 107.0, 110.0]
S = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
S3 = (
    'trades = [{"entry_i": 0, "exit_i": 50}, {"entry_i": 60, "exit_i": 120}, '
    '{"entry_i": 130, "exit_i": 299}]'
)


def curve(equity, days=None, shift=0):
    days = range(len(equity)) if days is None else days
    return [[BASE + (d + shift) * DAY, e] for d, e in zip(days, equity, strict=True)]


def trades_on(days, shift=0):
    return [Trade(BASE, BASE + (d + shift) * DAY, "long", 1.0, 1.0, 1.0, 0.0, 0.0, 1) for d in days]


def sharpe(e, ppy=365.25):
    e = np.asarray(e, dtype=float)
    r = e[1:] / e[:-1] - 1
    return r.mean() / r.std(ddof=1) * math.sqrt(ppy)


def per_year(e, ppy=365.25):
    return ((e[-1] / e[0]) ** (ppy / (len(e) - 1)) - 1) * 100


def fall(e):
    e = np.asarray(e, dtype=float)
    return (1 - e / np.maximum.accumulate(e)).max() * 100


def day_of(i):
    return datetime.fromtimestamp(BASE + i * DAY, UTC).strftime("%Y-%m-%d")


def bars(n, first=BASE):
    open_ = 100.0 + np.arange(n)
    return pd.DataFrame(
        {
            "ts": first + np.arange(n) * DAY,
            "open": open_,
            "high": open_ + 2,
            "low": open_ - 2,
            "close": open_ + 1,
            "volume": 1000.0,
        }
    )


def approx(x):
    return pytest.approx(x, rel=1e-12)


def test_the_parts_of_a_small_run_join_and_carry_the_plain_figures() -> None:
    got, _ = split_reading(curve(U), trades_on([2, 5, 6, 9]))
    assert got["alphaSplitDate"] == "2020-01-07"
    assert (got["alphaEarlierBars"], got["alphaRecentBars"]) == (5, 4)
    assert (got["alphaEarlierTrades"], got["alphaRecentTrades"]) == (2, 2)
    assert got["alphaEarlierMaxDrawdownPct"] == approx(100 * (1 - 101 / 102))
    assert got["alphaRecentMaxDrawdownPct"] == approx(100 * (1 - 105 / 106))
    assert got["alphaEarlierReturnPerYearPct"] == approx((1.06 ** (365.25 / 5) - 1) * 100)
    assert got["alphaRecentReturnPerYearPct"] == approx(((110 / 106) ** (365.25 / 4) - 1) * 100)
    assert got["alphaEarlierSharpe"] == approx(sharpe(U[:6]))
    assert got["alphaRecentSharpe"] == approx(sharpe(U[5:]))


def test_the_notes_state_the_reading_without_a_verdict() -> None:
    _, notes = split_reading(curve(U), trades_on([2, 5, 6, 9]))
    assert notes[0].startswith(
        "Split reading, earlier part (2020-01-01 to 2020-01-07) beside recent part "
        "(2020-01-07 to 2020-01-10"
    )
    assert "trades 2 beside 2" in notes[0]
    assert "worst fall 1.0% beside 0.9%" in notes[0]
    assert notes[1] == "The earlier part has 5 bars and 2 trades, so its numbers say little."
    assert notes[2] == "The recent part has 4 bars and 2 trades, so its numbers say little."
    for word in ("better", "worse", "pass", "fail"):
        assert not any(word in n for n in notes)


def test_the_split_moves_with_the_window() -> None:
    now, _ = split_reading(curve(U), trades_on([2, 5, 6, 9]))
    later, _ = split_reading(curve(U, shift=1096), trades_on([2, 5, 6, 9], shift=1096))
    assert later.pop("alphaSplitDate") == "2023-01-07"
    now.pop("alphaSplitDate")
    assert later == now


def test_the_cut_is_a_third_of_the_time_so_a_shorter_run_cuts_later() -> None:
    e = 100 * np.exp(np.cumsum(np.random.default_rng(5).normal(0.001, 0.01, 300)))
    assert split_reading(curve(e), [])[0]["alphaSplitDate"] == day_of(200)
    cut = [[t, v] for t, v in curve(e)[150:]]
    assert split_reading(cut, [])[0]["alphaSplitDate"] == day_of(250)


def test_flat_equity_is_shown_as_zero_with_one_plain_sentence() -> None:
    got, notes = split_reading(curve([100.0] * 10), [])
    for side in ("Earlier", "Recent"):
        assert got[f"alpha{side}Sharpe"] == 0.0
        assert got[f"alpha{side}ReturnPerYearPct"] == 0.0
        assert got[f"alpha{side}MaxDrawdownPct"] == 0.0
    assert (got["alphaEarlierBars"], got["alphaRecentBars"]) == (5, 4)
    text = " ".join(notes)
    assert "Some split figures are not defined" in text and "0 trades" in text


def test_equity_at_zero_blanks_that_part_only() -> None:
    e = [100.0, 80.0, 0.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0]
    got, notes = split_reading(curve(e), [])
    for key in ("ReturnPerYearPct", "Sharpe", "MaxDrawdownPct"):
        assert got[f"alphaEarlier{key}"] == 0.0
    assert got["alphaEarlierBars"] == 5
    recent = e[5:]
    assert got["alphaRecentSharpe"] == approx(sharpe(recent))
    assert got["alphaRecentReturnPerYearPct"] == approx(per_year(recent))
    assert got["alphaRecentMaxDrawdownPct"] == approx(fall(recent))
    assert "are not defined" in " ".join(notes)


def test_two_bars_leave_the_earlier_part_empty() -> None:
    got, notes = split_reading(curve([100.0, 101.0]), [])
    assert got["alphaSplitDate"] == "2020-01-02"
    assert got["alphaEarlierBars"] == 0 and got["alphaRecentBars"] == 1
    for key in ("ReturnPerYearPct", "Sharpe", "MaxDrawdownPct"):
        assert got[f"alphaEarlier{key}"] == 0.0
    assert got["alphaRecentReturnPerYearPct"] == approx((1.01**365.25 - 1) * 100)
    assert got["alphaRecentSharpe"] == 0.0
    assert "The earlier part has 0 bars" in " ".join(notes)


@pytest.mark.parametrize(
    "points",
    [[[BASE, 100.0]], [], [[BASE, 100.0], [BASE, 101.0]]],
    ids=["one", "none", "same-time"],
)
def test_a_run_that_cannot_be_split_says_so(points) -> None:
    got, notes = split_reading(points, [])
    assert tuple(got) == SPLIT_KEYS
    assert got["alphaSplitDate"] == ""
    assert all(v == 0 for k, v in got.items() if k != "alphaSplitDate")
    assert notes == ["Split reading not computed: it needs at least 2 bars with time between them."]


def test_a_gap_moves_the_cut_by_time_not_by_bar_count() -> None:
    days = [0, 1, 2, 3, 4, 5, 6, 7, 8, 30]
    got, notes = split_reading(curve(U, days), [])
    assert got["alphaSplitDate"] == "2020-01-31"
    assert (got["alphaEarlierBars"], got["alphaRecentBars"]) == (8, 1)
    assert got["alphaEarlierSharpe"] == approx(sharpe(U[:9]))  # 8 steps in 8 days
    # One step of 22 days.
    assert got["alphaRecentReturnPerYearPct"] == approx(((110 / 107) ** (365.25 / 22) - 1) * 100)
    assert got["alphaRecentSharpe"] == 0.0
    assert "are not defined" in " ".join(notes)


def growing_with_more_bars_later() -> list[list[float]]:
    """Each part makes 1.331 in 1.5 years: the earlier one in 3 steps, the recent one in 11."""
    years = [0, 0.5, 1, 1.5, *(2 + np.arange(11) / 10)]
    equity = [100.0, 110.0, 120.0, *np.linspace(133.1, 177.1561, 12)]
    return [[BASE + year * YEAR, e] for year, e in zip(years, equity, strict=True)]


def test_each_part_is_measured_on_its_own_time() -> None:
    points = growing_with_more_bars_later()
    got, _ = split_reading(points, [])
    assert (got["alphaEarlierBars"], got["alphaRecentBars"]) == (3, 11)
    assert got["alphaEarlierReturnPerYearPct"] == approx(21.0)
    assert got["alphaRecentReturnPerYearPct"] == approx(21.0)
    equity = [e for _, e in points]
    assert got["alphaEarlierSharpe"] == approx(sharpe(equity[:4], 2))
    assert got["alphaRecentSharpe"] == approx(sharpe(equity[3:], 11 / 1.5))


def test_a_part_may_have_less_than_one_bar_a_year() -> None:
    got, _ = split_reading([[BASE, 100.0], [BASE + 3 * YEAR, 133.1]], [])
    assert got["alphaRecentReturnPerYearPct"] == approx(10.0)


def test_a_growth_too_large_for_a_number_is_not_defined() -> None:
    got, notes = split_reading([[BASE, 1.0], [BASE + 60, 2.0]], [])
    assert got["alphaRecentReturnPerYearPct"] == 0.0
    assert "are not defined" in " ".join(notes)


def test_a_run_reads_the_split_of_its_own_equity() -> None:
    result = AlphaEngine().run(S, bars(300), "T", "1d")
    stats, equity = result.stats, [p[1] for p in result.equity_curve]
    assert stats["alphaSplitDate"] == "2020-07-19"
    assert (stats["alphaEarlierBars"], stats["alphaRecentBars"]) == (199, 100)
    assert (stats["alphaEarlierTrades"], stats["alphaRecentTrades"]) == (0, 1)
    assert stats["alphaRecentSharpe"] == approx(sharpe(equity[199:]))
    assert stats["alphaRecentReturnPerYearPct"] == approx(per_year(equity[199:]))
    assert stats["alphaNotes"].count("Split reading,") == 1


def test_a_window_option_moves_the_split() -> None:
    stats = AlphaEngine().run(S, bars(300), "T", "1d", options={"from": "2020-03-01"}).stats
    assert stats["alphaSplitDate"] == "2020-08-08"
    assert (stats["alphaEarlierBars"], stats["alphaRecentBars"]) == (159, 80)


def test_all_the_data_is_used_and_no_option_changes_that() -> None:
    data = bars(600, first=1654041600)
    plain = AlphaEngine().run(S, data, "T", "1d").stats
    assert plain["alphaBarCount"] == 600
    assert plain["alphaBarsTo"] == "2024-01-21 00:00"
    assert not any("Reserved" in key for key in plain)
    other = AlphaEngine().run(S, data, "T", "1d", options={"reserved": "include"}).stats
    # Each call has its own ledger number, and the second says that the test was made before; every
    # other reading must be the same.
    notes, repeated = other["alphaNotes"].split("; The same script, settings and market ")
    assert repeated.startswith("were tested before: run 1 on ")
    assert other.pop("alphaRepeatOfRun") == 1
    assert {**other, "alphaNotes": notes, "alphaRunId": 0} == {**plain, "alphaRunId": 0}


def test_monte_carlo_reports_the_split_of_its_base_run() -> None:
    got = AlphaEngine().montecarlo(S3, bars(300), runs=20, seed=1)
    assert got["alphaSplitDate"] == "2020-07-19"
    assert (got["alphaEarlierTrades"], got["alphaRecentTrades"]) == (2, 1)
    assert got["alphaBarCount"] == 300
    assert got["alphaEngineVersion"] == alpha_terminal.engine.ENGINE_VERSION


def test_walk_forward_reports_its_bars_and_no_split() -> None:
    script = 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
    got = AlphaEngine().walkforward(script, bars(300), {"k": "5,10"}, folds=1, train=0.6)
    assert got["alphaBarCount"] == 300
    assert got["alphaBarsFrom"] == "2020-01-01 00:00"
    assert not set(SPLIT_KEYS) & set(got)


def test_a_run_without_trades_still_returns_a_result_that_says_so() -> None:
    result = AlphaEngine().run("trades = []", bars(300), "T", "1d")
    assert (result.stats["alphaEarlierTrades"], result.stats["alphaRecentTrades"]) == (0, 0)
    assert "0 trades" in result.stats["alphaNotes"]
    json.dumps(result.to_json(), allow_nan=False)


def test_an_empty_window_keeps_their_sentence() -> None:
    options = {"from": "2019-01-01", "to": "2019-12-31"}
    with pytest.raises(BacktestError) as error:
        AlphaEngine().run(S, bars(300), "T", "1d", options=options)
    assert str(error.value) == "the from/to window leaves no candles"


def test_eight_threads_do_not_share_state() -> None:
    engine = AlphaEngine()
    before = dict(vars(engine))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: engine.run(S, bars(300), "T", "1d").stats, range(8)))
    # Each call has its own ledger number, and a call that starts after another one was recorded
    # names that earlier run; every other reading must be the same.
    same = []
    for r in results:
        notes, said, repeated = r["alphaNotes"].partition(
            "; The same script, settings and market were tested before: run "
        )
        assert not said or 1 <= int(repeated.split(" on ")[0]) < r["alphaRunId"]
        named = r.pop("alphaRepeatOfRun", None)
        assert named == (int(repeated.split(" on ")[0]) if said else None)
        assert repeated.count(";") == 0  # it is one sentence, and the last one
        same.append({**r, "alphaNotes": notes, "alphaRunId": 0})
    assert all(r == same[0] for r in same)
    assert sorted(r["alphaRunId"] for r in results) == list(range(1, 9))
    assert vars(engine) == before


def test_no_call_state_is_left_behind() -> None:
    engine, data = AlphaEngine(), bars(300)
    engine.run(S, data, "T", "1d")
    assert state._CALL.get() is None
    engine.montecarlo(S3, data, runs=20, seed=1)
    assert state._CALL.get() is None
    engine.walkforward(S.replace("len(df) - 1", "5"), data, {"k": "5"}, folds=1, train=0.6)
    assert state._CALL.get() is None
    with pytest.raises(BacktestError):
        engine.run(S, data, "T", "1d", options={"from": "2019-01-01", "to": "2019-12-31"})
    assert state._CALL.get() is None
    with pytest.raises(BacktestError):
        engine.run("trades = [1/0]", data, "T", "1d")
    assert state._CALL.get() is None


def test_the_split_keys_are_exactly_eleven_plain_scalars() -> None:
    engine, data = AlphaEngine(), bars(300)
    assert len(SPLIT_KEYS) == 11
    for shown in (engine.run(S, data, "T", "1d").stats, engine.montecarlo(S3, data, runs=20)):
        assert [k for k in shown if k in SPLIT_KEYS] == [k for k in SPLIT_KEYS if k in shown]
        assert set(SPLIT_KEYS) <= set(shown)
        for key in SPLIT_KEYS:
            value = shown[key]
            assert isinstance(value, str | int | float) and not isinstance(value, bool), key
            assert not isinstance(value, float) or math.isfinite(value), key


def test_a_nested_call_shares_the_state_of_the_outside_call() -> None:
    with state.call("montecarlo") as outer:
        assert outer.depth == 0
        with state.call("run") as inner:
            assert inner is outer and inner.depth == 1
            state.note("once")
            state.note("once")
        assert outer.depth == 0
    assert outer.notes == ["once"]
    with pytest.raises(RuntimeError):
        state.current()
