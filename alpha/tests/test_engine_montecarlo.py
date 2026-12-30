"""Monte Carlo of percent returns in blocks, and the permutation test that asks about an edge.

Expected values are written from the plain formula (a constant return compounds to
`capital * (1 + r) ** n`), never from the code under test. The planted series are fixed by seed;
the p-values measured on them when these tests were written are in the comments below.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.engine.montecarlo as montecarlo
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import runner
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.montecarlo import bootstrap_paths, mean_block
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient
from lse_terminal.backtest.contract import BacktestError

pytestmark = pytest.mark.usefixtures("state")

S = "trades = []"
MOMENTUM = """c = df.close.to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(1, len(c) - 2) if c[i] > c[i - 1]]"""
FREE = {"commission_pct": 0}
PAGE_KEYS = ("type", "runs", "seed", "tradesPerPath", "baseNetProfit") + (
    "finalEquity",
    "maxDrawdownPct",
    "probLoss",
    "riskOfRuin",
)
PERCENTILES = ("p5", "p25", "p50", "p75", "p95", "mean")


def series(memory: float, seed: int, n: int = 600) -> pd.DataFrame:
    """Daily bars from 2010 whose close-to-close returns are AR(1) with the given memory."""
    e = np.random.default_rng(seed).normal(0, 0.01, n)
    r = e.copy()
    for t in range(1, n):
        r[t] = memory * r[t - 1] + e[t]
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(n) * 86400,
            "open": open_,
            "high": np.maximum(open_, close) * 1.003,
            "low": np.minimum(open_, close) * 0.997,
            "close": close,
            "volume": 1e3,
        }
    )


def test_a_constant_gain_gives_the_same_path_whatever_is_drawn() -> None:
    got = bootstrap_paths(np.full(27, 0.01), 100000, runs=200, seed=5)
    for key in PERCENTILES:
        assert got["finalEquity"][key] == pytest.approx(100000 * 1.01**27, rel=1e-12)
        assert got["maxDrawdownPct"][key] == 0.0
    assert (got["probLoss"], got["riskOfRuin"]) == (0.0, 0.0)


def test_a_constant_loss_always_loses_and_always_ruins() -> None:
    got = bootstrap_paths(np.full(27, -0.03), 100000, 200, 5)
    for key in PERCENTILES:
        assert got["finalEquity"][key] == pytest.approx(100000 * 0.97**27, rel=1e-12)
        assert got["maxDrawdownPct"][key] == pytest.approx((1 - 0.97**27) * 100, rel=1e-12)
    # 0.97 ** 27 = 0.439: a fall of more than half.
    assert (got["probLoss"], got["riskOfRuin"]) == (1.0, 1.0)


def test_the_mean_block_grows_with_the_cube_root_of_the_bars() -> None:
    assert mean_block(27) == pytest.approx(3.0, rel=1e-12)
    assert mean_block(1) == 1.0
    assert mean_block(1000) == pytest.approx(10.0, rel=1e-12)


def test_the_same_seed_gives_the_same_answer_and_another_seed_another() -> None:
    returns = np.random.default_rng(0).normal(0, 0.01, 300)
    first = bootstrap_paths(returns, 100000, 200, 5)
    assert bootstrap_paths(returns, 100000, 200, 5) == first
    assert bootstrap_paths(returns, 100000, 200, 6) != first


def test_a_run_count_below_one_is_their_sentence() -> None:
    with pytest.raises(BacktestError, match="montecarlo: runs must be >= 1"):
        bootstrap_paths(np.full(5, 0.01), 100000, 0, 1)


def test_paths_are_drawn_in_chunks_that_fit_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    original = montecarlo.stationary_bootstrap_indices

    def recorder(n, *, mean_block, n_resamples, rng, length=None):
        calls.append((n_resamples, n))
        return original(n, mean_block=mean_block, n_resamples=n_resamples, rng=rng, length=length)

    monkeypatch.setattr(montecarlo, "stationary_bootstrap_indices", recorder)
    returns = np.random.default_rng(1).normal(0, 0.01, 20000)
    bootstrap_paths(returns, 100000, runs=2000, seed=5)
    assert all(resamples * n <= 2_000_000 for resamples, n in calls)
    assert sum(resamples for resamples, _ in calls) == 2000
    assert len(calls) > 1


def test_no_trades_is_an_answer_and_the_permutation_p_is_one(f10) -> None:
    got = AlphaEngine().montecarlo(S, f10(), runs=50, seed=1, options=FREE)
    # Every permuted Sharpe equals the real 0.0, so all are "at or above": (1 + N) / (1 + N).
    assert got["alphaPermutationP"] == 1.0
    assert got["alphaPermutations"] == 100
    assert got["finalEquity"]["p50"] == 100000.0
    assert got["tradesPerPath"] == 0


# Measured on 2026-12-09 (49 permutations, seed 1, the engine's own accounting): p = 0.02 here
# (the smallest possible, 1/50) and p = 0.52 on the i.i.d. series of the next test.
def test_momentum_on_a_series_with_memory_has_a_low_p() -> None:
    options = {**FREE, "permutations": 49}
    got = AlphaEngine().montecarlo(MOMENTUM, series(0.6, 3), runs=50, seed=1, options=options)
    assert got["alphaPermutationP"] <= 0.06


def test_momentum_on_an_independent_series_has_a_high_p() -> None:
    options = {**FREE, "permutations": 49}
    got = AlphaEngine().montecarlo(MOMENTUM, series(0.0, 3), runs=50, seed=1, options=options)
    assert got["alphaPermutationP"] >= 0.06


def test_permutations_zero_runs_the_script_once_and_calls_no_permutation(
    f10, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[int] = []
    original = AlphaEngine._execute

    def counting(self, script, df, params, datasets, timeout=120.0):
        ran.append(len(df))
        return original(self, script, df, params, datasets, timeout)

    monkeypatch.setattr(AlphaEngine, "_execute", counting)
    got = AlphaEngine().montecarlo(S, f10(), runs=20, seed=1, options={"permutations": 0})
    assert (got["alphaPermutations"], got["alphaPermutationP"]) == (0, None)
    assert read_rows()[0]["readings"]["alphaPermutationP"] is None
    assert len(ran) == 1
    json.dumps(got, allow_nan=False)
    for key in PAGE_KEYS:
        assert got[key] is not None, key


@pytest.mark.parametrize(("asked", "used"), [(1001, 1000), ("many", 100), (-5, 0), (2.5, 100)])
def test_a_permutations_option_out_of_range_is_clamped_with_a_note(f10, asked, used) -> None:
    options = {**FREE, "permutations": asked}
    got = AlphaEngine().montecarlo(S, f10(), runs=20, seed=1, options=options)
    assert got["alphaPermutations"] == used
    assert "permutations" in got["alphaNotes"]


def test_the_answer_keeps_every_key_their_page_reads(f10) -> None:
    got = AlphaEngine().montecarlo(S, f10(), runs=20, seed=1)
    for key in PAGE_KEYS:
        assert key in got
    for key in ("probLoss", "riskOfRuin"):
        assert isinstance(got[key], float)
    for family in ("finalEquity", "maxDrawdownPct"):
        for key in PERCENTILES:
            assert isinstance(got[family][key], float)
    assert (got["type"], got["runs"], got["seed"]) == ("monte_carlo", 20, 1)
    json.dumps(got, allow_nan=False)


def test_one_ledger_row_whatever_the_number_of_reruns(f10) -> None:
    AlphaEngine().montecarlo(S, f10(), runs=20, seed=1, options={"permutations": 10})
    (row,) = read_rows()
    assert row["kind"] == "montecarlo"


def test_the_readings_say_what_was_resampled(f10) -> None:
    got = AlphaEngine().montecarlo(S, f10(), runs=20, seed=1)
    assert got["alphaResampled"] == "per-bar percent returns, stationary blocks"
    assert got["alphaBarsPerPath"] == 9
    assert got["alphaMeanBlock"] == pytest.approx(9 ** (1 / 3), rel=1e-12)
    assert got["alphaRuinDrawdownPct"] == 50.0
    assert got["alphaPermutationErrors"] == 0
    assert got["alphaBarCount"] == 10


def test_two_bars_are_too_few_to_resample_and_still_an_answer(f10) -> None:
    got = AlphaEngine().montecarlo(S, f10().iloc[:2], runs=20, seed=1)
    assert got["alphaResampled"].startswith("not computed")
    assert got["finalEquity"]["p50"] == 100000.0
    assert got["maxDrawdownPct"]["p50"] == 0.0
    assert "Monte Carlo paths not computed" in got["alphaNotes"]


def test_a_rerun_that_fails_scores_zero_and_is_counted(f10) -> None:
    # The script fails on every permuted copy: those open prices are not the real ones.
    script = "if df.open[1] != 101.0:\n    raise ValueError('changed')\ntrades = []"
    got = AlphaEngine().montecarlo(script, f10(), runs=20, seed=1, options={"permutations": 10})
    assert got["alphaPermutationErrors"] > 0
    assert got["alphaPermutations"] == 10


def test_data_the_permutation_refuses_gives_no_p_and_a_note(f10) -> None:
    bad = f10(bar3={"high": 50.0})
    got = AlphaEngine().montecarlo(S, bad, runs=20, seed=1, options={"permutations": 10})
    assert (got["alphaPermutations"], got["alphaPermutationP"]) == (0, None)
    assert "The permutation test was skipped:" in got["alphaNotes"]


# Measured on 2026-12-09: the mean of the 40 p-values is 0.535, 5 of them are 0.10 or lower
# (under the null each p is uniform on 1/20 ... 20/20: mean 0.525, 4 of 40 expected).
def test_on_noise_the_p_values_are_spread_evenly() -> None:
    options = {**FREE, "permutations": 19}
    engine = AlphaEngine()
    ps = [
        engine.montecarlo(MOMENTUM, series(0.0, s), runs=10, seed=1, options=options)[
            "alphaPermutationP"
        ]
        for s in range(100, 140)
    ]
    assert 0.35 < float(np.mean(ps)) < 0.70
    assert sum(p <= 0.10 for p in ps) <= 10


# A side dataset the script edits in place. Their map hands out the same frame every time, so a
# rerun that shares one map sees the edits of the reruns before it; each rerun needs its own.
_LAG_IN_PLACE = """
x = data["SIDE"]
x["value"] = x["value"].shift(1)
v = x["value"].to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(1, len(df) - 2) if v[i] > 0]
"""
_SET_INDEX_IN_PLACE = """
x = data["SIDE"]
x.set_index("time", inplace=True)
v = x["value"].to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(1, len(df) - 2) if v[i] > 0]
"""


@pytest.mark.parametrize("script", [_LAG_IN_PLACE, _SET_INDEX_IN_PLACE], ids=["lag", "set_index"])
def test_a_side_dataset_edited_in_place_gives_the_p_of_the_same_script_on_a_copy(
    tmp_path: Path, script: str
) -> None:
    candles = series(0.0, 100)
    side = pd.DataFrame(
        {"time": candles["ts"] * 1000, "value": np.random.default_rng(3).normal(size=600)}
    )
    path = tmp_path / "side.csv"
    side.to_csv(path, index=False)
    options = {**FREE, "permutations": 19}

    def ask(text: str) -> dict:
        return AlphaEngine().montecarlo(
            text, candles, runs=10, seed=1, options=options, data_files={"SIDE": str(path)}
        )

    on_a_copy = ask(script.replace('data["SIDE"]', 'data["SIDE"].copy()'))
    in_place = ask(script)
    assert on_a_copy["alphaPermutationErrors"] == 0
    assert in_place["alphaPermutationErrors"] == on_a_copy["alphaPermutationErrors"]
    assert in_place["alphaPermutationP"] == on_a_copy["alphaPermutationP"]


_NAN_BAR = (
    "bar = 1 if df.open[1] == 101.0 else float('nan')\ntrades = [{'entry_i': bar, 'exit_i': 3}]"
)
_EXITS = "import sys\nif df.open[1] != 101.0:\n    sys.exit()\ntrades = []"
# No bar is left on a shuffled copy, so their reader looks up the price of a trade in an empty list.
_NO_BARS = (
    "if df.open[1] != 101.0:\n    df.drop(df.index, inplace=True)\n"
    "trades = [{'entry_ts': 1, 'exit_ts': 2}]"
)


@pytest.mark.parametrize(
    "script", [_NAN_BAR, _EXITS, _NO_BARS], ids=["nan_bar", "system_exit", "index_error"]
)
def test_a_rerun_that_raises_anything_scores_zero_and_is_counted(f10, script: str) -> None:
    got = AlphaEngine().montecarlo(script, f10(), runs=20, seed=1, options={"permutations": 10})
    assert got["alphaPermutationErrors"] > 0
    assert got["alphaPermutations"] == 10
    (row,) = read_rows()
    assert row["kind"] == "montecarlo"


@pytest.mark.parametrize("seed", [-1, -(2**70)])
def test_a_negative_seed_is_an_answer_and_is_reported_as_given(f10, seed: int) -> None:
    options = {"permutations": 5}
    got = AlphaEngine().montecarlo(S, f10(), runs=20, seed=seed, options=options)
    assert got["seed"] == seed
    assert got["alphaPermutations"] == 5
    again = AlphaEngine().montecarlo(S, f10(), runs=20, seed=seed, options=options)
    assert again["finalEquity"] == got["finalEquity"]
    assert bootstrap_paths(np.full(9, 0.01), 100000, runs=5, seed=seed)["probLoss"] == 0.0


def timed(monkeypatch: pytest.MonkeyPatch, seconds: float) -> list[int]:
    """A clock that moves `seconds` with each script run, and only then; one entry per run."""
    ran: list[int] = []
    original = AlphaEngine._execute

    def counting(self, script, df, params, datasets, timeout=120.0):
        ran.append(len(df))
        return original(self, script, df, params, datasets, timeout)

    monkeypatch.setattr(AlphaEngine, "_execute", counting)
    clock = SimpleNamespace(monotonic=lambda: seconds * len(ran))
    monkeypatch.setattr("alpha_terminal.engine.runner.time", clock)
    return ran


def test_a_slow_script_is_ranked_among_the_shuffled_histories_that_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = timed(monkeypatch, 6.0)
    got = AlphaEngine().montecarlo(MOMENTUM, series(0.6, 3), runs=50, seed=1, options=FREE)
    # 260 s hold 43 runs of 6 s: the base run, the real history scored once more, 41 shuffled ones.
    assert got["alphaPermutations"] == 41
    assert len(ran) == 43
    assert got["alphaPermutationP"] == pytest.approx(1 / 42, rel=1e-12)
    assert (
        "The permutation test ran 41 of 100 shuffled histories, "
        "because the script takes 6.0 s a run."
    ) in got["alphaNotes"]
    assert got["finalEquity"]["p50"] > 0


def test_a_script_too_slow_for_one_shuffled_history_still_gets_its_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = timed(monkeypatch, 100.0)
    got = AlphaEngine().montecarlo(MOMENTUM, series(0.6, 3), runs=50, seed=1, options=FREE)
    assert (got["alphaPermutations"], got["alphaPermutationP"]) == (0, None)
    assert len(ran) == 1
    said = "The permutation test was not made, because the script takes 100.0 s a run."
    assert said in got["alphaNotes"]
    assert got["finalEquity"]["p50"] > 0


# Measured on 2026-12-29, before the time limit was added: p = 58/101.
def test_a_fast_script_runs_every_shuffled_history(monkeypatch: pytest.MonkeyPatch) -> None:
    timed(monkeypatch, 0.01)
    got = AlphaEngine().montecarlo(MOMENTUM, series(0.0, 3), runs=50, seed=1, options=FREE)
    assert got["alphaPermutations"] == 100
    assert got["alphaPermutationP"] == pytest.approx(58 / 101, rel=1e-12)
    assert "permutation test" not in got["alphaNotes"]


def test_the_answer_shows_holding_and_random_dates_as_the_backtest_does(
    monkeypatch: pytest.MonkeyPatch, walk400: pd.DataFrame
) -> None:
    compared: list[int] = []
    original = runner.compare

    def counted(*args):
        compared.append(1)
        return original(*args)

    monkeypatch.setattr(runner, "compare", counted)
    bars = SimpleNamespace(
        name="lse", configured=lambda: True, candles=lambda symbol, timeframe, **kwargs: walk400
    )
    app = build_app()
    app.state.registry.register(bars)
    client = TestClient(app, base_url="http://127.0.0.1")
    body = {
        "provider": "lse",
        "engine": "python",
        "symbol": "AAA",
        "timeframe": "1d",
        "limit": 0,
        "script": 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(10, 390, 20)]',
        "options": {},
    }
    plain = client.post("/api/backtest", json=body).json()["stats"]
    compared.clear()
    got = client.post("/api/backtest/montecarlo", json={**body, "runs": 50, "seed": 1}).json()
    assert got["alphaPermutations"] == 100
    assert len(compared) == 1

    def comparison(answer: dict) -> dict:
        starts = ("alphaHold", "alphaRandom", "alphaReturnPerYearPct")
        return {key: value for key, value in answer.items() if key.startswith(starts)}

    assert len(comparison(plain)) == 15
    assert comparison(got) == comparison(plain)
    said = next(s for s in plain["alphaNotes"].split("; ") if s.startswith("Random dates: "))
    assert got["alphaNotes"].count(said) == 1
    assert got["alphaNotes"].count("Holding the market made") == 1
