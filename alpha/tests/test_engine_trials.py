"""The trial count, the deflated Sharpe and the tested-run record of the engine.

Each case calls the engine (or their stamp route) and reads the ledger back. The expected deflated
values come from the plain formula written below from the paper, never from `alpha_validation`, so
the carried code does not grade itself.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal.engine import tested_runs
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.engine.trials import trial_readings
from alpha_terminal.setup_lab import setup_lab
from fastapi.testclient import TestClient
from lse_terminal.backtest.contract import BacktestError, run_pin_hash
from lse_terminal.engine.server import create_app

from alpha_oracle_ref.bailey_ldp import psr, sr0

S1 = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8, "dir": "short"}]'
S2 = 'trades = [{"entry_i": 1, "exit_i": 7}]'
PIN = "# run: AAPL 1d\n"
WALK = 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
NOTE = "lower bound: only the tests recorded in this terminal are counted"
NOT_RECORDED = "Not recorded; not in the try count"


def returns(result) -> np.ndarray:
    eq = np.array([e for _, e in result.equity_curve])
    return np.diff(eq) / eq[:-1]


def sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1))


def test_a_first_look_counts_one_trial_and_is_read_against_zero(f10, state: Path) -> None:
    result = AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    stats = result.stats
    assert stats["alphaTrialCount"] == 1
    assert stats["alphaEarlierLooks"] == 0
    assert stats["alphaTrialCountNote"] == NOTE
    expected = psr(returns(result), 0.0)
    assert stats["alphaDeflatedSharpe"] == pytest.approx(expected, rel=1e-9)
    assert stats["alphaProbSharpePositive"] == pytest.approx(expected, rel=1e-9)
    assert stats["alphaExpectedMaxSharpe"] == 0.0


def test_a_second_script_on_the_same_market_deflates_by_both_sharpes(f10, state: Path) -> None:
    engine = AlphaEngine()
    first = engine.run(PIN + S1, f10(), "AAPL", "1d")
    second = engine.run(PIN + S2, f10(), "AAPL", "1d")
    stats = second.stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (2, 1)
    both = [sharpe(returns(first)), sharpe(returns(second))]
    assert stats["alphaExpectedMaxSharpe"] == pytest.approx(
        sr0(np.var(both, ddof=1), len(both)), rel=1e-9
    )
    assert stats["alphaDeflatedSharpe"] == pytest.approx(
        psr(returns(second), sr0(np.var(both, ddof=1), len(both))), rel=1e-9
    )
    assert stats["alphaProbSharpePositive"] == pytest.approx(psr(returns(second), 0.0), rel=1e-9)
    assert read_rows()[1]["readings"]["alphaTrialCount"] == 2


def test_another_market_has_its_own_count(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(PIN + S1, f10(), "AAPL", "1d")
    engine.run(PIN + S2, f10(), "AAPL", "1d")
    other = engine.run("# run: BTC/USD 1d\n" + S1, f10(), "BTC/USD", "1d")
    assert (other.stats["alphaTrialCount"], other.stats["alphaEarlierLooks"]) == (1, 0)


def test_an_error_run_is_not_an_earlier_look(f10, state: Path) -> None:
    engine = AlphaEngine()
    with pytest.raises(BacktestError):
        engine.run(PIN + "trades = [1/0]", f10(), "AAPL", "1d")
    assert engine.run(PIN + S1, f10(), "AAPL", "1d").stats["alphaEarlierLooks"] == 0


def test_the_variants_of_a_walkforward_are_earlier_trials(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.walkforward(PIN + WALK, f10(), {"k": "1,2"}, folds=1, train=0.6)
    stats = engine.run(PIN + S1, f10(), "AAPL", "1d").stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (3, 2)


def test_a_run_whose_returns_do_not_vary_says_the_deflation_is_not_defined(
    f10, state: Path
) -> None:
    stats = AlphaEngine().run(PIN + "trades = []", f10(), "AAPL", "1d").stats
    for key in ("alphaDeflatedSharpe", "alphaProbSharpePositive", "alphaExpectedMaxSharpe"):
        assert stats[key] is None, key
        assert read_rows()[0]["readings"][key] is None, key
    json.dumps(stats, allow_nan=False)
    assert stats["sharpeRatio"] == 0.0  # their page formats this one
    assert stats["alphaTrialCount"] == 1
    assert "Deflated Sharpe is not defined for this run (" in stats["alphaNotes"]
    assert stats["alphaNotes"].count("Deflated Sharpe is not defined") == 1
    assert "); it is shown as not defined." in stats["alphaNotes"]


def test_a_montecarlo_reports_the_readings_of_its_base_run(f10, state: Path) -> None:
    result = AlphaEngine().montecarlo(PIN + S1, f10(), runs=20, seed=1)
    assert result["alphaTrialCount"] == 1
    assert result["alphaTrialCountNote"] == NOTE
    base = AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    assert result["alphaDeflatedSharpe"] == pytest.approx(psr(returns(base), 0.0), rel=1e-9)


def test_the_same_look_again_is_not_a_new_try(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(PIN + S1, f10(), "AAPL", "1d")
    again = engine.run(PIN + S1, f10(), "AAPL", "1d")
    carlo = engine.montecarlo(PIN + S1, f10(), runs=20, seed=1)
    for stats in (again.stats, carlo):
        assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (1, 0)
    keys = {r["look_key"] for r in read_rows()}
    assert len(read_rows()) == 3
    assert len(keys) == 1


def test_other_options_are_another_look(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(PIN + S1, f10(), "AAPL", "1d")
    second = engine.run(PIN + S1, f10(), "AAPL", "1d", {"commission_pct": 0.2})
    assert second.stats["alphaTrialCount"] == 2


def test_other_data_is_another_look(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(PIN + S1, f10(), "AAPL", "1d")
    second = engine.run(PIN + S1, f10(bar9={"close": 150.0}), "AAPL", "1d")
    assert second.stats["alphaTrialCount"] == 2


def test_an_unrecorded_run_is_not_in_the_count(f10, state: Path) -> None:
    state.mkdir(parents=True)
    (state / "ledger").write_text("a file where the folder should be")
    engine = AlphaEngine()
    first = engine.run(PIN + S1, f10(), "AAPL", "1d")
    assert first.stats["alphaRunId"] == 0
    assert not tested_runs.tested_runs_path().exists()
    (state / "ledger").unlink()
    second = engine.run(PIN + S1, f10(), "AAPL", "1d")
    assert second.stats["alphaRunId"] == 1
    assert second.stats["alphaEarlierLooks"] == 0


def test_a_damaged_ledger_gives_a_count_of_one_and_says_it_is_not_recorded(
    f10, state: Path
) -> None:
    append_row({"kind": "run"})
    with ledger_path().open("ab") as fh:
        fh.write(b"not json\n")
    stats = AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d").stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (1, 0)
    assert stats["alphaRunId"] == 0
    assert NOT_RECORDED in stats["alphaNotes"]


def records() -> list[dict]:
    return json.loads(tested_runs.tested_runs_path().read_text())


def test_a_recorded_run_is_written_to_their_tested_runs_file(
    f10, state: Path, tmp_path: Path
) -> None:
    result = AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    assert (
        tested_runs.tested_runs_path() == tmp_path / "config" / "ai-workspace" / "tested_runs.json"
    )
    first = records()[0]
    assert first["hash"] == run_pin_hash(S1)
    assert (first["symbol"], first["timeframe"], first["trades"]) == ("AAPL", "1d", 2)
    assert first["net_profit"] == result.net_profit
    assert isinstance(first["ts"], int)


def test_their_stamp_finds_the_run_that_tested_a_script(f10, state: Path) -> None:
    AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    http = TestClient(create_app(), base_url="http://127.0.0.1")
    answer = http.post("/api/assistant/stamp", json={"script": S1}).json()
    assert answer["source"] == "tested"
    assert answer["symbol"] == "AAPL"
    assert answer["script"].startswith("# run: AAPL 1d\n")


def test_without_a_pin_the_arguments_name_the_market(f10, state: Path) -> None:
    AlphaEngine().run(S2, f10(), "EURUSD", "1h")
    first = records()[0]
    assert (first["symbol"], first["timeframe"]) == ("EURUSD", "1h")


def test_calls_that_cannot_name_a_tested_run_add_no_record(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(PIN + S2, f10(), "AAPL", "1d")
    before = records()
    engine.run(S2, f10(), "", "")
    engine.montecarlo(PIN + S1, f10(), runs=20, seed=1)
    engine.walkforward(PIN + WALK, f10(), {"k": "1,2"}, folds=1, train=0.6)
    with pytest.raises(BacktestError):
        engine.run(PIN + "trades = [1/0]", f10(), "AAPL", "1d")
    assert records() == before


def test_the_newest_run_is_first_and_the_file_keeps_500(f10, state: Path) -> None:
    old = [
        {"hash": f"h{i}", "symbol": "X", "timeframe": "1d", "trades": 1, "net_profit": 0.0, "ts": i}
        for i in range(500)
    ]
    tested_runs.tested_runs_path().parent.mkdir(parents=True)
    tested_runs.tested_runs_path().write_text(json.dumps(old))
    AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    got = records()
    assert len(got) == 500
    assert got[0]["hash"] == run_pin_hash(S1)
    assert got[1:] == old[:499]


@pytest.mark.parametrize("junk", ["not json", '{"a": 1}'], ids=["text", "object"])
def test_a_tested_runs_file_that_is_not_a_list_starts_again(f10, state: Path, junk: str) -> None:
    tested_runs.tested_runs_path().parent.mkdir(parents=True)
    tested_runs.tested_runs_path().write_text(junk)
    AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    assert [r["hash"] for r in records()] == [run_pin_hash(S1)]


def test_the_file_is_replaced_not_left_with_a_temporary(f10, state: Path) -> None:
    AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    assert [p.name for p in tested_runs.tested_runs_path().parent.iterdir()] == ["tested_runs.json"]


def test_a_tested_runs_folder_that_cannot_be_written_never_withholds_the_result(
    f10, state: Path, tmp_path: Path
) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "ai-workspace").write_text("a file where the folder should be")
    stats = AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d").stats
    assert stats["totalTrades"] == 2
    assert stats["alphaRunId"] == 1
    assert "tested-run record could not be written" in stats["alphaNotes"]


def test_no_reading_is_nan_or_infinite(f10, state: Path) -> None:
    engine = AlphaEngine()
    shown = [
        engine.run(PIN + S1, f10(), "AAPL", "1d").stats,
        engine.run(PIN + S2, f10(), "AAPL", "1d").stats,
        engine.run(PIN + "trades = []", f10(), "AAPL", "1d").stats,
        engine.montecarlo(PIN + S1, f10(), runs=20, seed=1),
    ]
    for stats in shown:
        for key in (k for k in stats if k.startswith("alpha")):
            if isinstance(stats[key], float):
                assert math.isfinite(stats[key]), key


def test_the_engine_never_asks_for_a_verdict() -> None:
    folder = Path(__file__).resolve().parents[1] / "terminal" / "alpha_terminal" / "engine"
    for path in folder.glob("*.py"):
        text = path.read_text()
        assert "verdict" not in text, path.name
        assert ".passed" not in text, path.name


def test_returns_equal_but_for_rounding_are_not_defined_with_a_note(state: Path) -> None:
    # The carried code gives nan, without raising, for returns that differ only in the last digit.
    nearly_equal = np.array([-0.09999999999999999, -0.1, -0.1])
    with call("run") as shown:
        found = trial_readings(nearly_equal, [], 1, [], "AAPL|1d", "key")
        notes = shown.notes
    for key in ("alphaDeflatedSharpe", "alphaProbSharpePositive", "alphaExpectedMaxSharpe"):
        assert found[key] is None, key
    assert any("Deflated Sharpe is not defined" in sentence for sentence in notes)


def test_a_walkforward_reports_the_readings_of_its_best_variant(f10, state: Path) -> None:
    result = AlphaEngine().walkforward(PIN + WALK, f10(), {"k": "1,2"}, folds=1, train=0.6)
    assert result["alphaTrialCount"] == 2
    assert result["alphaEarlierLooks"] == 0
    assert result["alphaTrialCountNote"] == NOTE
    for key in ("alphaDeflatedSharpe", "alphaProbSharpePositive", "alphaExpectedMaxSharpe"):
        assert math.isfinite(result[key]), key
    assert read_rows()[0]["readings"]["alphaTrialCount"] == 2


# --- the market of a sweep, and the looks labelled look-ahead suspected -----------------------

CARRIED = {"alpha_symbol": "SPY", "alpha_timeframe": "1d"}


def first_row_of_walkforward(f10, options: dict | None) -> dict:
    AlphaEngine().walkforward(WALK, f10(), {"k": "1,2"}, folds=1, train=0.6, options=options)
    return read_rows()[0]


def test_a_walkforward_with_no_pin_counts_its_tries_for_the_carried_market(
    f10, state: Path
) -> None:  # 5
    engine = AlphaEngine()
    options = {"alpha_symbol": "spy", "alpha_timeframe": "1d"}
    engine.walkforward(WALK, f10(), {"k": "1,2"}, folds=1, train=0.6, options=options)
    row = read_rows()[0]
    assert (row["market"], row["symbol"], row["timeframe"]) == ("SPY|1d", "spy", "1d")
    stats = engine.run(S1, f10(), "SPY", "1d").stats
    assert (stats["alphaEarlierLooks"], stats["alphaTrialCount"]) == (2, 3)


def test_a_montecarlo_with_no_pin_is_recorded_for_the_carried_market(f10, state: Path) -> None:
    AlphaEngine().montecarlo(S1, f10(), runs=20, seed=1, options=CARRIED)
    assert read_rows()[0]["market"] == "SPY|1d"  # 6


def test_the_carried_market_wins_over_the_pin(f10, state: Path) -> None:  # 7
    AlphaEngine().montecarlo(PIN + S1, f10(), runs=20, seed=1, options=CARRIED)
    assert read_rows()[0]["market"] == "SPY|1d"


@pytest.mark.parametrize("options", [None, {"alpha_symbol": 7}])
def test_a_montecarlo_with_no_market_to_carry_is_unknown(f10, state: Path, options) -> None:  # 8
    AlphaEngine().montecarlo(S1, f10(), runs=20, seed=1, options=options)
    assert read_rows()[0]["market"] == "UNKNOWN|"


def test_the_carried_market_changes_neither_the_look_nor_the_stored_options(
    f10, state: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # 9
    with_keys = first_row_of_walkforward(f10, {"alpha_symbol": "spy", "alpha_timeframe": "1d"})
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "fresh"))
    without = first_row_of_walkforward(f10, None)
    assert with_keys["look_key"] == without["look_key"]
    assert with_keys["options"] == without["options"]


SUSPECT = "lookahead-suspected"
SUSPECT_NOTE = (
    "1 earlier try at this market is labelled look-ahead suspected. "
    "It counts as a try; its Sharpe is left out of the spread of tries."
)


def term(n: int) -> float:
    """The bracket of `sr0` for `n` tries, which `sr0` multiplies by the spread."""
    g = 0.5772156649015329
    inv = statistics.NormalDist().inv_cdf
    return (1 - g) * inv(1 - 1 / n) + g * inv(1 - 1 / (n * math.e))


def hand_suspect(market: str = "AAPL|1d", sharpes: tuple[float, ...] = (0.4,)) -> None:
    append_row(
        {
            "kind": "run",
            "market": market,
            "labels": [SUSPECT],
            "variants": len(sharpes),
            "variant_sharpes": list(sharpes),
            "look_key": "a look of its own",
        }
    )


def two_after_a_suspect(f10, **hand):
    hand_suspect(**hand)
    engine = AlphaEngine()
    return engine.run(PIN + S1, f10(), "AAPL", "1d"), engine.run(PIN + S2, f10(), "AAPL", "1d")


def test_a_suspect_look_counts_as_a_try_but_does_not_set_the_spread(f10, state: Path) -> None:
    first, second = two_after_a_suspect(f10)  # 12
    stats = second.stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (3, 2)
    both = [sharpe(returns(first)), sharpe(returns(second))]
    want = math.sqrt(np.var(both, ddof=1)) * term(3)
    assert stats["alphaExpectedMaxSharpe"] == pytest.approx(want, rel=1e-9)
    assert stats["alphaDeflatedSharpe"] == pytest.approx(psr(returns(second), want), rel=1e-9)
    assert stats["alphaProbSharpePositive"] == pytest.approx(psr(returns(second), 0.0), rel=1e-9)
    assert stats["alphaNotes"].count(SUSPECT_NOTE) == 1  # 13


def test_two_suspect_tries_are_said_in_the_plural(f10, state: Path) -> None:  # 14
    first, second = two_after_a_suspect(f10, sharpes=(0.4, 0.5))
    stats = second.stats
    assert stats["alphaTrialCount"] == 4
    both = [sharpe(returns(first)), sharpe(returns(second))]
    want = math.sqrt(np.var(both, ddof=1)) * term(4)
    assert stats["alphaExpectedMaxSharpe"] == pytest.approx(want, rel=1e-9)
    assert (
        "2 earlier tries at this market are labelled look-ahead suspected. They count as tries;"
        in (stats["alphaNotes"])
    )


def test_one_clean_sharpe_has_no_spread(f10, state: Path) -> None:  # 15
    first, _ = two_after_a_suspect(f10)
    stats = first.stats
    assert stats["alphaTrialCount"] == 2
    assert stats["alphaExpectedMaxSharpe"] == 0.0
    assert stats["alphaDeflatedSharpe"] == pytest.approx(psr(returns(first), 0.0), rel=1e-9)
    assert stats["alphaNotes"].count(SUSPECT_NOTE) == 1


def test_a_suspect_look_at_another_market_changes_nothing(f10, state: Path) -> None:  # 16
    _, second = two_after_a_suspect(f10, market="MSFT|1d")
    stats = second.stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (2, 1)
    assert "look-ahead suspected" not in stats["alphaNotes"]


def test_every_reading_after_a_suspect_look_is_finite(f10, state: Path) -> None:  # 18
    for stats in (r.stats for r in two_after_a_suspect(f10, sharpes=(0.4, 0.5))):
        for key in ("alphaDeflatedSharpe", "alphaProbSharpePositive", "alphaExpectedMaxSharpe"):
            assert math.isfinite(stats[key]), key


def test_a_run_that_is_itself_flagged_keeps_its_own_sharpe(
    walk400, lookahead_scripts, state: Path
) -> None:  # 17
    result = AlphaEngine().run(PIN + lookahead_scripts["SHIFT"], walk400, "AAPL", "1d")
    assert result.stats["alphaLookaheadFlags"] > 0
    assert "earlier tr" not in result.stats["alphaNotes"]
    want = psr(returns(result), 0.0)
    assert result.stats["alphaDeflatedSharpe"] == pytest.approx(want, rel=1e-9)
    assert result.stats["alphaExpectedMaxSharpe"] == 0.0


# --- every counted try is in the deflated Sharpe ------------------------------------------------

NO_SPREAD = "could not be used in the deflated Sharpe, because their spread is not known"


def five_setup_tries(bars, symbol: str = "AAPL") -> None:
    """One Setup Lab look with 5 horizons: 5 tries, and no Sharpe."""
    setup_lab(bars, lambda df: df.close > df.open, symbol=symbol, horizons=(1, 3, 5, 10, 20))


def test_setup_lab_tries_are_in_the_deflated_sharpe(f10, walk400, state: Path) -> None:
    engine = AlphaEngine()
    first = engine.run(PIN + S1, f10(), "AAPL", "1d")
    five_setup_tries(walk400)
    second = engine.run(PIN + S2, f10(), "AAPL", "1d")
    stats = second.stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (7, 6)
    both = [sharpe(returns(first)), sharpe(returns(second))]
    want = math.sqrt(np.var(both, ddof=1)) * term(7)
    assert stats["alphaExpectedMaxSharpe"] == pytest.approx(want, rel=1e-9)
    assert stats["alphaDeflatedSharpe"] == pytest.approx(psr(returns(second), want), rel=1e-9)
    assert stats["alphaDeflatedSharpe"] < psr(returns(second), sr0(np.var(both, ddof=1), len(both)))
    assert NO_SPREAD not in stats["alphaNotes"]


def test_tries_without_a_known_spread_are_said_once(f10, walk400, state: Path) -> None:
    five_setup_tries(walk400)
    result = AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d")
    assert result.stats["alphaTrialCount"] == 6
    assert result.stats["alphaNotes"].count(NO_SPREAD) == 1
    assert result.stats["alphaDeflatedSharpe"] == pytest.approx(psr(returns(result), 0.0), rel=1e-9)


def test_tries_with_equal_sharpes_have_no_known_spread(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(PIN + S1, f10(), "AAPL", "1d")
    for comment in ("# a\n", "# b\n"):  # another script to the count, with the same trades
        stats = engine.run(PIN + comment + S1, f10(), "AAPL", "1d").stats
    assert stats["alphaTrialCount"] == 3
    assert stats["alphaExpectedMaxSharpe"] == 0.0
    assert stats["alphaNotes"].count(NO_SPREAD) == 1


def test_equal_sharpes_whose_mean_is_rounded_have_no_known_spread(state: Path) -> None:
    with call("run") as shown:  # the plain variance of three times 0.1 is not exactly 0
        found = trial_readings(np.array([0.01, -0.02, 0.03]), [0.1] * 3, 3, [], "AAPL|1d", "key")
        notes = shown.notes
    assert found["alphaExpectedMaxSharpe"] == 0.0
    assert sum(NO_SPREAD in sentence for sentence in notes) == 1


def test_a_first_try_has_no_note_on_the_spread(f10, state: Path) -> None:
    assert NO_SPREAD not in AlphaEngine().run(PIN + S1, f10(), "AAPL", "1d").stats["alphaNotes"]


def test_a_setup_on_the_long_history_is_a_look_at_the_same_market(
    f10, walk400, state: Path
) -> None:
    five_setup_tries(walk400, symbol="SPY_LONG")
    assert read_rows()[0]["market"] == "SPY|1d"
    assert AlphaEngine().run(S1, f10(), "SPY", "1d").stats["alphaTrialCount"] == 6


def test_an_old_row_named_for_the_long_history_counts(f10, state: Path) -> None:
    hand_suspect(market="SPY_LONG|1d")
    assert AlphaEngine().run(S1, f10(), "SPY", "1d").stats["alphaTrialCount"] == 2


def test_a_default_sent_in_words_is_the_same_try(f10, state: Path) -> None:
    engine = AlphaEngine()
    sent = [{"capital": 100000}, {"commission_pct": 0.1}, None, {"capital": 100000.0}]
    counts = [
        engine.run(PIN + S1, f10(), "AAPL", "1d", options).stats["alphaTrialCount"]
        for options in sent
    ]
    assert counts == [1, 1, 1, 1]
    # The stored keys stay as they were: only the comparison leaves the defaults out.
    assert json.loads(read_rows()[0]["look_key"])["options"] == {"capital": 100000}
    free = engine.run(PIN + S1, f10(), "AAPL", "1d", {"commission_pct": 0})
    assert free.stats["alphaTrialCount"] == 2


# --- the same result from a script that was written anew ------------------------------------------

GRID = """k = int(params.get("k", 1))
trades = [{"entry_i": i, "exit_i": i + k} for i in (10, 60, 120, 200, 300)]"""


def test_a_rewritten_script_is_one_try_for_a_later_look_too(walk400, state: Path) -> None:
    engine = AlphaEngine()
    for remark in ("", "# again\n"):
        engine.run(PIN + remark + GRID, walk400, "AAPL", "1d")
        engine.montecarlo(PIN + "# paths\n" + remark + GRID, walk400, runs=20, seed=1)
    stats = engine.run(PIN + S2, walk400, "AAPL", "1d").stats
    assert (stats["alphaTrialCount"], stats["alphaEarlierLooks"]) == (2, 1)


def test_a_sweep_with_the_same_best_and_other_settings_still_counts(walk400, state: Path) -> None:
    engine = AlphaEngine()
    grids = ("1,2,3,4", "1,2,3,4,5,6")
    first, second = (
        engine.walkforward(PIN + GRID, walk400, {"k": grid}, folds=1, train=0.6) for grid in grids
    )
    assert first["alphaBestParams"] == second["alphaBestParams"]
    assert read_rows()[0]["result_sha256"] == read_rows()[1]["result_sha256"]
    assert second["alphaTrialCount"] == 10


def test_the_same_text_keeps_its_own_sentence(walk400, state: Path) -> None:
    engine = AlphaEngine()
    _, second = (engine.run(PIN + GRID, walk400, "AAPL", "1d").stats for _ in range(2))
    assert "The same script, settings and market were tested before: run 1" in second["alphaNotes"]
    assert "made before" not in second["alphaNotes"]
    assert (second["alphaRepeatOfRun"], second["alphaTrialCount"]) == (1, 1)


def test_an_error_run_is_never_named(walk400, state: Path) -> None:
    engine = AlphaEngine()
    with pytest.raises(BacktestError):
        engine.run(PIN + GRID + "\n1 / 0", walk400, "AAPL", "1d")
    assert "alphaRepeatOfRun" not in engine.run(PIN + GRID, walk400, "AAPL", "1d").stats


def test_new_bars_after_the_account_is_gone_add_a_try(walk400, state: Path) -> None:
    """The stored result ends where the account is gone, so both runs have the same one."""
    at = 100.0 + np.arange(len(walk400))
    rising = walk400.assign(open=at, high=at + 2, low=at - 2, close=at + 1)
    held = ((2, 4), (5, 7), (8, 130))
    lost = f'trades = [{{"entry_i": a, "exit_i": b, "dir": "short"}} for a, b in {held}]'
    engine = AlphaEngine()
    engine.run(PIN + lost, rising[:140], "AAPL", "1d")
    stats = engine.run(PIN + "# again\n" + lost, rising[:150], "AAPL", "1d").stats
    first, second = read_rows()
    assert first["result_sha256"] == second["result_sha256"]
    assert (stats["alphaRepeatOfRun"], stats["alphaTrialCount"]) == (1, 2)


def test_more_tries_raise_the_sharpe_that_luck_alone_would_show() -> None:
    """The report says so: "With more tries the chance would be lower."."""
    from alpha_validation.dsr import expected_max_sharpe

    assert expected_max_sharpe(0.01, 100) > expected_max_sharpe(0.01, 13) > 0


# --- tries that differ more than luck makes them --------------------------------------------------

WIDER = (
    "Your tries on this market differ more than luck alone makes them, so the deflated Sharpe is "
    "too strict here. Against the best of 4 tries that differ by luck alone, the chance is over "
    "99%."
)


def returns_with(per_bar: float, count: int = 808) -> np.ndarray:
    """Seeded returns whose Sharpe a bar is `per_bar`."""
    drawn = np.random.default_rng(5).standard_normal(count)
    return 0.01 * ((drawn - drawn.mean()) / drawn.std(ddof=1) + per_bar)


def read_tries(returns: np.ndarray, clean: list[float]) -> tuple[dict, list[str]]:
    with call("run") as shown:
        found = trial_readings(returns, clean, len(clean), [], "AAPL|1d", "key")
        return found, shown.notes


def test_good_and_bad_tries_are_not_read_as_luck(state: Path) -> None:
    found, notes = read_tries(returns_with(1.300), [1.682, -0.018, -1.923, 1.300])
    assert found["alphaExpectedMaxSharpe"] == pytest.approx(1.712, abs=1e-3)
    assert math.sqrt(1 / 807) * term(4) == pytest.approx(0.037, abs=1e-3)
    want = psr(returns_with(1.300), math.sqrt(1 / 807) * term(4))
    assert found["alphaDeflatedLuckOnly"] == pytest.approx(want, rel=1e-9)
    assert found["alphaDeflatedSharpe"] < 0.01
    assert found["alphaDeflatedLuckOnly"] > 0.99
    assert notes == [WIDER]


def test_the_bar_of_luck_alone_stands_at_its_height(state: Path) -> None:
    """A Sharpe on the bar has an even chance: 0.0370 a bar for 4 tries over 808 returns."""
    found, _ = read_tries(returns_with(0.0370), [1.682, -0.018, -1.923, 0.0370])
    assert found["alphaDeflatedLuckOnly"] == pytest.approx(0.5, abs=0.01)


def test_tries_that_differ_as_luck_makes_them_have_no_note(state: Path) -> None:
    found, notes = read_tries(returns_with(-0.03), [0.02, -0.01, 0.03, -0.03])
    assert notes == []
    assert 0 < found["alphaDeflatedLuckOnly"] < found["alphaProbSharpePositive"]


def test_the_best_of_twenty_tries_without_skill_seldom_beats_the_bar_of_luck(state: Path) -> None:
    rng = np.random.default_rng(20)
    over = 0
    for _ in range(200):
        tries = rng.standard_normal((20, 808)) * 0.01
        clean = [sharpe(r) for r in tries]
        found, _ = read_tries(tries[int(np.argmax(clean))], clean)
        over += found["alphaDeflatedLuckOnly"] > 0.95
    assert over <= 10


def test_one_try_is_read_against_zero_by_both(state: Path) -> None:
    found, notes = read_tries(returns_with(0.05), [0.05])
    assert found["alphaDeflatedLuckOnly"] == found["alphaProbSharpePositive"]
    assert notes == []


def test_equal_sharpes_have_only_the_note_on_the_spread(state: Path) -> None:
    found, notes = read_tries(returns_with(0.1), [0.1] * 3)
    assert len(notes) == 1 and NO_SPREAD in notes[0]
    assert found["alphaDeflatedLuckOnly"] < found["alphaDeflatedSharpe"]


def test_returns_without_a_sharpe_have_no_chance_against_luck_alone(state: Path) -> None:
    found, notes = read_tries(np.zeros(50), [1.682, -1.923])
    assert found["alphaDeflatedSharpe"] is None and found["alphaDeflatedLuckOnly"] is None
    assert not [note for note in notes if note.startswith("Your tries on this market differ")]


def test_the_note_stands_once_beside_the_tries_of_the_hunt(state: Path) -> None:
    hunted = {"kind": "hunt", "market": "AAPL|1d", "variants": 2, "look_key": "a hunt"}
    rows = [{**hunted, "variant_sharpes": [1.682, -1.923]}]
    with call("run") as shown:
        trial_readings(returns_with(1.3), [-0.018, 1.3], 2, rows, "AAPL|1d", "key")
        assert shown.notes.count(WIDER) == 1
        assert sum(note.startswith("Your tries on this") for note in shown.notes) == 1
