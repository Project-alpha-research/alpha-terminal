"""`can_it_see`: whether a test was long enough to notice a small edge, by formula and from a run.

The figures by formula come from tables of the normal curve. Each case with a run makes a real run
through our engine on bars planted for it, then reads the printed text and the ledger.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.can_it_see import can_it_see
from alpha_terminal.engine import checks
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.reports.words import FORBIDDEN_WORDS, KIND_WORDS
from lse_terminal.backtest.contract import BacktestError

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
DAILY = (
    'side = params.get("side", "long")\n'
    'trades = [{"entry_i": i, "exit_i": i + 1, "direction": side} for i in range(len(df) - 1)]'
)
FREE = {"commission_pct": 0}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def bars(returns: np.ndarray, days: np.ndarray | None = None) -> pd.DataFrame:
    """Daily bars from 2010-01-01 with these log returns; each open is the close before."""
    close = 100 * np.exp(np.cumsum(returns))
    open_ = np.r_[100.0, close[:-1]]
    days = np.arange(len(close)) if days is None else days
    return pd.DataFrame(
        {
            "ts": 1262304000 + days * 86400,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": 1e3,
        }
    )


def walk(mean: float = 0.0, n: int = 3653) -> pd.DataFrame:
    return bars(np.random.default_rng(1).normal(mean, 0.01, n))


def backtest(frame: pd.DataFrame, script: str = HOLD, **options: object) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {**FREE, **options})
    return len(read_rows())


def flat(reading: object) -> str:
    """The text without its last line, which holds the number of the look's own ledger row."""
    return str(reading).rsplit("\n", 1)[0]


@pytest.mark.parametrize(("years", "half", "most"), [(10, "0.62", "0.89"), (33.8, "0.34", "0.48")])
def test_the_smallest_edge_by_formula(years: float, half: str, most: str) -> None:
    text = str(can_it_see(years=years))
    assert f"{half} half the time, {most} in 80 of 100 tests" in text
    assert "Real returns often need more." in text


def test_the_chance_the_years_needed_and_the_trades_by_formula() -> None:
    text = str(can_it_see(years=10, trades=40))
    assert "A true Sharpe of 0.50 would be seen in 35 of 100 such tests." in text
    assert "15.4 years to see it half the time, 31.4 years" in text
    assert "0.31 half the time, 0.44 in 80 of 100 tests" in text
    assert not ledger_path().exists()


@pytest.mark.parametrize(
    "asked",
    [{}, {"years": 0}, {"years": -1}, {"trades": 40}, {"years": 10, "trades": 0}, {"run": 0}]
    + [{"years": 10, "edge": 0}, {"run": 1, "years": 10}, {"years": float("nan")}, {"run": 1.5}],
)
def test_a_call_that_cannot_be_read_shows_both_ways(asked: dict) -> None:
    text = str(can_it_see(**asked))
    assert "can_it_see(12)" in text and "can_it_see(years=10, trades=40)" in text
    assert "\n" not in text


def test_a_random_walk_of_ten_years_agrees_with_the_formula() -> None:
    run = backtest(walk())
    found = can_it_see(run)
    assert found.data["half"] == pytest.approx(0.62, abs=0.05)
    assert found.data["most"] == pytest.approx(0.89, abs=0.05)
    assert found.data["chance"] == pytest.approx(0.35, abs=0.05)
    assert found.data["years_half"] == pytest.approx(10 * (found.data["half"] / 0.5) ** 2, rel=0.01)
    text = str(found)
    seen = round(found.data["chance"] * 100)
    assert (
        f"No edge was seen. A true Sharpe of 0.50 would be seen in {seen} of 100 such tests. "
        f"In the other {100 - seen} it would be missed, and then the test could not tell."
    ) in text
    shown = read_rows()[0]["readings"]
    assert f"Sharpe {shown['sharpeRatio']:.2f} a year" in text
    assert f"{shown['alphaSharpeLow']:.2f} to {shown['alphaSharpeHigh']:.2f}" in text
    assert "10.0 years" in text and "not after costs" in text and SURVIVORS in text
    # One try on this market so far: there is no best of several.
    assert "tries" not in text


def test_returns_that_depend_on_the_day_before_need_more() -> None:
    shocks = np.random.default_rng(1).normal(0, 0.01, 2520)
    x = np.zeros(2520)
    for i, shock in enumerate(shocks):
        x[i] = 0.3 * x[i - 1] + shock if i else shock
    # 2,520 days spread over ten years: 252 bars a year.
    run = backtest(bars(x, np.rint(np.linspace(0, 3652, 2520)).astype("int64")))
    assert read_rows()[0]["bars_per_year"] == pytest.approx(252, abs=0.5)
    assert can_it_see(run).data["half"] > 0.70


def test_the_best_of_many_tries_without_skill() -> None:
    frame, script = walk(), HOLD + '\nk = params["k"]'  # a real setting that changes nothing
    for _ in range(2):
        AlphaEngine().walkforward(
            script, frame, {"k": ",".join(map(str, range(20)))}, folds=2, options=dict(FREE)
        )
    text = str(can_it_see(1))
    assert "These are the returns of its best settings, chosen on the same bars." in text
    # Bailey and López de Prado for 20 tries over 10 years; the same sweep again adds no try.
    assert "best of 20 tries without skill would show a Sharpe of about 0.60" in text


def test_not_tested_and_not_readable(walk400: pd.DataFrame, lookahead_scripts: dict) -> None:
    none = str(can_it_see(backtest(walk400, "trades = []")))
    assert "Not tested: this run made no trades." in none
    assert "1.1 years" in none and SURVIVORS in none
    with pytest.raises(BacktestError):
        backtest(walk400, "raise ValueError('broken')")
    broken = str(can_it_see(len(read_rows())))
    assert "Not tested: this run ended with an error." in broken
    assert SURVIVORS in broken
    assert "1.1 years (400 bars), its commission was not recorded." in broken
    assert "not after costs" not in broken
    suspect = str(can_it_see(backtest(walk400, lookahead_scripts["SHIFT"])))
    assert (
        "Not readable: this run may use prices nobody could trade, so its Sharpe says nothing "
        "about an edge."
    ) in suspect
    assert "Look-ahead suspected in this run" in suspect
    assert "The Sharpe range lies" not in suspect


def test_a_strong_edge_in_both_directions() -> None:
    frame = walk(0.002, 1500)
    up = str(can_it_see(backtest(frame, DAILY)))
    down = str(can_it_see(backtest(frame, DAILY, params={"side": "short"})))
    assert re.search(
        r"The Sharpe range lies above 0\. A true Sharpe of 0\.50 would be seen in \d+ of 100 such "
        r"tests\. In short tests, the edges that show are often larger than the true ones\.",
        up,
    )
    assert "The Sharpe range lies below 0." in down
    assert "No edge was seen" not in up + down
    assert "do not agree" not in up + down


def test_two_methods_that_disagree_are_named() -> None:
    # The drift puts the Sharpe between the line and the middle of a range that just holds 0.
    found = can_it_see(backtest(walk(0.00113, 1000)))
    assert read_rows()[0]["readings"]["alphaSharpeLow"] < 0
    assert found.data["sharpe"] > found.data["line"]
    assert "The two methods do not agree here: the Sharpe is close to the line." in str(found)


def test_a_range_that_was_not_computed_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "SHARPE_INTERVAL_MAX_BARS", 100)
    text = str(can_it_see(backtest(walk(n=400))))
    assert "Its Sharpe range was not computed." in text
    assert "No edge was seen" not in text and "range lies" not in text
    assert "A true Sharpe of 0.50 would be seen in" in text


def test_a_few_returns_that_differ_give_no_false_figure(walk400: pd.DataFrame) -> None:
    # One day in the market: about a third of the redraws hold no return that differs.
    text = str(can_it_see(backtest(walk400, 'trades = [{"entry_i": 5, "exit_i": 6}]')))
    assert "not defined in 80 of 100 tests" in text
    assert "nan" not in text and "inf" not in text


def test_a_run_without_figures_says_so(f10: Callable) -> None:
    same = f10(**{f"bar{i}": dict.fromkeys(("open", "high", "low", "close"), 5) for i in range(10)})
    text = str(can_it_see(backtest(same)))
    assert "Its returns are too few or do not vary, so nothing can be read from them." in text


def test_a_monte_carlo_is_read_from_its_base_run(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, DAILY)
    AlphaEngine().montecarlo(DAILY, walk400, runs=20, options={**FREE, "permutations": 0})
    plain, carlo = can_it_see(run).data, can_it_see(2).data
    assert carlo["sharpe"] == pytest.approx(plain["sharpe"])


def test_the_same_run_gives_the_same_text_and_one_row_each_time(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, commission_pct=0.2)
    first, second = can_it_see(run), can_it_see(run)
    assert flat(first) == flat(second)
    assert first.data == second.data
    assert "commission 0.20% a side" in str(first)
    assert str(first).endswith("Recorded as run 2; it adds no try, because it chooses nothing.")
    rows = read_rows()
    assert [(r["kind"], r["variants"]) for r in rows] == [("run", 1), ("look", 0), ("look", 0)]
    assert rows[1]["options"] == {"run": 1, "edge": 0.5}


@pytest.mark.parametrize("kind", [float, np.int64, np.float64])
def test_a_run_number_from_a_table_is_the_same_run(walk400: pd.DataFrame, kind: type) -> None:
    run = backtest(walk400)
    plain, found = can_it_see(run), can_it_see(kind(run))
    assert found.data == plain.data and found.data
    assert flat(found) == flat(plain)
    assert read_rows()[-1]["options"] == {"run": 1, "edge": 0.5}
    assert str(can_it_see(kind(9))) == "There is no run 9. The newest run is 3."


def test_what_cannot_be_read_is_one_sentence(walk400: pd.DataFrame, state: Path) -> None:
    assert "No run is recorded yet" in str(can_it_see(1))
    backtest(walk400)
    can_it_see(1)
    assert str(can_it_see(2)) == "Run 2 keeps no daily returns. Use years= and trades= instead."
    assert str(can_it_see(9)) == "There is no run 9. The newest run is 2."
    next((state / "results").iterdir()).unlink()
    assert "is damaged or missing" in str(can_it_see(1))
    assert len(read_rows()) == 2


def test_the_text_is_short_and_grades_nothing(walk400: pd.DataFrame) -> None:
    for text in (str(can_it_see(backtest(walk400))), str(can_it_see(years=10, trades=40))):
        assert len(text) < 2000
        assert not set(re.findall(r"[a-z]+", text.lower())) & set(FORBIDDEN_WORDS)


def test_the_kind_look_has_a_code_and_words() -> None:
    assert list(KIND_CODES.values()).count(KIND_CODES["look"]) == 1
    assert KIND_WORDS["look"] == "Closer look"
    row = {"run_index": 1, "kind": "look", "market": "SPY|1d", "labels": []}
    assert list(runs_frame([row])["kind"]) == [10]
