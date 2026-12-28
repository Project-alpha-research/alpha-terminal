"""The checks that ask where a test's return comes from, and the Sharpe range on every answer.

Each expected value comes from a plain formula written here (the paper's, or arithmetic on the
literal numbers), never from `alpha_terminal.engine.checks` or `alpha_validation`, so the carried
code does not grade itself.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal.engine import ENGINE_VERSION, checks
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.ideas import group_ideas
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.words import FORBIDDEN_WORDS

from alpha_core import DataError

S = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8}]'
PIN = "# run: AAPL 1d\n"
R = np.random.default_rng(3).normal(0.001, 0.01, 750)
NOT_COMPUTED = "The Sharpe range is not computed"


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def plain_kit(r, bpy, conf=0.95):
    r = np.asarray(r, float)
    n = r.size
    m = r.mean()
    d = r - m
    sr = m / r.std(ddof=1)
    g3 = (d**3).mean() / (d**2).mean() ** 1.5
    g4 = (d**4).mean() / (d**2).mean() ** 2
    v = 1 - g3 * sr + (g4 - 1) / 4 * sr * sr
    z = statistics.NormalDist().inv_cdf(conf)
    bars = math.ceil(1 + v * (z / sr) ** 2) if sr > 0 else None
    return math.sqrt(v / (n - 1)) * math.sqrt(bpy), bars


def texts(blocks: list[dict]) -> list[str]:
    """Every line of the page; the equity line has no text."""
    return [line for b in blocks for line in b.get("text", "").split("\n")]


def test_1_the_kit_follows_the_papers_formula() -> None:
    kit = checks.sharpe_kit(R, 252)
    se, bars = plain_kit(R, 252)
    assert kit["se_annual"] == pytest.approx(se, rel=1e-12)
    assert kit["min_bars"] == bars
    assert isinstance(kit["min_bars"], int)
    assert kit["min_years"] == pytest.approx(bars / 252, rel=1e-12)


def test_2_a_losing_series_has_no_track_record_needed() -> None:
    kit = checks.sharpe_kit(-R, 252)
    assert kit["min_bars"] is None
    assert kit["min_years"] is None
    assert kit["se_annual"] == pytest.approx(plain_kit(-R, 252)[0], rel=1e-12)


def test_3_a_series_that_cannot_be_read_is_a_data_error() -> None:
    with pytest.raises(DataError):
        checks.sharpe_kit(np.full(5, 0.01), 252)
    with pytest.raises(DataError):
        checks.sharpe_kit(np.array([0.01, 0.02]), 252)
    with pytest.raises(DataError):
        checks.sharpe_kit(np.array([0.01, np.nan, 0.02, 0.03]), 252)
    with pytest.raises(DataError):
        checks.sharpe_interval(R, 0)


def test_4_the_sharpe_range_repeats_and_holds_the_measured_sharpe() -> None:
    first = checks.sharpe_interval(R, 252)
    assert first == checks.sharpe_interval(R, 252)
    measured = R.mean() / R.std(ddof=1) * math.sqrt(252)
    assert first is not None
    lower, upper = first
    assert lower < measured < upper
    assert checks.sharpe_interval(np.full(30, 0.01), 252) is None
    assert checks.sharpe_interval(np.array([0.01, 0.02]), 252) is None


def test_5_streaks_count_the_runs_of_wins_and_losses() -> None:
    found = checks.trade_streaks([1, -1, 1, -1, 1, -1])
    assert found is not None
    assert found["runs"] == 6
    assert found["expected"] == 1 + 2 * 3 * 3 / 6 == 4.0
    assert 0 < found["p"] < 1
    assert found["z"] > 0  # more runs than expected: they alternate


def test_6_streaks_are_undefined_without_both_wins_and_losses() -> None:
    assert checks.trade_streaks([1, 2]) is None
    assert checks.trade_streaks([1, 1, 1]) is None


def test_7_concentration_shares_the_profit_of_the_best_tenth() -> None:
    found = checks.concentration([10, -2, 3, 1, 8, -4, 2, 2, 1, 3, 6])
    assert found == {
        "trades": 11,
        "top": 2,
        "top_share": pytest.approx(18 / 30),
        "without_best": 20,
    }
    # 30 trades: a tenth is exactly 3, never 4, whatever the float product 0.1 * 30 gives.
    assert checks.concentration([1.0] * 30)["top"] == 3  # type: ignore[index]
    assert checks.concentration([1.0] * 70)["top"] == 7  # type: ignore[index]


def test_8_concentration_is_undefined_without_a_net_profit() -> None:
    assert checks.concentration([-1, -2]) is None
    assert checks.concentration([]) is None
    assert checks.concentration([2, -2]) is None


def test_9_break_even_cost_scales_the_rate() -> None:
    assert checks.break_even_cost(net=100, cost_total=50, cost_pct=0.10) == pytest.approx(0.3)


def test_10_break_even_cost_is_undefined_without_costs_or_profit() -> None:
    assert checks.break_even_cost(100, 0, 0.1) is None
    assert checks.break_even_cost(-80, 50, 0.1) is None


def test_11_every_answer_has_the_range_and_no_deep_view_reading(f10) -> None:
    stats = AlphaEngine().run(PIN + S, f10(), "T", "1d").stats
    assert stats["alphaSharpeLow"] <= stats["alphaSharpeHigh"]
    assert "alphaSharpeStdErr" not in stats
    assert "alphaMinTrackBars" not in stats
    json.dumps(stats, allow_nan=False)


def test_12_returns_that_do_not_vary_show_no_range_and_say_so(f10) -> None:
    stats = AlphaEngine().run(PIN + "trades = []", f10(), "T", "1d").stats
    assert (stats["alphaSharpeLow"], stats["alphaSharpeHigh"]) == (None, None)
    assert NOT_COMPUTED in stats["alphaNotes"]
    assert "It is shown as not defined." in stats["alphaNotes"]
    json.dumps(stats, allow_nan=False)
    rows = list(group_ideas(read_rows()).values())[0]
    assert rows[0]["readings"]["alphaSharpeLow"] is None
    shown = texts(idea_document("idea", rows))
    assert ["Sharpe range, high end", "not defined"] in [re.split(r" {2,}", t) for t in shown]
    assert not [t for t in shown if t.startswith("Sharpe range (95% block-bootstrap interval):")]
    assert "Cannot be told apart from no edge." not in shown
    for value in stats.values():
        if isinstance(value, float):
            assert math.isfinite(value)


def test_13_the_page_has_the_range_line_and_the_checks(f10) -> None:
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    rows = read_rows()
    shown = texts(idea_document("idea", list(group_ideas(rows).values())[0]))
    assert any(t.startswith("Sharpe range (95% block-bootstrap interval):") for t in shown)
    assert "Checks" in shown
    for start in (
        "Standard error of the yearly Sharpe:",
        "Track record needed:",
        "Trade streaks:",
        "Profit concentration:",
        "Break-even cost:",
    ):
        assert len([t for t in shown if t.startswith(start)]) == 1, start
    whole = re.compile(r"\b(?:" + "|".join(FORBIDDEN_WORDS) + r")\b", re.IGNORECASE)
    assert not [t for t in shown if whole.search(t)]


def test_15_the_row_names_the_engine_version(f10) -> None:
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    assert [row["engine_version"] for row in read_rows()] == [ENGINE_VERSION]


def test_16_a_range_that_cannot_be_found_is_a_note_and_no_number(
    f10, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unstable(*args, **kwargs):
        raise DataError("BCa adjustment unstable")

    monkeypatch.setattr(checks, "block_bootstrap_ci", unstable)
    stats = AlphaEngine().run(PIN + S, f10(), "T", "1d").stats
    assert (stats["alphaSharpeLow"], stats["alphaSharpeHigh"]) == (None, None)
    assert (
        "The Sharpe range is not computed (BCa adjustment unstable); it is shown as not defined."
        in stats["alphaNotes"]
    )


def test_17_a_long_run_skips_the_range_without_calling_the_bootstrap(
    f10, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = checks.block_bootstrap_ci
    monkeypatch.setattr(
        checks, "block_bootstrap_ci", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    monkeypatch.setattr(checks, "SHARPE_INTERVAL_MAX_BARS", 5)
    stats = AlphaEngine().run(PIN + S, f10(), "T", "1d").stats
    assert (stats["alphaSharpeLow"], stats["alphaSharpeHigh"]) == (None, None)
    assert "not computed above 5 returns" in stats["alphaNotes"]
    assert "It is shown as not defined." in stats["alphaNotes"]
    assert calls == []


def test_18_a_kit_with_no_variance_is_undefined_in_every_value(
    f10, monkeypatch: pytest.MonkeyPatch
) -> None:
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    rows = list(group_ideas(read_rows()).values())[0]
    monkeypatch.setattr(checks, "moments", lambda r: (2.0, 3.0, 1.0))  # v = 1 - 3 * 2 = -5
    assert checks.sharpe_kit(R, 252) == {"se_annual": None, "min_bars": None, "min_years": None}
    shown = texts(idea_document("idea", rows))
    assert "Standard error of the yearly Sharpe: not defined for this run." in shown
    assert "Track record needed: not defined for this run." in shown
    assert not [t for t in shown if "not above 0" in t]
