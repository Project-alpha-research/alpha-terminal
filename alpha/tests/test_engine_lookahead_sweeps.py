"""The look-ahead check inside a Monte Carlo and a walk-forward: what it finds, says and costs.

Each case calls the engine as the page does and reads the answer, the ledger row, or the number of
script runs. The expected counts are worked out by hand: a check is two reruns at each of up to 8
cut points, a Monte Carlo runs its script once before that, and a walk-forward runs each variant
once and then the best one once more.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.contract import BacktestError

SAME_BAR = (
    'hold = int(params.get("hold", 1))\n'
    'trades = [{"entry_i": i, "exit_i": i + hold} '
    "for i in range(1, len(df) - hold) if df.close[i] > df.open[i]]"
)
KEYS = ("Checked", "Reruns", "Flags", "FirstBar", "Errors")
# Six cut points are entries, and each reads its own close. The two at exits find nothing: this
# script sells after a fixed number of bars.
FOUND = {"Checked": 8, "Reruns": 16, "Flags": 6, "FirstBar": "2010-01-02 00:00", "Errors": 0}
NOT_MADE = {"Checked": 0, "Reruns": 0, "Flags": 0, "FirstBar": "", "Errors": 0}
LOOKAHEAD = "alpha_terminal.engine.lookahead"
ONE_VARIANT = (
    "Look-ahead was checked on one variant, the best over all bars (fast=5). "
    "The other variants were not checked."
)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def executions(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry per script run, whoever asks for it."""
    seen: list[int] = []
    original = AlphaEngine._execute

    def counting(self, script, df, params, datasets, timeout=120.0):
        seen.append(len(df))
        return original(self, script, df, params, datasets, timeout)

    monkeypatch.setattr(AlphaEngine, "_execute", counting)
    return seen


@pytest.fixture
def clean(lookahead_scripts: dict[str, str]) -> str:
    return lookahead_scripts["CLEAN"].replace(
        "rolling(5)", 'rolling(int(params.get("fast", 5)))', 1
    )


def monte_carlo(script: str, frame: pd.DataFrame, permutations: int = 0) -> dict:
    options = {"commission_pct": 0, "permutations": permutations}
    return AlphaEngine().montecarlo(script, frame, runs=20, seed=1, options=options)


def walk_forward(script: str, frame: pd.DataFrame, grid: dict[str, str] | None = None) -> dict:
    grid = grid or ({"hold": "1,2"} if "hold" in script else {"fast": "5,8"})
    return AlphaEngine().walkforward(script, frame, grid, folds=2, options={"commission_pct": 0})


BOTH = pytest.mark.parametrize("call", [monte_carlo, walk_forward], ids=["montecarlo", "walk"])


def looked(answer: dict) -> dict:
    return {key: answer.get(f"alphaLookahead{key}") for key in KEYS}


@pytest.mark.parametrize(
    ("call", "script_runs"), [(monte_carlo, 17), (walk_forward, 19)], ids=["montecarlo", "walk"]
)
def test_a_script_that_fills_at_the_open_of_the_bar_it_read_is_flagged(
    walk400, executions, call: Callable, script_runs: int
) -> None:
    answer = call(SAME_BAR, walk400)
    assert looked(answer) == FOUND
    assert "Look-ahead suspected" in answer["alphaNotes"]
    assert len(executions) == script_runs
    (row,) = read_rows()
    assert "lookahead-suspected" in row["labels"]
    assert row["readings"]["alphaLookaheadFlags"] == 6


@BOTH
def test_a_clean_script_is_not_flagged(walk400, clean: str, call: Callable) -> None:
    answer = call(clean, walk400)
    assert looked(answer) == {**FOUND, "Flags": 0, "FirstBar": ""}
    assert "lookahead-suspected" not in read_rows()[-1]["labels"]


def test_a_walk_forward_names_the_variant_it_checked(walk400, clean: str) -> None:
    assert ONE_VARIANT in walk_forward(clean, walk400)["alphaNotes"]


def test_a_walk_forward_of_one_variant_does_not_speak_of_others(walk400, clean: str) -> None:
    notes = walk_forward(clean, walk400, {"fast": "5"})["alphaNotes"]
    assert "Look-ahead was checked on the one variant that was run." in notes
    assert "other variants" not in notes


@BOTH
@pytest.mark.parametrize("limit", ["SKIP_AFTER_SECONDS", "CALL_SECONDS"])
def test_a_script_that_takes_too_long_is_not_checked_and_the_answer_says_so(
    walk400, executions, monkeypatch: pytest.MonkeyPatch, call: Callable, limit: str
) -> None:
    monkeypatch.setattr(f"{LOOKAHEAD}.{limit}", 0.0)
    answer = call(SAME_BAR, walk400)
    assert looked(answer) == NOT_MADE
    assert "not checked for look-ahead" in answer["alphaNotes"]
    assert "Look-ahead was checked" not in answer["alphaNotes"]
    # No run was added: a call that fits the assistant's wait today still fits.
    assert len(executions) == (1 if call is monte_carlo else 2)


def test_the_permutations_that_follow_count_in_the_time_limit(
    walk400, clean: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter(range(10_000))
    # Each reading of the clock is one second later, so every script run takes 1 s.
    clock = SimpleNamespace(monotonic=lambda: float(next(ticks)))
    monkeypatch.setattr("alpha_terminal.engine.runner.time", clock)
    monkeypatch.setattr(f"{LOOKAHEAD}.CALL_SECONDS", 20.0)
    assert looked(monte_carlo(clean, walk400, permutations=3))["Checked"] == 8  # 1 + 16 + 3
    skipped = monte_carlo(clean, walk400, permutations=4)
    assert looked(skipped) == NOT_MADE
    assert (
        "Look-ahead check skipped: this call took 1 s so far and the check would add 16 s. "
        "This call is not checked for look-ahead."
    ) in skipped["alphaNotes"]


def test_the_time_a_walk_forward_already_used_counts_in_the_time_limit(
    walk400, clean: str, executions, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The clock moves only with a script run, 1 s each: the two variants of the grid use 2 s.
    clock = SimpleNamespace(monotonic=lambda: float(len(executions)))
    monkeypatch.setattr("alpha_terminal.engine.runner.time", clock)
    monkeypatch.setattr(f"{LOOKAHEAD}.CALL_SECONDS", 19.0)
    assert looked(walk_forward(clean, walk400))["Checked"] == 8  # 2 + 1 + 16
    # The 17 runs of the check alone would still fit here.
    monkeypatch.setattr(f"{LOOKAHEAD}.CALL_SECONDS", 18.0)
    skipped = walk_forward(clean, walk400)
    assert looked(skipped) == NOT_MADE
    assert (
        "Look-ahead check skipped: this call took 2 s so far and the check would add 17 s. "
        "This call is not checked for look-ahead."
    ) in skipped["alphaNotes"]


def test_a_plain_run_has_no_call_limit(
    walk400, clean: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{LOOKAHEAD}.CALL_SECONDS", 0.0)
    result = AlphaEngine().run(clean, walk400, "T", "1d", {"commission_pct": 0})
    assert result.stats["alphaLookaheadChecked"] == 8


@BOTH
def test_the_check_moves_no_other_figure(
    walk400, clean: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: Callable
) -> None:
    def answer_and_row(folder: str) -> tuple[dict, dict]:
        # A folder for each: a second look at the same market would move the trial count by itself.
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / folder))
        answer = call(clean, walk400)
        return answer, read_rows()[-1]

    checked, checked_row = answer_and_row("checked")
    monkeypatch.setattr(f"{LOOKAHEAD}.SKIP_AFTER_SECONDS", 0.0)
    skipped, skipped_row = answer_and_row("skipped")
    assert (checked["alphaLookaheadChecked"], skipped["alphaLookaheadChecked"]) == (8, 0)

    def figures(answer: dict) -> dict:
        return {
            k: json.dumps(v)  # as text: a nan never equals itself
            for k, v in answer.items()
            if not k.startswith("alphaLookahead") and k not in ("alphaNotes", "alphaRunId")
        }

    assert {"alphaDeflatedSharpe", "alphaSharpeLow"} <= figures(checked).keys()
    assert figures(checked) == figures(skipped)
    assert checked_row["result_sha256"] == skipped_row["result_sha256"] is not None
    assert checked_row["variant_sharpes"] == skipped_row["variant_sharpes"]


def test_the_readings_of_a_walk_forward_stay_those_of_its_own_runs_when_the_last_run_differs(
    walk400, clean: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run made for the check gives other trades here, and no figure may take them up."""
    original = AlphaEngine._execute
    runs: list[int] = []

    def drifting(self, script, df, params, datasets, timeout=120.0):
        raw, plots = original(self, script, df, params, datasets, timeout)
        runs.append(1)
        return (raw[:3] if len(runs) == 3 else raw), plots

    plain = walk_forward(clean, walk400)
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "drifting"))
    monkeypatch.setattr(AlphaEngine, "_execute", drifting)
    drifted = walk_forward(clean, walk400)
    assert len(runs) > 3
    for key in ("alphaDeflatedSharpe", "alphaProbSharpePositive", "alphaSharpeLow"):
        assert drifted[key] == plain[key], key


def test_a_walk_forward_whose_last_run_fails_keeps_its_result(
    walk400, clean: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = walk_forward(clean, walk400)
    original = AlphaEngine._execute
    runs: list[int] = []

    def failing(self, script, df, params, datasets, timeout=120.0):
        runs.append(1)
        if len(runs) == 3:
            raise BacktestError("the third run broke")
        return original(self, script, df, params, datasets, timeout)

    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "failing"))
    monkeypatch.setattr(AlphaEngine, "_execute", failing)
    answer = walk_forward(clean, walk400)
    assert looked(answer) == NOT_MADE
    assert "the third run broke" in answer["alphaNotes"]
    assert "This call is not checked for look-ahead." in answer["alphaNotes"]
    for key in ("totalOosNetProfit", "alphaDeflatedSharpe", "alphaSharpeLow"):
        assert answer[key] == plain[key], key


@BOTH
def test_changing_bars_after_the_cut_points_changes_no_answer_of_the_check(
    walk400, call: Callable
) -> None:
    # Every entry, and so every cut point, lies before bar 200; the last exit is on bar 201.
    script = SAME_BAR.replace("len(df) - hold)", "200)")
    changed = walk400.copy()
    later = changed.index >= 210
    for column in ("open", "high", "low", "close"):
        changed.loc[later, column] *= 1.5
    before, after = looked(call(script, walk400)), looked(call(script, changed))
    assert before == after
    assert before["Checked"] == 8 and before["Flags"] > 0
