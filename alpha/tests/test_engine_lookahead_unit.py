"""The look-ahead check: cut points, its cost, its notes and the promise that it moves no number.

The planted scripts that must be flagged live in `lookahead/test_engine_lookahead.py`. Here: the
cut-point rule, the count of script runs, the skip for a slow script, the note text, a script that
fails on the changed bars, and the count of script runs of the other two calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.lookahead import cut_points
from alpha_terminal.engine.runner import AlphaEngine

OPTIONS = {"commission_pct": 0}
SKIPPED = "Look-ahead check skipped"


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


def run(script: str, frame: pd.DataFrame) -> dict:
    return AlphaEngine().run(script, frame, "T", "1d", dict(OPTIONS)).stats


def test_cut_points_are_spread_over_the_distinct_entry_bars() -> None:
    assert cut_points([5, 5, 9, 20, 31], 3) == [5, 9, 31]


def test_cut_points_take_every_bar_when_there_are_fewer_than_asked() -> None:
    assert cut_points([3], 8) == [3]
    assert cut_points([1, 2, 7], 8) == [1, 2, 7]


def test_cut_points_are_empty_without_entries_or_without_a_count() -> None:
    assert cut_points([], 8) == []
    assert cut_points([1, 2], 0) == []


def test_a_run_runs_the_script_once_and_then_twice_for_each_cut_point(
    walk400, lookahead_scripts, state, executions
) -> None:
    stats = run(lookahead_scripts["CLEAN"], walk400)
    assert stats["alphaLookaheadChecked"] == 8
    assert stats["alphaLookaheadReruns"] == 16
    assert len(executions) == 1 + 2 * stats["alphaLookaheadChecked"] == 17


# Sold at the open (100), at the close (99.5), inside the bar near the close (99.6) and far over it
# (100.7); a short that is covered far under the close (99.1) is a fifth kind.
@pytest.mark.parametrize("entries", [1, 2, 3, 6])
@pytest.mark.parametrize("kinds", [4, 5])
def test_each_kind_of_exit_gets_a_cut_and_no_more_reruns(
    state, executions, entries: int, kinds: int
) -> None:
    days = pd.bdate_range("2025-05-01", periods=100).as_unit("s").asi8
    frame = pd.DataFrame({"ts": days, "open": 100.0, "high": 101.0, "low": 99.0, "close": 99.5})
    script = f"""prices = [100.0, 99.5, 99.6, 100.7, 99.1][:{kinds}]
trades = [{{"entry_i": 5 + 5 * (n % {entries}), "exit_i": 50 + n, "exit_price": prices[n % {kinds}],
           "dir": "short" if n % {kinds} == 4 else "long"}} for n in range(30)]"""
    stats = run(script, frame.assign(volume=1000))
    assert stats["alphaLookaheadChecked"] == min(entries, 8 - kinds) + kinds
    assert stats["alphaLookaheadReruns"] <= 16
    assert len(executions) == 1 + stats["alphaLookaheadReruns"]


def test_a_slow_first_run_skips_the_check_and_says_so(
    walk400, lookahead_scripts, state, executions, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("alpha_terminal.engine.lookahead.SKIP_AFTER_SECONDS", 0.0)
    stats = run(lookahead_scripts["CLEAN"], walk400)
    assert stats["alphaLookaheadChecked"] == 0
    assert stats["alphaLookaheadReruns"] == 0
    assert len(executions) == 1
    assert SKIPPED in stats["alphaNotes"]
    assert "reruns it 16 times" in stats["alphaNotes"]


def test_the_flag_note_says_to_check_the_script_not_that_it_cheats(
    walk400, lookahead_scripts, state
) -> None:
    stats = run(lookahead_scripts["SHIFT"], walk400)
    assert stats["alphaLookaheadFlags"] >= 1
    assert (
        "may read future bars; a stop or limit order inside the bar, a purchase at the same close "
        "that the rule reads, or unseeded random numbers can also cause this" in stats["alphaNotes"]
    )
    assert (
        "changed when later bars, or that bar's high, low, close and volume, were changed."
        in stats["alphaNotes"]
    )
    assert "not evidence" not in stats["alphaNotes"]


def test_a_run_without_trades_has_no_cut_point(walk400, state) -> None:
    stats = run("trades = []", walk400)
    assert stats["alphaLookaheadChecked"] == 0
    assert stats["alphaLookaheadFlags"] == 0
    assert SKIPPED not in stats["alphaNotes"]


def test_the_check_changes_no_number(
    walk400, lookahead_scripts, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two state folders: a second look at the same market would move the trial count by itself.
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "checked"))
    checked = run(lookahead_scripts["CLEAN"], walk400)
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "skipped"))
    monkeypatch.setattr("alpha_terminal.engine.lookahead.SKIP_AFTER_SECONDS", 0.0)
    skipped = run(lookahead_scripts["CLEAN"], walk400)

    assert checked["alphaLookaheadChecked"] == 8 and skipped["alphaLookaheadChecked"] == 0

    def numbers(stats: dict) -> dict:
        return {
            k: v
            for k, v in stats.items()
            if isinstance(v, int | float)
            and not k.startswith("alphaLookahead")
            and k != "alphaRunId"
        }

    assert numbers(checked).keys() == numbers(skipped).keys()
    for key, value in numbers(checked).items():
        assert value == pytest.approx(numbers(skipped)[key], nan_ok=True), key


def test_monte_carlo_checks_its_base_run(walk400, lookahead_scripts, state, executions) -> None:
    answer = AlphaEngine().montecarlo(
        lookahead_scripts["CLEAN"],
        walk400,
        runs=20,
        seed=1,
        options={"commission_pct": 0, "permutations": 0},
    )
    assert len(executions) == 17
    assert answer["alphaLookaheadChecked"] == 8
    assert answer["alphaLookaheadFlags"] == 0


def test_walk_forward_checks_its_best_variant_and_says_so(walk400, state, executions) -> None:
    script = 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
    answer = AlphaEngine().walkforward(
        script, walk400, {"k": "1,2"}, folds=2, options={"commission_pct": 0}
    )
    # Each variant runs once over the whole window, whatever the number of folds. The best one runs
    # once more, and then four times for its one entry bar and four times for its one exit bar: a
    # bar that has no other beside it is checked on both pairs of copies.
    assert len(executions) == 11
    assert "Look-ahead was checked on one variant, the best over all bars" in answer["alphaNotes"]


def test_a_rerun_that_fails_is_counted_as_an_error_not_as_a_flag(
    walk400, lookahead_scripts, state
) -> None:
    # Fails on the copy with the high later prices; the rest is the clean script.
    script = (
        "if df.open.max() > 1000:\n    raise ValueError('too high')\n" + lookahead_scripts["CLEAN"]
    )
    stats = run(script, walk400)
    assert stats["alphaLookaheadErrors"] >= 1
    assert stats["alphaLookaheadFlags"] == 0
    assert stats["alphaLookaheadChecked"] == 8


_CROSS = """
trades = []; e = None
for i in range(20, len(fast) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None
"""
_AVERAGES = (
    "fast = df.close.rolling(5).mean().to_numpy(); slow = df.close.rolling(20).mean().to_numpy()\n"
)
# Clean scripts that change the frame they were given: the check must not depend on `df` staying
# as it came in, and the result must come back as it does without the check.
_CHANGES_DF = {
    "date index": 'import pandas as pd\ndf.index = pd.to_datetime(df.ts, unit="s")\n',
    "set_index": (
        'import pandas as pd\ndf["date"] = pd.to_datetime(df.ts, unit="s")\n'
        'df.set_index("date", inplace=True)\n'
    ),
    "dropna": 'df["f"] = df.close.rolling(5).mean()\ndf["s"] = df.close.rolling(20).mean()\n'
    "df.dropna(inplace=True)\n"
    "fast = df.f.to_numpy(); slow = df.s.to_numpy()\n",
}


@pytest.mark.parametrize("name", list(_CHANGES_DF))
def test_a_clean_script_that_changes_df_is_not_flagged_and_still_returns(
    walk400, state, name: str
) -> None:
    changes = _CHANGES_DF[name]
    head = _AVERAGES if name != "dropna" else ""
    stats = run(head + changes + _CROSS, walk400)
    assert stats["alphaLookaheadChecked"] == 8
    assert stats["alphaLookaheadFlags"] == 0
    assert stats["alphaLookaheadErrors"] == 0
    assert stats["alphaLookaheadFirstBar"] == ""


def test_a_rerun_that_cannot_read_its_trades_is_an_error_not_a_crash(
    walk400, lookahead_scripts, state
) -> None:
    # Leaves a NaN exit bar only on the copy with the high later prices: their reader raises
    # ValueError.
    script = (
        lookahead_scripts["CLEAN"]
        + "\nif df.open.max() > 1000:\n    trades = [{'entry_i': 1, 'exit_i': float('nan')}]\n"
    )
    stats = run(script, walk400)
    assert stats["alphaLookaheadErrors"] >= 1
    assert stats["alphaLookaheadFlags"] == 0


def test_a_clean_script_on_whole_number_prices_still_returns(
    walk400, lookahead_scripts, state
) -> None:
    # Hiding a bar writes its float open into high, low and close; whole-number columns must not
    # make that raise and lose the result.
    frame = walk400.copy()
    for column in ("high", "low", "close"):
        frame[column] = frame[column].round().astype("int64")
    stats = run(lookahead_scripts["CLEAN"], frame)
    assert stats["alphaLookaheadChecked"] >= 1
    assert stats["alphaLookaheadErrors"] == 0


def test_a_rerun_that_float32_prices_cannot_hold_still_returns(
    walk400, lookahead_scripts, state
) -> None:
    frame = walk400.copy()
    frame["close"] = frame["close"].astype("float32")
    stats = run(lookahead_scripts["CLEAN"], frame)
    assert stats["alphaLookaheadChecked"] >= 1
    assert stats["alphaLookaheadErrors"] == 0


@pytest.mark.parametrize("guard", ["raise SystemExit('too high')", "import sys; sys.exit(1)"])
def test_a_guard_on_the_bars_that_exits_is_an_error_not_a_crash(
    walk400, lookahead_scripts, state, guard: str
) -> None:
    script = f"if df.open.max() > 1000:\n    {guard}\n" + lookahead_scripts["CLEAN"]
    stats = run(script, walk400)
    assert stats["alphaLookaheadErrors"] >= 1
    assert stats["alphaLookaheadFlags"] == 0


def test_an_infinite_bar_number_on_a_rerun_is_an_error_not_a_crash(
    walk400, lookahead_scripts, state
) -> None:
    script = (
        lookahead_scripts["CLEAN"]
        + "\nif df.open.max() > 1000:\n    trades = [{'entry_i': 1, 'exit_i': float('inf')}]\n"
    )
    stats = run(script, walk400)
    assert stats["alphaLookaheadErrors"] >= 1
    assert stats["alphaLookaheadFlags"] == 0


# Two entries on one bar with unequal sizes. Each exit waits for a close, so after the cut bar the
# order of the two exits can swap; the entries themselves are clean, since the exit rule reads the
# entry bar's close only after that close is known.
_TWO_SIZES = """
trades = []
for b in range(20, len(df) - 10, 25):
    long_wait = 3 if df.close[b] > df.open[b] else 6
    trades.append({"entry_i": b, "exit_i": b + long_wait, "qty": 2.0})
    trades.append({"entry_i": b, "exit_i": b + 5, "qty": 1.0})
"""


def test_two_entries_of_unequal_size_on_one_bar_are_not_flagged_when_their_exits_swap(
    walk400, state
) -> None:
    stats = run(_TWO_SIZES, walk400)
    assert stats["alphaLookaheadChecked"] == 8
    assert stats["alphaLookaheadFlags"] == 0
    assert stats["alphaLookaheadErrors"] == 0


# A correct lag of a side dataset, written in place. Their map hands out the same frame to every
# run, so the reruns must be given the frame as the script first read it.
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
def test_a_side_dataset_the_script_edits_in_place_is_given_unedited_to_each_rerun(
    walk400, state, tmp_path: Path, script: str
) -> None:
    values = np.random.default_rng(3).normal(0, 1, len(walk400))
    path = tmp_path / "side.csv"
    pd.DataFrame({"time": walk400["ts"] * 1000, "value": values}).to_csv(path, index=False)
    result = AlphaEngine().run(
        script, walk400, "T", "1d", dict(OPTIONS), data_files={"SIDE": str(path)}
    )
    stats = result.stats
    assert stats["alphaLookaheadChecked"] == 8
    assert stats["alphaLookaheadFlags"] == 0
    assert stats["alphaLookaheadErrors"] == 0
    assert "Side datasets were not cut for the look-ahead check." in stats["alphaNotes"]
