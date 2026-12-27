"""`how_bad`: how deep and how long a fall could get, in three families of redrawn paths.

The fall figures are checked against numbers worked out by hand. The fat tails and the calm and
wild stretches are planted in made-up returns, so each family is asked for the thing it must keep.
"""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import how_bad as module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.montecarlo import CHUNK_CELLS
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.how_bad import calm_or_wild, draw, how_bad, longest_below_high
from alpha_terminal.reports.words import FORBIDDEN_WORDS

from alpha_validation import path_montecarlo

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
SIX = [0.20, -0.25, 1 / 9, 0.30, 0.0, -0.10]  # falls 25% and 16.7%, then a new high, then 10%


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def bars(returns: np.ndarray) -> pd.DataFrame:
    """Daily bars from 2010-01-01 that close with these returns; each opens at the close before."""
    close = 100 * np.cumprod(1 + np.r_[0.0, returns])
    open_ = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(len(close)) * 86400,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": 1e3,
        }
    )


def backtest(frame: pd.DataFrame, script: str = HOLD, **options: object) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": 0, **options})
    return len(read_rows())


def flat(reading: object) -> str:
    """The text without its last line, which holds the number of the look's own ledger row."""
    return str(reading).rsplit("\n", 1)[0]


def fat(seed: int = 3) -> np.ndarray:
    drawn = np.random.default_rng(seed).standard_t(5, 2520)
    return drawn * 0.01 * np.sqrt(3 / 5) + 0.0003


def planted(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """2,520 returns that change every 60 bars between calm (0.5%) and wild (2.0%), and which."""
    wild = np.arange(2520) // 60 % 2
    noise = np.random.default_rng(seed).normal(0, 1, 2520)
    return noise * np.where(wild == 1, 0.02, 0.005), wild


def test_the_time_below_a_high_by_hand() -> None:
    paths = np.array([SIX, [-0.01] * 6, [0.0] * 6, [0.01] * 6])
    assert longest_below_high(paths).tolist() == [2, 6, 0, 0]


def test_the_runs_own_fall_and_time_stand_in_the_first_row() -> None:
    # The run leaves at the open of the last bar, so that bar adds a return of 0.
    run = backtest(bars(np.array([*SIX, 0.0])))
    found = how_bad(run)
    assert found.data["own"]["worst_fall"] == pytest.approx(0.25)
    # The last fall lasts two bars as well: the bar of -10% and the flat bar after it.
    assert found.data["own"]["bars_below_high"] == 2
    first = str(found).split("\n")[2]
    assert first.startswith("This run") and "25.0%" in first
    assert "not after costs" in str(found)


def test_a_year_below_a_high_is_twelve_months() -> None:
    # One rise, then 365 daily bars that never come back to it.
    found = how_bad(backtest(bars(np.array([0.10, -0.20, *[0.0] * 364]))), paths=100)
    assert found.data["own"]["bars_below_high"] == 365
    assert re.search(r"^This run +20\.0% +12\.0", str(found), re.M)


def test_an_account_that_owes_money_fell_by_all_of_it() -> None:
    # 200,000 held with an account of 100,000: a fall of 60% leaves a debt of 20,000.
    script = 'trades = [{"entry_i": 0, "exit_i": 32, "qty": 2000}]'
    found = how_bad(backtest(bars(np.array([*[0.0] * 30, -0.6, 0.0])), script))
    assert found.data["own"]["worst_fall"] == 1.0


def test_the_bar_of_a_hundred_is_read_from_the_first_chunk_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "CHUNK_CELLS", 3 * 102)  # three paths of 101 bars at a time
    ladder = np.arange(-20, 81) / 1000  # -2.0% to 8.0% in steps of 0.1%, mean 3.0%

    def make(count: int, chunk: int) -> np.ndarray:
        return np.tile(ladder, (count, 1)) if chunk == 0 else np.full((count, 101), 0.5)

    found = module._falls(make, 101, 6, 0.3)
    assert found.tail == pytest.approx(0.019)  # one bar in a hundred lies below -1.9%
    deviation = np.sqrt((101**2 - 1) / 12 * 303 / 302) / 1000  # of 303 even steps
    assert found.bell == pytest.approx(2.326 * deviation - 0.03)


def test_fat_tails_lose_more_in_one_bar_of_a_hundred_than_a_bell_curve() -> None:
    found = how_bad(backtest(bars(fat())))
    one = found.data["one_bar_in_100"]
    assert one["fat_tails"] > 1.05 * one["bell_curve"] > 0
    shown = f"loses more than {one['fat_tails']:.2%}; with a bell curve of the same average and"
    assert shown in str(found)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_labels_find_the_planted_wild_stretches(seed: int) -> None:
    returns, wild = planted(seed)
    label = calm_or_wild(bars(returns)["close"])
    assert label.iloc[:80].isna().all()
    late = label.iloc[201:].to_numpy()  # bar i + 1 of the frame carries return i
    assert np.mean(late == wild[200:]) > 0.75


def test_calm_or_wild_paths_keep_their_wild_stretches() -> None:
    returns, _ = planted(1)
    label = calm_or_wild(bars(returns)["close"]).to_numpy()[1:]

    def middle(paths: np.ndarray) -> float:
        rolled = np.lib.stride_tricks.sliding_window_view(paths, 60, axis=1)[:, ::5]
        return float(np.median(rolled.std(axis=2, ddof=1).max(axis=1)))

    ours = draw("calm-or-wild", returns, label, 300, seed=5)
    alone = path_montecarlo.empirical_return_paths(returns, n_paths=300, seed=5)
    assert ours.shape == alone.shape == (300, 2520)
    assert middle(ours) > middle(alone)


@pytest.mark.parametrize("t", [100, 250, 399])
def test_a_label_uses_only_the_bars_before_it(walk400: pd.DataFrame, t: int) -> None:
    close = walk400["close"]
    changed = close.copy()
    changed.iloc[t:] *= np.linspace(1.5, 4.0, len(close) - t)
    before, after = calm_or_wild(close), calm_or_wild(changed)
    pd.testing.assert_series_equal(before.iloc[: t + 1], after.iloc[: t + 1])


def test_labels_stand_on_the_bar_of_the_return_when_the_script_drops_rows(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    original = module.regime_switching_return_paths

    def recorder(returns, states, **rest):
        asked.append((np.array(returns), np.array(states)))
        return original(returns, states, **rest)

    monkeypatch.setattr(module, "regime_switching_return_paths", recorder)
    script = 'df["m"] = df.close.rolling(50).mean()\ndf.dropna(inplace=True)\n' + HOLD
    run = backtest(walk400, script)
    how_bad(run, paths=100)
    close = walk400["close"]
    label = calm_or_wild(close)
    returns, states = asked[0]
    # The frame of the script starts at bar 49; the first labelled return is the one into bar 80.
    wanted = close.pct_change()[80:399].to_numpy()
    assert returns[: len(wanted)] == pytest.approx(wanted, abs=1e-9)
    assert states.tolist() == label[80:].tolist()


def test_a_run_without_trades_falls_nowhere_and_names_what_cannot_be_made(walk400) -> None:
    found = how_bad(backtest(walk400, "trades = []"))
    made = found.data["families"]
    assert set(made) == {"blocks", "calm-or-wild"}
    for family in made.values():
        assert family["worst_fall"] == [0, 0, 0]
        assert family["bars_below_high"] == [0, 0, 0]
        assert family["share_reached"] == 0
    assert "Fat tails: not made, because the returns of this run do not vary." in str(found)
    assert "These paths keep the average gain of this run." in str(found)


def test_a_family_that_cannot_be_made_gives_its_reason_and_the_others_stay(f10) -> None:
    short = str(how_bad(backtest(f10())))
    assert "Calm or wild: not made, because it needs at least 20 calm and 20 wild bars" in short
    assert "0 and 0" in short
    assert re.search(r"^Blocks +\d", short, re.M) and re.search(r"^Fat tails +\d", short, re.M)
    gone = bars(np.array([0.01] * 30 + [-0.6, 0.0]))
    text = str(how_bad(backtest(gone, 'trades = [{"entry_i": 0, "exit_i": 32, "qty": 5000}]')))
    assert text.count("not made, because this run lost the whole account in one bar.") == 3
    assert "This run" in text and "100.0%" in text


def test_a_run_of_two_bars_is_answered(f10) -> None:
    text = str(how_bad(backtest(f10().head(2))))
    assert text.count("not made, because this run has fewer than 2 returns.") == 3
    assert "paths" not in text  # no path was drawn, so nothing is said about paths


def test_the_same_call_gives_the_same_text_and_adds_no_try(walk400) -> None:
    run = backtest(walk400, commission_pct=0.2)
    before = dict(read_rows()[0])
    first, second = how_bad(run, fall_pct=12), how_bad(run, fall_pct=12)
    assert flat(first) == flat(second)
    assert first.data == second.data
    rows = read_rows()
    assert rows[0] == before
    assert [(r["kind"], r["variants"]) for r in rows] == [("run", 1), ("look", 0), ("look", 0)]
    assert rows[1]["look"] == "how_bad"
    assert rows[1]["options"].items() >= {"run": 1, "fall_pct": 12.0, "paths": 1000}.items()
    assert "commission 0.20% a side" in str(first) and SURVIVORS in str(first)
    assert "12%" in str(first)


def test_the_share_counts_the_paths_that_reached_the_named_fall() -> None:
    run = backtest(bars(fat()))
    shares = [
        how_bad(run, fall_pct=fall).data["families"]["blocks"]["share_reached"]
        for fall in (5, 25, 95)
    ]
    assert shares[0] > shares[1] > shares[2]
    assert shares[0] == 1 and shares[2] == 0


def test_each_chunk_has_its_own_seed_and_the_table_holds_the_percentiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds: dict[str, list[int]] = {}
    drawn: dict[str, list[np.ndarray]] = {}
    original = module.draw

    def recorder(family, returns, states, count, seed):
        paths = original(family, returns, states, count, seed)
        seeds.setdefault(family, []).append(seed)
        drawn.setdefault(family, []).append(paths)
        return paths

    monkeypatch.setattr(module, "draw", recorder)
    monkeypatch.setattr(module, "CHUNK_CELLS", 100 * 2521)
    families = how_bad(backtest(bars(fat())), paths=250).data["families"]
    assert list(seeds) == ["blocks", "fat-tails", "calm-or-wild"]
    for family, used in seeds.items():
        texts = [f"how-bad:1:{family}:{chunk}" for chunk in range(3)]
        assert used == [int(sha256(t.encode()).hexdigest()[:16], 16) for t in texts]
        account = np.cumprod(1 + np.concatenate(drawn[family]), axis=1)
        account = np.c_[np.ones(250), account]
        worst = (1 - account / np.maximum.accumulate(account, axis=1)).max(axis=1)
        assert families[family]["worst_fall"] == pytest.approx(np.percentile(worst, [5, 50, 95]))


def test_blocks_keep_the_streaks_of_the_run() -> None:
    returns = np.where(np.arange(2520) // 60 % 2 == 1, 0.01, -0.01)  # 60 bars down, 60 up
    paths = draw("blocks", returns, np.full(2520, np.nan), 50, seed=1)
    same = np.mean(np.sign(paths[:, 1:]) == np.sign(paths[:, :-1]))
    # Single bars would give 1/2. A block of m bars joins to the next one m - 1 times in m.
    assert same > 1 - 1 / module.mean_block(2520)


def test_paths_are_drawn_in_chunks_that_fit_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[tuple[str, tuple[int, int]]] = []
    original = module.path_metric_arrays

    def recorder(paths, **rest):
        drawn.append(paths.shape)
        return original(paths, **rest)

    monkeypatch.setattr(module, "path_metric_arrays", recorder)
    how_bad(backtest(bars(fat())), paths=3000)
    # One more column than bars: each path starts at 1.0.
    assert all(count * (length + 1) <= CHUNK_CELLS for count, length in drawn)
    assert {length for _, length in drawn} == {2520}
    assert sum(count for count, _ in drawn) == 3 * 3000


@pytest.mark.parametrize("fall", [0, -5, 101, float("nan"), "deep", True])
def test_a_fall_that_cannot_be_read_becomes_the_default(walk400, fall: object) -> None:
    text = str(how_bad(backtest(walk400), fall_pct=fall, paths=100))
    assert "fall_pct must be above 0 and at most 100, so 30 is used." in text
    assert read_rows()[-1]["options"]["fall_pct"] == 30


@pytest.mark.parametrize("paths", [99, 20_001, 150.5, None])
def test_a_number_of_paths_that_cannot_be_read_becomes_the_default(walk400, paths) -> None:
    text = str(how_bad(backtest(walk400), paths=paths))
    assert "paths must be a whole number from 100 to 20,000, so 1,000 is used." in text
    assert read_rows()[-1]["options"]["paths"] == 1000


def test_a_run_that_cannot_be_opened_is_one_sentence(walk400) -> None:
    assert "No run is recorded yet" in str(how_bad(1))
    backtest(walk400)
    assert str(how_bad(9)) == "There is no run 9. The newest run is 1."
    assert len(read_rows()) == 1


def test_the_text_is_short_and_grades_nothing() -> None:
    returns, _ = planted(1)
    text = str(how_bad(backtest(bars(returns + 0.0003), commission_pct=0.2)))
    assert len(text) < 2500
    assert "All three keep the average gain of this run." in text
    assert "If that gain was luck, real falls can be deeper and last longer." in text
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "ruin", "safe", "risky", "good", "bad", "grade"}
